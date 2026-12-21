//! LoRAs on the MOSS-Image block linears, applied unmerged: y = W x + (x down^T) up^T * strength * alpha / rank.
//!
//! The Kromoss README is explicit that the 8-step DMD LoRAs must not be merged into the bf16 weights (the delta is close
//! to bf16's rounding step), and merging into int8 weights would be worse, so every LoRA is evaluated as two extra small
//! GEMMs per targeted linear (rank 128: about 10% more DiT work). Several LoRAs stack by concatenating their ranks.
//!
//! Accepted key styles for `layers.N.proj.{q,k,v,qkv,o,ffn_up_gate,ffn_down}`:
//!   kohya / Kromoss      `diffusion_model.layers.N.proj.q.lora_down.weight` + `lora_up.weight` + `alpha`
//!   ComfyUI / bare       `layers.N.proj.q.lora_down.weight` (any of the prefixes diffusion_model., transformer.,
//!                        model.diffusion_model., base_model.model.)
//!   kohya flattened      `lora_unet_layers_N_proj_q.lora_down.weight`
//!   diffusers / PEFT     `transformer.layers.N.proj.q.lora_A.weight` + `lora_B.weight` (alpha = rank when absent)
//! q / k / v deltas land on their slices of the fused qkv projection (as ComfyUI maps them). Keys for other modules
//! (text refiner, time embedding, ...) are reported and skipped.
use crate::cuda::Device;
use crate::ops::{self, Act, Epi};
use crate::safetensors::SafeTensors;
use crate::tensor::{bf16_bits, DType, Tensor};
use anyhow::{bail, ensure, Context, Result};
use std::collections::BTreeMap;
use std::path::PathBuf;

/// One linear's combined delta: down [R, K], up [N, R] (scale folded in), both bf16, R a multiple of 8.
pub struct LoraDelta {
    pub down: Tensor,
    pub up: Tensor,
}
impl LoraDelta {
    /// out[M, N] += (x[M, K] down^T) up^T
    pub fn apply(&self, dev: &Device, x: &Tensor, out: &Tensor) -> Result<()> {
        let m = x.shape[0];
        let r = self.down.shape[0];
        let mid = Tensor::new(dev, DType::BF16, &[m, r])?;
        ops::gemm_bf16(dev, x, &self.down, None, Act::None, Epi::Store, &mid)?;
        ops::gemm_bf16(dev, &mid, &self.up, None, Act::None, Epi::AddRes(out), out)
    }
}

#[derive(Default)]
pub struct BlockLora {
    pub qkv: Option<LoraDelta>,
    pub o: Option<LoraDelta>,
    pub up_gate: Option<LoraDelta>,
    pub down: Option<LoraDelta>,
}

/// A LoRA file and its strength, as given on the command line (`FILE[:STRENGTH]`).
#[derive(Clone, Debug)]
pub struct LoraSpec {
    pub path: PathBuf,
    pub strength: f32,
}

impl LoraSpec {
    pub fn parse(s: &str) -> Result<LoraSpec> {
        if let Some((p, v)) = s.rsplit_once(':') {
            if let Ok(x) = v.trim().parse::<f32>() {
                if !p.is_empty() {
                    return Ok(LoraSpec { path: PathBuf::from(p), strength: x });
                }
            }
        }
        Ok(LoraSpec { path: PathBuf::from(s), strength: 1.0 })
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Target {
    Qkv,
    O,
    UpGate,
    Down,
}

/// (layer, target, first output column of the fused projection, its width) for a module name.
fn classify(module: &str) -> Option<(usize, Target, Option<usize>)> {
    let m = module.replace("lora_unet_", "");
    let m = if m.contains('.') { m } else { m.replace("layers_", "layers.").replacen("_proj_", ".proj.", 1) };
    let rest = m.split("layers.").nth(1)?;
    let (idx, tail) = rest.split_once('.')?;
    let layer: usize = idx.parse().ok()?;
    let name = tail.strip_prefix("proj.")?;
    Some(match name {
        "q" => (layer, Target::Qkv, Some(0)),
        "k" => (layer, Target::Qkv, Some(1)),
        "v" => (layer, Target::Qkv, Some(2)),
        "qkv" => (layer, Target::Qkv, None),
        "o" => (layer, Target::O, None),
        "ffn_up_gate" => (layer, Target::UpGate, None),
        "ffn_down" => (layer, Target::Down, None),
        _ => return None,
    })
}

/// Raw little-endian tensor bytes with their dtype, read element by element (no copies of the whole file).
#[derive(Clone, Copy)]
struct Raw<'a> {
    b: &'a [u8],
    dt: u8, // 0 f32, 1 bf16, 2 f16
}
impl Raw<'_> {
    #[inline]
    fn at(&self, i: usize) -> f32 {
        match self.dt {
            0 => f32::from_le_bytes(self.b[i * 4..i * 4 + 4].try_into().unwrap()),
            1 => half::bf16::from_bits(u16::from_le_bytes([self.b[i * 2], self.b[i * 2 + 1]])).to_f32(),
            _ => half::f16::from_bits(u16::from_le_bytes([self.b[i * 2], self.b[i * 2 + 1]])).to_f32(),
        }
    }
}
fn raw<'a>(st: &'a SafeTensors, name: &str) -> Result<Raw<'a>> {
    let dt = match st.info(name)?.dtype.as_str() {
        "F32" => 0,
        "BF16" => 1,
        "F16" => 2,
        o => bail!("{name}: unsupported LoRA dtype {o}"),
    };
    Ok(Raw { b: st.bytes(name)?, dt })
}

struct Piece<'a> {
    down: Raw<'a>, // [r, k]
    up: Raw<'a>,   // [n_t, r]
    r: usize,
    k: usize,
    n_t: usize,
    col0: usize,
    scale: f32,
}

/// Width of each fused projection.
fn out_width(t: Target) -> usize {
    use crate::dit::{DIM, FFN};
    match t {
        Target::Qkv => 3 * DIM,
        Target::O => DIM,
        Target::UpGate => 2 * FFN,
        Target::Down => DIM,
    }
}

/// Load LoRAs and build the per-block deltas for `layers` blocks.
pub fn load(dev: &Device, specs: &[LoraSpec], layers: usize) -> Result<Vec<BlockLora>> {
    let files: Vec<SafeTensors> = specs.iter().map(|spec| SafeTensors::open(&spec.path).with_context(|| format!("opening LoRA {}", spec.path.display()))).collect::<Result<_>>()?;
    let mut pieces: BTreeMap<(usize, Target), Vec<Piece>> = BTreeMap::new();
    for (spec, st) in specs.iter().zip(&files) {
        let mut used = 0usize;
        let mut skipped: Vec<String> = Vec::new();
        let mut names: Vec<&String> = st.tensors.keys().collect();
        names.sort();
        for key in names {
            let (module, up_key) = if let Some(m) = key.strip_suffix(".lora_down.weight") {
                (m.to_string(), format!("{m}.lora_up.weight"))
            } else if let Some(m) = key.strip_suffix(".lora_A.weight") {
                (m.to_string(), format!("{m}.lora_B.weight"))
            } else {
                continue;
            };
            let Some((layer, target, slot)) = classify(&module) else {
                skipped.push(module);
                continue;
            };
            ensure!(layer < layers, "{}: LoRA for block {layer}, the model has {layers}", spec.path.display());
            let dinfo = st.info(key)?.clone();
            let uinfo = st.info(&up_key).with_context(|| format!("{}: {key} has no matching up weight", spec.path.display()))?.clone();
            ensure!(dinfo.shape.len() == 2 && uinfo.shape.len() == 2 && dinfo.shape[0] == uinfo.shape[1], "{}: {module}: bad LoRA shapes {:?} / {:?}", spec.path.display(), dinfo.shape, uinfo.shape);
            let (r, k, n_t) = (dinfo.shape[0], dinfo.shape[1], uinfo.shape[0]);
            let alpha = if st.has(&format!("{module}.alpha")) { st.f32s(&format!("{module}.alpha"))?[0] } else { r as f32 };
            let (col0, expect) = match slot {
                Some(i) => (i * crate::dit::DIM, crate::dit::DIM),
                None => (0, out_width(target)),
            };
            ensure!(n_t == expect, "{}: {module}: output width {n_t}, expected {expect}", spec.path.display());
            let want_k = match target {
                Target::Down => crate::dit::FFN,
                _ => crate::dit::DIM,
            };
            ensure!(k == want_k, "{}: {module}: input width {k}, expected {want_k}", spec.path.display());
            pieces.entry((layer, target)).or_default().push(Piece { down: raw(st, key)?, up: raw(st, &up_key)?, r, k, n_t, col0, scale: spec.strength * alpha / r as f32 });
            used += 1;
        }
        if used == 0 {
            bail!("{}: no MOSS-Image block LoRA weights found (expected keys like diffusion_model.layers.0.proj.q.lora_down.weight)", spec.path.display());
        }
        if !skipped.is_empty() {
            crate::info!("  lora {}: {} module(s) outside the DiT blocks skipped (e.g. {})", spec.path.display(), skipped.len(), skipped[0]);
        }
        crate::info!("  lora {} x{}: {used} linears", spec.path.file_name().unwrap_or_default().to_string_lossy(), spec.strength);
    }
    // bf16 conversion and packing on all cores, uploads after
    let groups: Vec<((usize, Target), Vec<Piece>)> = pieces.into_iter().collect();
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(16);
    let built: Vec<(usize, Target, usize, usize, Vec<u16>, Vec<u16>)> = std::thread::scope(|sc| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let groups = &groups;
                sc.spawn(move || {
                    let mut v = Vec::new();
                    for ((layer, target), ps) in groups.iter().skip(t).step_by(threads) {
                        let k = ps[0].k;
                        let r_real: usize = ps.iter().map(|p| p.r).sum();
                        let r = (r_real + 7) / 8 * 8;
                        let n = out_width(*target);
                        let mut down = vec![0u16; r * k];
                        let mut up = vec![0u16; n * r];
                        let mut r0 = 0;
                        for p in ps {
                            for i in 0..p.r {
                                for j in 0..k {
                                    down[(r0 + i) * k + j] = bf16_bits(p.down.at(i * p.k + j));
                                }
                            }
                            for row in 0..p.n_t {
                                for i in 0..p.r {
                                    up[(p.col0 + row) * r + r0 + i] = bf16_bits(p.up.at(row * p.r + i) * p.scale);
                                }
                            }
                            r0 += p.r;
                        }
                        v.push((*layer, *target, r, k, down, up));
                    }
                    v
                })
            })
            .collect();
        handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    let mut out: Vec<BlockLora> = (0..layers).map(|_| BlockLora::default()).collect();
    for (layer, target, r, k, down, up) in built {
        let n = out_width(target);
        let delta = LoraDelta { down: Tensor::from_bf16(dev, &down, &[r, k])?, up: Tensor::from_bf16(dev, &up, &[n, r])? };
        let b = &mut out[layer];
        match target {
            Target::Qkv => b.qkv = Some(delta),
            Target::O => b.o = Some(delta),
            Target::UpGate => b.up_gate = Some(delta),
            Target::Down => b.down = Some(delta),
        }
    }
    for f in files {
        f.drop_in_background();
    }
    Ok(out)
}

// ------------------------------------------------------------------------------------------------ merged LoRAs
//
// The other architectures (Krea 2, FLUX.2 klein, Anima, SDXL; MiniMax H3 Image in loki-reshoot's engine) take LoRAs
// merged into their weights as the model loads (loki_reshoot::lora_merge holds the files' factors; `Loader::lora`
// hands them to linear.rs / Conv::load / the CLIP loaders). Their module names are ComfyUI's for each model
// (`comfy/lora.py`, `comfy/utils.py`): the checkpoint's own names under the usual prefixes, kohya's flattened names,
// and the diffusers names of each architecture, some of them slices of a fused weight. A merged model is cached under
// its LoRAs (`Merges::key`), so changing them reloads it.

pub use loki_reshoot::lora_merge::{flat, KeyMap, Merges, Patch, Spec as MergeSpec, Target as MergeTarget};

use crate::arch::Arch;
use std::sync::Arc;

/// Add the LoRA parts of `weight` (a full tensor name) to its bf16 values `w` [n, k] on the GPU: the large low-rank
/// ones as one GEMM (up . down accumulated in f32 onto the weight), the rest as a host-computed delta.
pub fn merge_bf16(dev: &Device, m: &Merges, weight: &str, w: &Tensor) -> Result<()> {
    if !m.targets(weight) {
        return Ok(());
    }
    let n = w.shape[0];
    let k = w.numel() / n;
    for p in m.take(weight, n, k)? {
        let dst = w.rows(p.row0, p.n).reshape(&[p.n, k]);
        match &p.patch {
            Patch::LowRank { down, up, r } if k % 8 == 0 && p.work() > (1 << 22) => {
                let r8 = r.div_ceil(8) * 8;
                let mut a = vec![0u16; p.n * r8];
                for i in 0..p.n {
                    for j in 0..*r {
                        a[i * r8 + j] = bf16_bits(up[i * r + j]);
                    }
                }
                let mut b = vec![0u16; k * r8];
                for j in 0..*r {
                    for c in 0..k {
                        b[c * r8 + j] = bf16_bits(down[j * k + c]);
                    }
                }
                let at = Tensor::from_bf16(dev, &a, &[p.n, r8])?;
                let bt = Tensor::from_bf16(dev, &b, &[k, r8])?;
                ops::gemm_bf16(dev, &at, &bt, None, Act::None, Epi::AddRes(&dst), &dst)?;
            }
            _ => {
                let d: Vec<u16> = p.delta().iter().map(|&x| bf16_bits(x)).collect();
                let dt = Tensor::from_bf16(dev, &d, &[p.n, k])?;
                ops::add_inplace(dev, &dst, &dt)?;
            }
        }
    }
    Ok(())
}

/// The command line's `--lora` values as merge specs.
pub fn merge_specs(loras: &[String]) -> Vec<MergeSpec> {
    loras.iter().map(|s| MergeSpec::parse(s)).collect()
}

/// The LoRAs of a run on a merged architecture, read and mapped to the checkpoint's weights (None without LoRAs).
pub fn plan(a: Arch, st: &SafeTensors, specs: &[MergeSpec]) -> Result<Option<Arc<Merges>>> {
    if specs.is_empty() {
        return Ok(None);
    }
    let map = key_map(a, st)?;
    let m = Merges::plan(specs, &map, a.name())?;
    for n in &m.notes {
        crate::info!("  {n}");
    }
    Ok(Some(Arc::new(m)))
}

/// Every name a LoRA module of architecture `a` may have, for this checkpoint's weights.
pub fn key_map(a: Arch, st: &SafeTensors) -> Result<KeyMap> {
    let names: Vec<&String> = st.tensors.keys().collect();
    let has = |n: &str| st.has(n);
    let rows = |n: &str| st.info(n).map(|i| i.shape[0]).unwrap_or(0);
    let mut m = KeyMap::new();
    match a {
        Arch::Krea2 => {
            let p = crate::arch::prefix_of(st, "txtfusion.projector.weight").context("not a Krea 2 model")?;
            m.add_model(&names, p);
            krea2_aliases(&mut m, p, &has);
        }
        Arch::Flux2 => {
            let p = crate::arch::prefix_of(st, "double_stream_modulation_img.lin.weight").context("not a FLUX.2 model")?;
            m.add_model(&names, p);
            let dim = rows(&format!("{p}img_in.weight"));
            flux2_aliases(&mut m, p, dim, &has);
        }
        Arch::Flux1 => {
            let p = crate::arch::prefix_of(st, "double_blocks.0.img_mod.lin.weight").context("not a FLUX.1 model")?;
            m.add_model(&names, p);
            let dim = rows(&format!("{p}img_in.weight"));
            flux1_aliases(&mut m, p, dim, &has);
        }
        Arch::Anima => {
            // ComfyUI drops the checkpoint's `net.`: LoRAs name `diffusion_model.blocks.0...`; some keep it
            let p = crate::arch::prefix_of(st, "net.llm_adapter.embed.weight").or_else(|| crate::arch::prefix_of(st, "llm_adapter.embed.weight")).context("not an Anima model")?;
            let inner = if has(&format!("{p}net.llm_adapter.embed.weight")) { format!("{p}net.") } else { p.to_string() };
            m.add_model(&names, &inner);
            m.add_model(&names, p);
        }
        Arch::Sdxl => {
            let p = "model.diffusion_model.";
            m.add_model(&names, p);
            sdxl_unet_aliases(&mut m, p, &names);
            sdxl_clip_aliases(&mut m, &has);
        }
        Arch::Moss => bail!("MOSS-Image applies its LoRAs unmerged (lora::load)"),
        Arch::H3Image => bail!("MiniMax H3 Image LoRAs are merged by loki-reshoot's engine"),
    }
    Ok(m)
}

/// `comfy.utils.krea2_to_diffusers`.
fn krea2_aliases(m: &mut KeyMap, p: &str, has: &dyn Fn(&str) -> bool) {
    let block = |m: &mut KeyMap, from: &str, to: &str| {
        for (d, c) in [("attn.to_q", "attn.wq"), ("attn.to_k", "attn.wk"), ("attn.to_v", "attn.wv"), ("attn.to_gate", "attn.gate"), ("attn.to_out.0", "attn.wo"), ("attn.to_out", "attn.wo"), ("ff.gate", "mlp.gate"), ("ff.up", "mlp.up"), ("ff.down", "mlp.down")] {
            let w = format!("{p}{to}.{c}.weight");
            if has(&w) {
                m.add_alias(&format!("{from}.{d}"), MergeTarget::whole(&w));
            }
        }
    };
    for i in 0.. {
        if !has(&format!("{p}blocks.{i}.mod.lin")) {
            break;
        }
        block(m, &format!("transformer_blocks.{i}"), &format!("blocks.{i}"));
    }
    for kind in ["layerwise_blocks", "refiner_blocks"] {
        for i in 0..8 {
            block(m, &format!("text_fusion.{kind}.{i}"), &format!("txtfusion.{kind}.{i}"));
        }
    }
    for (d, c) in [("img_in", "first"), ("time_embed.linear_1", "tmlp.0"), ("time_embed.linear_2", "tmlp.2"), ("time_mod_proj", "tproj.1"), ("txt_in.linear_1", "txtmlp.1"), ("txt_in.linear_2", "txtmlp.3"), ("final_layer.linear", "last.linear")] {
        let w = format!("{p}{c}.weight");
        if has(&w) {
            m.add_alias(d, MergeTarget::whole(&w));
        }
    }
}

/// `comfy.utils.flux_to_diffusers` with FLUX.2's names (fused single-block projections, linear_in/out feed-forwards,
/// shared modulations), plus ComfyUI's `single_blocks.N.linear1_qkv` (the q/k/v rows of linear1).
fn flux2_aliases(m: &mut KeyMap, p: &str, d: usize, has: &dyn Fn(&str) -> bool) {
    let put = |m: &mut KeyMap, from: String, t: MergeTarget| {
        if has(&t.weight) {
            m.add_alias(&from, t);
        }
    };
    for i in 0.. {
        let to = format!("{p}double_blocks.{i}");
        if !has(&format!("{to}.img_attn.qkv.weight")) {
            break;
        }
        let from = format!("transformer_blocks.{i}");
        for (j, x) in ["q", "k", "v"].iter().enumerate() {
            put(m, format!("{from}.attn.to_{x}"), MergeTarget::rows(&format!("{to}.img_attn.qkv.weight"), j * d, d));
            put(m, format!("{from}.attn.add_{x}_proj"), MergeTarget::rows(&format!("{to}.txt_attn.qkv.weight"), j * d, d));
        }
        for (a, b) in [
            ("attn.to_out.0", "img_attn.proj"),
            ("attn.to_add_out", "txt_attn.proj"),
            ("ff.net.0.proj", "img_mlp.0"),
            ("ff.net.2", "img_mlp.2"),
            ("ff.linear_in", "img_mlp.0"),
            ("ff.linear_out", "img_mlp.2"),
            ("ff_context.net.0.proj", "txt_mlp.0"),
            ("ff_context.net.2", "txt_mlp.2"),
            ("ff_context.linear_in", "txt_mlp.0"),
            ("ff_context.linear_out", "txt_mlp.2"),
        ] {
            put(m, format!("{from}.{a}"), MergeTarget::whole(&format!("{to}.{b}.weight")));
        }
    }
    for i in 0.. {
        let to = format!("{p}single_blocks.{i}");
        if !has(&format!("{to}.linear1.weight")) {
            break;
        }
        let from = format!("single_transformer_blocks.{i}");
        let l1 = format!("{to}.linear1.weight");
        put(m, format!("{from}.attn.to_qkv_mlp_proj"), MergeTarget::whole(&l1));
        for (j, x) in ["q", "k", "v"].iter().enumerate() {
            put(m, format!("{from}.attn.to_{x}"), MergeTarget::rows(&l1, j * d, d));
        }
        put(m, format!("{from}.attn.to_out"), MergeTarget::whole(&format!("{to}.linear2.weight")));
        put(m, format!("{from}.proj_out"), MergeTarget::whole(&format!("{to}.linear2.weight")));
        // ComfyUI's own name for the q/k/v rows of linear1
        let bare = format!("single_blocks.{i}.linear1_qkv");
        put(m, bare.clone(), MergeTarget::rows(&l1, 0, 3 * d));
        put(m, format!("diffusion_model.{bare}"), MergeTarget::rows(&l1, 0, 3 * d));
    }
    for (a, b) in [
        ("x_embedder", "img_in"),
        ("context_embedder", "txt_in"),
        ("proj_out", "final_layer.linear"),
        ("time_guidance_embed.timestep_embedder.linear_1", "time_in.in_layer"),
        ("time_guidance_embed.timestep_embedder.linear_2", "time_in.out_layer"),
        ("time_text_embed.timestep_embedder.linear_1", "time_in.in_layer"),
        ("time_text_embed.timestep_embedder.linear_2", "time_in.out_layer"),
        ("double_stream_modulation_img.linear", "double_stream_modulation_img.lin"),
        ("double_stream_modulation_txt.linear", "double_stream_modulation_txt.lin"),
        ("single_stream_modulation.linear", "single_stream_modulation.lin"),
    ] {
        put(m, a.to_string(), MergeTarget::whole(&format!("{p}{b}.weight")));
    }
}

/// `comfy.utils.flux_to_diffusers` for FLUX.1 (diffusers / PEFT LoRAs: separate q/k/v onto the fused qkv rows, the
/// single blocks' q/k/v and `proj_mlp` onto linear1's rows). `norm_out.linear` is left out: ComfyUI swaps its
/// shift/scale halves, which a low-rank merge cannot.
fn flux1_aliases(m: &mut KeyMap, p: &str, d: usize, has: &dyn Fn(&str) -> bool) {
    let put = |m: &mut KeyMap, from: String, t: MergeTarget| {
        if has(&t.weight) {
            m.add_alias(&from, t);
        }
    };
    for i in 0.. {
        let to = format!("{p}double_blocks.{i}");
        if !has(&format!("{to}.img_attn.qkv.weight")) {
            break;
        }
        let from = format!("transformer_blocks.{i}");
        for (j, x) in ["q", "k", "v"].iter().enumerate() {
            put(m, format!("{from}.attn.to_{x}"), MergeTarget::rows(&format!("{to}.img_attn.qkv.weight"), j * d, d));
            put(m, format!("{from}.attn.add_{x}_proj"), MergeTarget::rows(&format!("{to}.txt_attn.qkv.weight"), j * d, d));
        }
        for (a, b) in [
            ("norm1.linear", "img_mod.lin"),
            ("norm1_context.linear", "txt_mod.lin"),
            ("attn.to_out.0", "img_attn.proj"),
            ("attn.to_add_out", "txt_attn.proj"),
            ("ff.net.0.proj", "img_mlp.0"),
            ("ff.net.2", "img_mlp.2"),
            ("ff_context.net.0.proj", "txt_mlp.0"),
            ("ff_context.net.2", "txt_mlp.2"),
        ] {
            put(m, format!("{from}.{a}"), MergeTarget::whole(&format!("{to}.{b}.weight")));
        }
    }
    for i in 0.. {
        let to = format!("{p}single_blocks.{i}");
        if !has(&format!("{to}.linear1.weight")) {
            break;
        }
        let from = format!("single_transformer_blocks.{i}");
        let l1 = format!("{to}.linear1.weight");
        for (j, x) in ["q", "k", "v"].iter().enumerate() {
            put(m, format!("{from}.attn.to_{x}"), MergeTarget::rows(&l1, j * d, d));
        }
        // FLUX.1's MLP ratio is 4
        put(m, format!("{from}.proj_mlp"), MergeTarget::rows(&l1, 3 * d, 4 * d));
        put(m, format!("{from}.norm.linear"), MergeTarget::whole(&format!("{to}.modulation.lin.weight")));
        put(m, format!("{from}.proj_out"), MergeTarget::whole(&format!("{to}.linear2.weight")));
    }
    for (a, b) in [
        ("x_embedder", "img_in"),
        ("context_embedder", "txt_in"),
        ("proj_out", "final_layer.linear"),
        ("time_text_embed.timestep_embedder.linear_1", "time_in.in_layer"),
        ("time_text_embed.timestep_embedder.linear_2", "time_in.out_layer"),
        ("time_text_embed.guidance_embedder.linear_1", "guidance_in.in_layer"),
        ("time_text_embed.guidance_embedder.linear_2", "guidance_in.out_layer"),
        ("time_text_embed.text_embedder.linear_1", "vector_in.in_layer"),
        ("time_text_embed.text_embedder.linear_2", "vector_in.out_layer"),
    ] {
        put(m, a.to_string(), MergeTarget::whole(&format!("{p}{b}.weight")));
    }
}

/// One diffusers UNet module name (without `.weight`) for an LDM weight, in every form ComfyUI accepts
/// (`model_lora_keys_unet`: `lora_unet_` / `lycoris_` flattened, `unet.` and bare with `.processor.to_*`), plus the
/// plain diffusers / PEFT spelling.
fn sdxl_alias(m: &mut KeyMap, diffusers: &str, weight: &str) {
    let t = MergeTarget::whole(weight);
    m.add_alias(diffusers, t.clone());
    let mut proc = diffusers.replace(".to_", ".processor.to_");
    if let Some(s) = proc.strip_suffix(".to_out.0") {
        proc = format!("{s}.to_out");
    }
    m.add_alias(&proc, t);
}

/// `comfy.utils.unet_to_diffusers` for the SDXL UNet (levels of 320/640/1280 channels, two ResBlocks per level going
/// down and three going up, attention from the second level, a mid block of ResBlock-attention-ResBlock).
fn sdxl_unet_aliases(m: &mut KeyMap, p: &str, names: &[&String]) {
    let res = [("norm1", "in_layers.0"), ("conv1", "in_layers.2"), ("time_emb_proj", "emb_layers.1"), ("norm2", "out_layers.0"), ("conv2", "out_layers.3"), ("conv_shortcut", "skip_connection")];
    let tree = |m: &mut KeyMap, from: &str, to: &str| {
        let full = format!("{p}{to}.");
        for n in names.iter().filter(|n| n.starts_with(&full) && n.ends_with(".weight")) {
            let rest = &n[full.len()..n.len() - ".weight".len()];
            sdxl_alias(m, &format!("{from}.{rest}"), n);
        }
    };
    let resnet = |m: &mut KeyMap, from: &str, to: &str| {
        for (d, o) in res {
            let w = format!("{p}{to}.{o}.weight");
            if names.iter().any(|n| **n == w) {
                sdxl_alias(m, &format!("{from}.{d}"), &w);
            }
        }
    };
    let levels = (0..8).take_while(|l| names.iter().any(|n| n.starts_with(&format!("{p}input_blocks.{}.0.", 1 + 3 * l)))).count();
    for level in 0..levels {
        for j in 0..2 {
            let ib = 1 + 3 * level + j;
            resnet(m, &format!("down_blocks.{level}.resnets.{j}"), &format!("input_blocks.{ib}.0"));
            tree(m, &format!("down_blocks.{level}.attentions.{j}"), &format!("input_blocks.{ib}.1"));
        }
        if level + 1 < levels {
            let w = format!("{p}input_blocks.{}.0.op.weight", 3 * level + 3);
            sdxl_alias(m, &format!("down_blocks.{level}.downsamplers.0.conv"), &w);
        }
    }
    resnet(m, "mid_block.resnets.0", "middle_block.0");
    tree(m, "mid_block.attentions.0", "middle_block.1");
    resnet(m, "mid_block.resnets.1", "middle_block.2");
    for level in 0..levels {
        for j in 0..3 {
            let ob = 3 * level + j;
            resnet(m, &format!("up_blocks.{level}.resnets.{j}"), &format!("output_blocks.{ob}.0"));
            tree(m, &format!("up_blocks.{level}.attentions.{j}"), &format!("output_blocks.{ob}.1"));
        }
        if level + 1 < levels {
            let ob = 3 * level + 2;
            let at = if names.iter().any(|n| n.starts_with(&format!("{p}output_blocks.{ob}.1.proj_in"))) { 2 } else { 1 };
            let w = format!("{p}output_blocks.{ob}.{at}.conv.weight");
            sdxl_alias(m, &format!("up_blocks.{level}.upsamplers.0.conv"), &w);
        }
    }
    for (d, o) in [("conv_in", "input_blocks.0.0"), ("time_embedding.linear_1", "time_embed.0"), ("time_embedding.linear_2", "time_embed.2"), ("add_embedding.linear_1", "label_emb.0.0"), ("add_embedding.linear_2", "label_emb.0.2"), ("conv_norm_out", "out.0"), ("conv_out", "out.2")] {
        sdxl_alias(m, d, &format!("{p}{o}.weight"));
    }
}

/// The text encoders (`model_lora_keys_clip`): CLIP-L (`lora_te1_...`, diffusers `text_encoder.`) and OpenCLIP bigG
/// (`lora_te2_...`, `text_encoder_2.`), the latter stored either in HF layout or as OpenCLIP (fused in_proj).
fn sdxl_clip_aliases(m: &mut KeyMap, has: &dyn Fn(&str) -> bool) {
    const MAP: [(&str, &str); 6] = [("mlp.fc1", "mlp_fc1"), ("mlp.fc2", "mlp_fc2"), ("self_attn.k_proj", "self_attn_k_proj"), ("self_attn.q_proj", "self_attn_q_proj"), ("self_attn.v_proj", "self_attn_v_proj"), ("self_attn.out_proj", "self_attn_out_proj")];
    let both = |m: &mut KeyMap, b: usize, c: &str, cf: &str, te: usize, t: MergeTarget| {
        let (kohya, diff) = if te == 1 { ("lora_te1", "text_encoder") } else { ("lora_te2", "text_encoder_2") };
        m.insert(format!("{kohya}_text_model_encoder_layers_{b}_{cf}"), t.clone());
        m.insert(format!("{diff}.text_model.encoder.layers.{b}.{c}"), t.clone());
        m.insert(format!("text_encoders.clip_{}.transformer.text_model.encoder.layers.{b}.{c}", if te == 1 { "l" } else { "g" }), t);
    };
    for b in 0..48 {
        for (c, cf) in MAP {
            let w = format!("conditioner.embedders.0.transformer.text_model.encoder.layers.{b}.{c}.weight");
            if has(&w) {
                both(m, b, c, cf, 1, MergeTarget::whole(&w));
            }
            let w = format!("conditioner.embedders.1.transformer.text_model.encoder.layers.{b}.{c}.weight");
            if has(&w) {
                both(m, b, c, cf, 2, MergeTarget::whole(&w));
            }
        }
        let q = format!("conditioner.embedders.1.model.transformer.resblocks.{b}.");
        let inp = format!("{q}attn.in_proj_weight");
        if has(&inp) {
            let width = 1280; // OpenCLIP bigG
            for (j, (c, cf)) in [("self_attn.q_proj", "self_attn_q_proj"), ("self_attn.k_proj", "self_attn_k_proj"), ("self_attn.v_proj", "self_attn_v_proj")].iter().enumerate() {
                both(m, b, c, cf, 2, MergeTarget::rows(&inp, j * width, width));
            }
            for (c, cf, o) in [("self_attn.out_proj", "self_attn_out_proj", "attn.out_proj"), ("mlp.fc1", "mlp_fc1", "mlp.c_fc"), ("mlp.fc2", "mlp_fc2", "mlp.c_proj")] {
                both(m, b, c, cf, 2, MergeTarget::whole(&format!("{q}{o}.weight")));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A header-only checkpoint (shapes only) for the key-map tests.
    fn header(names: &[(&str, &[usize])]) -> SafeTensors {
        let mut h = serde_json::Map::new();
        for (n, shape) in names {
            h.insert(n.to_string(), serde_json::json!({"dtype": "BF16", "shape": shape, "data_offsets": [0, 0]}));
        }
        let b = serde_json::to_vec(&serde_json::Value::Object(h)).unwrap();
        let mut out = (b.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(&b);
        let path = std::env::temp_dir().join(format!("lora-keymap-{}-{}.safetensors", std::process::id(), names.len()));
        std::fs::write(&path, out).unwrap();
        SafeTensors::open(&path).unwrap()
    }

    #[test]
    fn flux1_names() {
        let d = 3072;
        let st = header(&[
            ("double_blocks.0.img_mod.lin.weight", &[6 * d, d]),
            ("img_in.weight", &[d, 64]),
            ("vector_in.in_layer.weight", &[d, 768]),
            ("double_blocks.0.img_attn.qkv.weight", &[3 * d, d]),
            ("double_blocks.0.txt_mod.lin.weight", &[6 * d, d]),
            ("single_blocks.0.linear1.weight", &[7 * d, d]),
            ("single_blocks.0.modulation.lin.weight", &[3 * d, d]),
            ("guidance_in.in_layer.weight", &[d, 256]),
        ]);
        let m = key_map(Arch::Flux1, &st).unwrap();
        let l1 = "single_blocks.0.linear1.weight";
        assert_eq!(m.get("lora_unet_double_blocks_0_img_attn_qkv"), Some(&MergeTarget::whole("double_blocks.0.img_attn.qkv.weight")));
        assert_eq!(m.get("lora_unet_single_blocks_0_modulation_lin"), Some(&MergeTarget::whole("single_blocks.0.modulation.lin.weight")));
        assert_eq!(m.get("transformer.transformer_blocks.0.attn.to_v"), Some(&MergeTarget::rows("double_blocks.0.img_attn.qkv.weight", 2 * d, d)));
        assert_eq!(m.get("transformer.transformer_blocks.0.norm1_context.linear"), Some(&MergeTarget::whole("double_blocks.0.txt_mod.lin.weight")));
        assert_eq!(m.get("transformer.single_transformer_blocks.0.proj_mlp"), Some(&MergeTarget::rows(l1, 3 * d, 4 * d)));
        assert_eq!(m.get("transformer.time_text_embed.guidance_embedder.linear_1"), Some(&MergeTarget::whole("guidance_in.in_layer.weight")));
    }

    #[test]
    fn flux2_names() {
        let d = 3072;
        let st = header(&[
            ("double_stream_modulation_img.lin.weight", &[6 * d, d]),
            ("img_in.weight", &[d, 128]),
            ("double_blocks.0.img_attn.qkv.weight", &[3 * d, d]),
            ("double_blocks.0.txt_attn.qkv.weight", &[3 * d, d]),
            ("double_blocks.0.img_mlp.0.weight", &[6 * d, d]),
            ("single_blocks.0.linear1.weight", &[9 * d, d]),
            ("single_blocks.0.linear2.weight", &[d, 4 * d]),
        ]);
        let m = key_map(Arch::Flux2, &st).unwrap();
        let qkv = "double_blocks.0.img_attn.qkv.weight";
        assert_eq!(m.get("transformer.transformer_blocks.0.attn.to_k"), Some(&MergeTarget::rows(qkv, d, d)));
        assert_eq!(m.get("transformer.transformer_blocks.0.attn.add_v_proj"), Some(&MergeTarget::rows("double_blocks.0.txt_attn.qkv.weight", 2 * d, d)));
        assert_eq!(m.get("lora_unet_double_blocks_0_img_attn_qkv"), Some(&MergeTarget::whole(qkv)));
        assert_eq!(m.get("diffusion_model.double_blocks.0.img_attn.qkv"), Some(&MergeTarget::whole(qkv)));
        assert_eq!(m.get("transformer.transformer_blocks.0.ff.linear_in"), Some(&MergeTarget::whole("double_blocks.0.img_mlp.0.weight")));
        assert_eq!(m.get("transformer.single_transformer_blocks.0.attn.to_qkv_mlp_proj"), Some(&MergeTarget::whole("single_blocks.0.linear1.weight")));
        assert_eq!(m.get("diffusion_model.single_blocks.0.linear1_qkv"), Some(&MergeTarget::rows("single_blocks.0.linear1.weight", 0, 3 * d)));
        assert_eq!(m.get("lycoris_single_transformer_blocks_0_attn_to_out"), Some(&MergeTarget::whole("single_blocks.0.linear2.weight")));
        assert_eq!(m.get("base_model.model.single_blocks.0.linear2"), Some(&MergeTarget::whole("single_blocks.0.linear2.weight")));
    }

    #[test]
    fn krea2_and_anima_names() {
        let p = "model.diffusion_model.";
        let n = |s: &str| format!("{p}{s}");
        let names = [n("txtfusion.projector.weight"), n("blocks.0.mod.lin"), n("blocks.0.attn.gate.weight"), n("blocks.0.attn.wq.weight"), n("txtfusion.layerwise_blocks.1.mlp.down.weight")];
        let st = header(&names.iter().map(|s| (s.as_str(), &[8usize, 8][..])).collect::<Vec<_>>());
        let m = key_map(Arch::Krea2, &st).unwrap();
        assert_eq!(m.get("transformer.transformer_blocks.0.attn.to_gate"), Some(&MergeTarget::whole(&n("blocks.0.attn.gate.weight"))));
        assert_eq!(m.get("diffusion_model.blocks.0.attn.wq"), Some(&MergeTarget::whole(&n("blocks.0.attn.wq.weight"))));
        assert_eq!(m.get("lora_unet_blocks_0_attn_wq"), Some(&MergeTarget::whole(&n("blocks.0.attn.wq.weight"))));
        assert_eq!(m.get("text_fusion.layerwise_blocks.1.ff.down"), Some(&MergeTarget::whole(&n("txtfusion.layerwise_blocks.1.mlp.down.weight"))));

        let st = header(&[("net.llm_adapter.embed.weight", &[8, 8]), ("net.blocks.0.self_attn.q_proj.weight", &[8, 8]), ("net.llm_adapter.blocks.0.self_attn.o_proj.weight", &[8, 8])]);
        let m = key_map(Arch::Anima, &st).unwrap();
        let q = MergeTarget::whole("net.blocks.0.self_attn.q_proj.weight");
        for k in ["diffusion_model.blocks.0.self_attn.q_proj", "lora_unet_blocks_0_self_attn_q_proj", "diffusion_model.net.blocks.0.self_attn.q_proj", "blocks.0.self_attn.q_proj"] {
            assert_eq!(m.get(k), Some(&q), "{k}");
        }
        assert!(m.get("diffusion_model.llm_adapter.blocks.0.self_attn.o_proj").is_some());
    }

    #[test]
    fn sdxl_names() {
        let p = "model.diffusion_model.";
        let n = |s: &str| format!("{p}{s}");
        let mut names: Vec<String> = Vec::new();
        for ib in 1..=8 {
            names.push(n(&format!("input_blocks.{ib}.0.in_layers.2.weight")));
        }
        names.extend([
            n("input_blocks.4.1.proj_in.weight"),
            n("input_blocks.4.1.transformer_blocks.0.attn1.to_q.weight"),
            n("input_blocks.4.0.skip_connection.weight"),
            n("input_blocks.3.0.op.weight"),
            n("middle_block.1.transformer_blocks.9.ff.net.0.proj.weight"),
            n("output_blocks.1.1.transformer_blocks.0.attn2.to_out.0.weight"),
            n("output_blocks.2.1.proj_in.weight"),
            n("output_blocks.2.2.conv.weight"),
            n("output_blocks.8.1.conv.weight"),
            n("label_emb.0.0.weight"),
            "conditioner.embedders.0.transformer.text_model.encoder.layers.3.self_attn.q_proj.weight".into(),
            "conditioner.embedders.1.model.transformer.resblocks.5.attn.in_proj_weight".into(),
            "conditioner.embedders.1.model.transformer.resblocks.5.mlp.c_fc.weight".into(),
        ]);
        let st = header(&names.iter().map(|s| (s.as_str(), &[8usize, 8][..])).collect::<Vec<_>>());
        let m = key_map(Arch::Sdxl, &st).unwrap();
        let q = MergeTarget::whole(&n("input_blocks.4.1.transformer_blocks.0.attn1.to_q.weight"));
        for k in [
            "lora_unet_input_blocks_4_1_transformer_blocks_0_attn1_to_q",
            "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q",
            "unet.down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q",
            "unet.down_blocks.1.attentions.0.transformer_blocks.0.attn1.processor.to_q",
        ] {
            assert_eq!(m.get(k), Some(&q), "{k}");
        }
        assert_eq!(m.get("lora_unet_down_blocks_1_resnets_0_conv_shortcut"), Some(&MergeTarget::whole(&n("input_blocks.4.0.skip_connection.weight"))));
        assert_eq!(m.get("lora_unet_down_blocks_0_downsamplers_0_conv"), Some(&MergeTarget::whole(&n("input_blocks.3.0.op.weight"))));
        assert_eq!(m.get("lora_unet_mid_block_attentions_0_transformer_blocks_9_ff_net_0_proj"), Some(&MergeTarget::whole(&n("middle_block.1.transformer_blocks.9.ff.net.0.proj.weight"))));
        assert_eq!(m.get("unet.up_blocks.0.attentions.1.transformer_blocks.0.attn2.processor.to_out"), Some(&MergeTarget::whole(&n("output_blocks.1.1.transformer_blocks.0.attn2.to_out.0.weight"))));
        assert_eq!(m.get("lora_unet_up_blocks_0_upsamplers_0_conv"), Some(&MergeTarget::whole(&n("output_blocks.2.2.conv.weight"))));
        assert_eq!(m.get("lora_unet_add_embedding_linear_1"), Some(&MergeTarget::whole(&n("label_emb.0.0.weight"))));
        assert_eq!(m.get("lora_te1_text_model_encoder_layers_3_self_attn_q_proj"), Some(&MergeTarget::whole("conditioner.embedders.0.transformer.text_model.encoder.layers.3.self_attn.q_proj.weight")));
        let inp = "conditioner.embedders.1.model.transformer.resblocks.5.attn.in_proj_weight";
        assert_eq!(m.get("lora_te2_text_model_encoder_layers_5_self_attn_k_proj"), Some(&MergeTarget::rows(inp, 1280, 1280)));
        assert_eq!(m.get("text_encoder_2.text_model.encoder.layers.5.mlp.fc1"), Some(&MergeTarget::whole("conditioner.embedders.1.model.transformer.resblocks.5.mlp.c_fc.weight")));
    }

    #[test]
    fn classify_key_styles() {
        assert_eq!(classify("diffusion_model.layers.3.proj.q"), Some((3, Target::Qkv, Some(0))));
        assert_eq!(classify("transformer.layers.41.proj.v"), Some((41, Target::Qkv, Some(2))));
        assert_eq!(classify("lora_unet_layers_7_proj_ffn_up_gate"), Some((7, Target::UpGate, None)));
        assert_eq!(classify("layers.0.proj.qkv"), Some((0, Target::Qkv, None)));
        assert_eq!(classify("diffusion_model.text_embedder.blocks.0.qkv"), None);
    }

    #[test]
    fn spec_strength() {
        let s = LoraSpec::parse("dmd.safetensors:0.75").unwrap();
        assert_eq!((s.path.to_str().unwrap(), s.strength), ("dmd.safetensors", 0.75));
        let s = LoraSpec::parse(r"C:\loras\x.safetensors").unwrap();
        assert_eq!((s.path.to_str().unwrap(), s.strength), (r"C:\loras\x.safetensors", 1.0));
        let s = LoraSpec::parse(r"C:\loras\x.safetensors:1.5").unwrap();
        assert_eq!((s.path.to_str().unwrap(), s.strength), (r"C:\loras\x.safetensors", 1.5));
    }
}
