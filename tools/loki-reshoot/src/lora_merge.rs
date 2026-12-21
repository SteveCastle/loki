//! LoRAs merged into a model's weights as they load: W' = W + strength * alpha / rank * up . down (or + a full `.diff`).
//!
//! Shared by every architecture that applies LoRAs by merging (loki-dream's Krea 2, FLUX.2 klein, Anima, SDXL and
//! MiniMax H3 Image; MOSS-Image applies its LoRAs unmerged, see loki-dream's lora.rs). This module is host-only: it
//! reads the LoRA files, maps their module names to the checkpoint's weight tensors and holds the low-rank factors;
//! each engine's loader asks for the parts of a weight as it builds it and adds them (on the GPU for the big linears,
//! `apply_host` for weights it assembles on the host).
//!
//! Module names follow ComfyUI's `comfy/lora.py` (`model_lora_keys_unet` / `model_lora_keys_clip`): a `KeyMap` holds
//! every accepted spelling of each weight (original names under the usual prefixes, kohya's flattened
//! `lora_unet_...`, SimpleTuner `lycoris_...`, OneTrainer `lora_transformer_...`, PEFT `base_model.model....`, plus
//! the architecture's diffusers names added by the caller, some of them slices of a fused weight). Factor pairs:
//! `.lora_down/.lora_up` (kohya), `.lora_A/.lora_B` (PEFT), `.lora.down/.lora.up` (old diffusers); `.alpha` scales,
//! absent = rank. LoHa / LoKr / DoRA / Tucker (`lora_mid`) modules are reported and skipped.
use crate::safetensors::SafeTensors;
use anyhow::{bail, ensure, Context, Result};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// A weight tensor a LoRA module lands on: its full name in the checkpoint, and for a module that is one part of a
/// fused weight (q of a fused qkv, ...) the rows it covers (first row, count).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Target {
    pub weight: String,
    pub rows: Option<(usize, usize)>,
}
impl Target {
    pub fn whole(weight: &str) -> Target {
        Target { weight: weight.to_string(), rows: None }
    }
    pub fn rows(weight: &str, row0: usize, n: usize) -> Target {
        Target { weight: weight.to_string(), rows: Some((row0, n)) }
    }
}

/// `a.b.c` -> `a_b_c` (kohya's flattened module names).
pub fn flat(s: &str) -> String {
    s.replace('.', "_")
}

/// LoRA module name -> the weight it patches.
#[derive(Default)]
pub struct KeyMap {
    map: HashMap<String, Target>,
}

/// Prefixes trainers put in front of a diffusion model's own module names.
const MODEL_PREFIXES: [&str; 7] = ["", "diffusion_model.", "model.diffusion_model.", "transformer.", "base_model.model.", "unet.", "model."];
/// Prefixes of the flattened (underscore) spellings.
const FLAT_PREFIXES: [&str; 3] = ["lora_unet_", "lycoris_", "lora_transformer_"];

impl KeyMap {
    pub fn new() -> KeyMap {
        KeyMap::default()
    }
    /// The first mapping of a name wins (the original names go in before the aliases).
    pub fn insert(&mut self, module: impl Into<String>, t: Target) {
        self.map.entry(module.into()).or_insert(t);
    }
    /// A diffusion-model weight (`weight` = its full tensor name) under every generic spelling of `bare`, its module
    /// name inside the model (no checkpoint prefix, no `.weight`).
    pub fn add_model_weight(&mut self, weight: &str, bare: &str) {
        let t = Target::whole(weight);
        if let Some(full) = weight.strip_suffix(".weight") {
            self.insert(full, t.clone());
        }
        for p in MODEL_PREFIXES {
            self.insert(format!("{p}{bare}"), t.clone());
        }
        let f = flat(bare);
        for p in FLAT_PREFIXES {
            self.insert(format!("{p}{f}"), t.clone());
        }
    }
    /// Every 2D+ float weight of a diffusion model whose tensors sit under `prefix` (e.g. `model.diffusion_model.`).
    pub fn add_model(&mut self, names: impl IntoIterator<Item = impl AsRef<str>>, prefix: &str) {
        let mut v: Vec<String> = names.into_iter().map(|n| n.as_ref().to_string()).filter(|n| n.starts_with(prefix) && n.ends_with(".weight")).collect();
        v.sort();
        for n in v {
            let bare = n[prefix.len()..n.len() - ".weight".len()].to_string();
            self.add_model_weight(&n, &bare);
        }
    }
    /// An alias (a diffusers / trainer name) for a target, under the model prefixes and the flattened forms.
    pub fn add_alias(&mut self, module: &str, t: Target) {
        for p in ["", "transformer.", "diffusion_model.", "base_model.model.", "unet."] {
            self.insert(format!("{p}{module}"), t.clone());
        }
        let f = flat(module);
        for p in FLAT_PREFIXES {
            self.insert(format!("{p}{f}"), t.clone());
        }
    }
    pub fn get(&self, module: &str) -> Option<&Target> {
        self.map.get(module)
    }
    pub fn len(&self) -> usize {
        self.map.len()
    }
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}

/// One LoRA file and how strongly it applies (`FILE[:STRENGTH]` on a command line).
#[derive(Clone, Debug, PartialEq)]
pub struct Spec {
    pub path: PathBuf,
    pub strength: f32,
}

impl Spec {
    /// `FILE` or `FILE:STRENGTH` (a Windows drive letter's colon is not a strength).
    pub fn parse(s: &str) -> Spec {
        if let Some((p, v)) = s.rsplit_once(':') {
            if let Ok(x) = v.trim().parse::<f32>() {
                if !p.is_empty() {
                    return Spec { path: PathBuf::from(p), strength: x };
                }
            }
        }
        Spec { path: PathBuf::from(s), strength: 1.0 }
    }
}

/// What a part adds to its rows of the weight.
pub enum Patch {
    /// up [n, r] (strength * alpha / rank folded in) . down [r, k]
    LowRank { down: Vec<f32>, up: Vec<f32>, r: usize },
    /// a full difference [n, k] (strength folded in)
    Full(Vec<f32>),
}

/// One LoRA module's contribution to one weight.
pub struct Part {
    pub patch: Patch,
    /// first row of the weight it covers, and how many
    pub row0: usize,
    pub n: usize,
    /// the weight's row width (input features; a conv's in-channels x kernel size)
    pub k: usize,
    /// for messages: the LoRA file and its module name
    pub module: String,
    pub file: String,
}

impl Part {
    /// The dense delta [n, k] in f32 (threaded; meant for small or host-assembled weights).
    pub fn delta(&self) -> Vec<f32> {
        match &self.patch {
            Patch::Full(d) => d.clone(),
            Patch::LowRank { down, up, r } => {
                let (n, k, r) = (self.n, self.k, *r);
                let mut out = vec![0f32; n * k];
                let threads = std::thread::available_parallelism().map(|t| t.get()).unwrap_or(4).min(16);
                let rows = n.div_ceil(threads).max(1);
                std::thread::scope(|sc| {
                    for (ci, chunk) in out.chunks_mut(rows * k).enumerate() {
                        sc.spawn(move || {
                            for (ri, row) in chunk.chunks_exact_mut(k).enumerate() {
                                let i = ci * rows + ri;
                                for j in 0..r {
                                    let u = up[i * r + j];
                                    if u == 0.0 {
                                        continue;
                                    }
                                    let d = &down[j * k..(j + 1) * k];
                                    for (o, &x) in row.iter_mut().zip(d) {
                                        *o += u * x;
                                    }
                                }
                            }
                        });
                    }
                });
                out
            }
        }
    }
    /// Multiply-adds `delta` takes.
    pub fn work(&self) -> usize {
        match &self.patch {
            Patch::Full(_) => self.n * self.k,
            Patch::LowRank { r, .. } => self.n * self.k * r,
        }
    }
}

/// The LoRAs of one run, by the weight they patch.
pub struct Merges {
    parts: HashMap<String, Vec<Part>>,
    applied: Mutex<HashSet<String>>,
    /// identifies this set of LoRAs (files, sizes, times, strengths): part of a merged model's cache key
    pub key: String,
    /// one line per LoRA (what it patches) and per skipped kind of module, for the log
    pub notes: Vec<String>,
}

/// LoRA module names of a file: module -> (first factor key, second factor key) or a `.diff`; plus what is skipped.
struct Modules {
    pairs: BTreeMap<String, (String, String)>,
    diffs: BTreeMap<String, String>,
    unsupported: BTreeMap<String, &'static str>,
}

fn modules(st: &SafeTensors) -> Modules {
    let mut m = Modules { pairs: BTreeMap::new(), diffs: BTreeMap::new(), unsupported: BTreeMap::new() };
    let mut names: Vec<&String> = st.tensors.keys().collect();
    names.sort();
    for key in names {
        let pair = [(".lora_down.weight", ".lora_up.weight"), (".lora_A.weight", ".lora_B.weight"), (".lora.down.weight", ".lora.up.weight")];
        if let Some((module, up)) = pair.iter().find_map(|(d, u)| key.strip_suffix(d).map(|m| (m.to_string(), format!("{m}{u}")))) {
            m.pairs.insert(module, (key.clone(), up));
            continue;
        }
        if let Some(module) = key.strip_suffix(".diff") {
            m.diffs.insert(module.to_string(), key.clone());
            continue;
        }
        let kinds = [(".hada_w1_a", "LoHa"), (".lokr_w1", "LoKr"), (".lokr_w1_a", "LoKr"), (".lokr_w2", "LoKr"), (".lokr_w2_a", "LoKr"), (".oft_blocks", "OFT"), (".oft_diag", "OFT"), (".lora_mid.weight", "Tucker LoCon"), (".dora_scale", "DoRA")];
        for (suf, what) in kinds {
            if let Some(module) = key.strip_suffix(suf) {
                m.unsupported.insert(module.to_string(), what);
            }
        }
    }
    // a DoRA / Tucker module has lora factors too; it cannot be applied as a plain LoRA
    for module in m.unsupported.keys() {
        m.pairs.remove(module);
    }
    m
}

/// Strength, size and modification time of each file: a merged model is reused only for the same LoRAs.
fn fingerprint(specs: &[Spec]) -> String {
    specs
        .iter()
        .map(|s| {
            let meta = std::fs::metadata(&s.path).ok();
            let len = meta.as_ref().map(|m| m.len()).unwrap_or(0);
            let t = meta.and_then(|m| m.modified().ok()).and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_millis()).unwrap_or(0);
            format!("{}:{}:{len}:{t}", s.path.display(), s.strength)
        })
        .collect::<Vec<_>>()
        .join("|")
}

fn file_name(p: &Path) -> String {
    p.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_else(|| p.display().to_string())
}

/// Whether a module name belongs to a text encoder (kohya `lora_te*`, diffusers `text_encoder*`, ComfyUI `text_encoders.`).
pub fn is_text_encoder_module(m: &str) -> bool {
    m.starts_with("lora_te") || m.starts_with("text_encoder") || m.starts_with("text_encoders.") || m.starts_with("te_") || m.starts_with("lora_prior_te")
}

impl Merges {
    /// No LoRAs.
    pub fn none() -> Merges {
        Merges { parts: HashMap::new(), applied: Mutex::new(HashSet::new()), key: String::new(), notes: Vec::new() }
    }

    /// Read `specs` and map their modules through `map`. `what` names the model in messages ("Krea 2", ...).
    /// `te_skipped`: text-encoder modules this model does not take a LoRA on (reported, not an error).
    pub fn plan(specs: &[Spec], map: &KeyMap, what: &str) -> Result<Merges> {
        let mut parts: HashMap<String, Vec<Part>> = HashMap::new();
        let mut notes = Vec::new();
        for spec in specs {
            ensure!(spec.path.is_file(), "LoRA {} not found", spec.path.display());
            ensure!(spec.strength.is_finite(), "LoRA {}: strength {} is not a number", spec.path.display(), spec.strength);
            let name = file_name(&spec.path);
            if spec.strength == 0.0 {
                notes.push(format!("lora {name} x0: skipped"));
                continue;
            }
            let st = SafeTensors::open(&spec.path).with_context(|| format!("opening LoRA {}", spec.path.display()))?;
            let mods = modules(&st);
            let total = mods.pairs.len() + mods.diffs.len() + mods.unsupported.len();
            ensure!(total > 0, "{name}: no LoRA weights in it (expected keys like ....lora_down.weight / .lora_A.weight)");
            let mut used = 0usize;
            let mut unknown: Vec<&str> = Vec::new();
            let mut te: Vec<&str> = Vec::new();
            let fits = |module: &str| map.get(module).or_else(|| module.strip_suffix(".default").and_then(|m| map.get(m)));
            for (module, (dk, uk)) in &mods.pairs {
                let Some(t) = fits(module) else {
                    if is_text_encoder_module(module) {
                        te.push(module);
                    } else {
                        unknown.push(module);
                    }
                    continue;
                };
                let di = st.info(dk)?.clone();
                let ui = st.info(uk).with_context(|| format!("{name}: {dk} has no matching up weight {uk}"))?.clone();
                ensure!(di.shape.len() >= 2 && ui.shape.len() >= 2, "{name}: {module}: bad LoRA shapes {:?} / {:?}", di.shape, ui.shape);
                let r = di.shape[0];
                let k: usize = di.shape[1..].iter().product();
                let n = ui.shape[0];
                ensure!(ui.shape[1..].iter().product::<usize>() == r, "{name}: {module}: up {:?} does not fit down {:?} (a conv LoRA with a non-1x1 up?)", ui.shape, di.shape);
                let alpha_name = format!("{module}.alpha");
                let alpha = if st.has(&alpha_name) { st.f32s(&alpha_name)?.first().copied().unwrap_or(r as f32) } else { r as f32 };
                let scale = spec.strength * alpha / r as f32;
                let (row0, want) = match t.rows {
                    Some((r0, w)) => (r0, Some(w)),
                    None => (0, None),
                };
                if let Some(w) = want {
                    ensure!(n == w, "{name}: {module}: {n} outputs, but it lands on {w} rows of {} (a LoRA for another size of the model?)", t.weight);
                }
                let down = st.f32s(dk)?;
                let mut up = st.f32s(uk)?;
                for x in up.iter_mut() {
                    *x *= scale;
                }
                parts.entry(t.weight.clone()).or_default().push(Part { patch: Patch::LowRank { down, up, r }, row0, n, k, module: module.clone(), file: name.clone() });
                used += 1;
            }
            for (module, key) in &mods.diffs {
                let Some(t) = fits(module) else {
                    if is_text_encoder_module(module) {
                        te.push(module);
                    } else {
                        unknown.push(module);
                    }
                    continue;
                };
                let info = st.info(key)?.clone();
                if info.shape.len() < 2 {
                    continue; // norm / bias diffs: not merged
                }
                let n = info.shape[0];
                let k: usize = info.shape[1..].iter().product();
                let mut d = st.f32s(key)?;
                for x in d.iter_mut() {
                    *x *= spec.strength;
                }
                let row0 = t.rows.map(|(r0, _)| r0).unwrap_or(0);
                parts.entry(t.weight.clone()).or_default().push(Part { patch: Patch::Full(d), row0, n, k, module: module.clone(), file: name.clone() });
                used += 1;
            }
            if used == 0 {
                let example = unknown.first().or(te.first()).copied().unwrap_or("?");
                if !te.is_empty() && unknown.is_empty() {
                    bail!("{name}: it only patches the text encoder ({} modules, e.g. {example}), which {what} models take no LoRA on", te.len());
                }
                bail!("{name}: none of its {total} modules belong to a {what} model (e.g. {example}); is it a LoRA for another architecture?");
            }
            notes.push(format!("lora {name} x{}: {used} weights", spec.strength));
            if !te.is_empty() {
                notes.push(format!("  {name}: {} text encoder module(s) skipped ({what} text encoders take no LoRA here)", te.len()));
            }
            if !unknown.is_empty() {
                notes.push(format!("  {name}: {} module(s) the model does not have, skipped (e.g. {})", unknown.len(), unknown[0]));
            }
            let mut kinds: Vec<&str> = mods.unsupported.values().copied().collect();
            kinds.sort();
            kinds.dedup();
            if !kinds.is_empty() {
                notes.push(format!("  {name}: {} {} module(s) skipped (only plain LoRA / LoCon factors are applied)", mods.unsupported.len(), kinds.join(" / ")));
            }
            drop(st);
        }
        Ok(Merges { parts, applied: Mutex::new(HashSet::new()), key: fingerprint(specs), notes })
    }

    pub fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }
    /// Whether any LoRA patches `weight` (a full tensor name).
    pub fn targets(&self, weight: &str) -> bool {
        self.parts.contains_key(weight)
    }
    /// The parts that patch `weight` [n, k], checked against its shape; marks it applied.
    pub fn take(&self, weight: &str, n: usize, k: usize) -> Result<&[Part]> {
        let Some(ps) = self.parts.get(weight) else { return Ok(&[]) };
        for p in ps {
            ensure!(p.k == k && p.row0 + p.n <= n, "{}: {} ({} x {}) does not fit {weight} ({n} x {k}); is the LoRA for another model or size?", p.file, p.module, p.n, p.k);
        }
        self.applied.lock().unwrap().insert(weight.to_string());
        Ok(ps)
    }
    /// Add the parts of `weight` to its f32 values [n, k] (row-major, a conv's [co, ci, kh, kw] flattened).
    pub fn apply_host(&self, weight: &str, w: &mut [f32], n: usize, k: usize) -> Result<()> {
        ensure!(w.len() == n * k, "{weight}: {} values, expected {n} x {k}", w.len());
        for p in self.take(weight, n, k)? {
            let d = p.delta();
            for (o, x) in w[p.row0 * k..(p.row0 + p.n) * k].iter_mut().zip(d) {
                *o += x;
            }
        }
        Ok(())
    }
    /// Patched weights under `prefix` that were not applied (a weight the model reads some other way), for a warning.
    pub fn unapplied(&self, prefix: &str) -> Vec<String> {
        let done = self.applied.lock().unwrap();
        let mut v: Vec<String> = self.parts.keys().filter(|w| w.starts_with(prefix) && !done.contains(*w)).cloned().collect();
        v.sort();
        v
    }
    /// The parts whose weights are under `prefix` move to a new set (SDXL: the UNet's and the text encoders' halves).
    pub fn split_off(&mut self, prefix: &str) -> Merges {
        let keys: Vec<String> = self.parts.keys().filter(|w| w.starts_with(prefix)).cloned().collect();
        let mut parts = HashMap::new();
        for k in keys {
            let v = self.parts.remove(&k).unwrap();
            parts.insert(k, v);
        }
        Merges { parts, applied: Mutex::new(HashSet::new()), key: self.key.clone(), notes: Vec::new() }
    }
}

/// Write a warning line for weights a LoRA patches that the loader never built through a merging path.
pub fn warn_unapplied(m: &Merges, prefix: &str) {
    let left = m.unapplied(prefix);
    if !left.is_empty() {
        crate::info!("  lora: {} weight(s) the engine does not merge into were left as they are (e.g. {})", left.len(), left[0]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_strength() {
        assert_eq!(Spec::parse("a.safetensors:0.75"), Spec { path: "a.safetensors".into(), strength: 0.75 });
        assert_eq!(Spec::parse(r"C:\l\x.safetensors"), Spec { path: r"C:\l\x.safetensors".into(), strength: 1.0 });
        assert_eq!(Spec::parse(r"C:\l\x.safetensors:1.5"), Spec { path: r"C:\l\x.safetensors".into(), strength: 1.5 });
    }

    #[test]
    fn generic_spellings() {
        let mut m = KeyMap::new();
        m.add_model(["model.diffusion_model.blocks.0.attn.wq.weight", "model.diffusion_model.blocks.0.attn.qknorm.qnorm.scale"], "model.diffusion_model.");
        let t = Target::whole("model.diffusion_model.blocks.0.attn.wq.weight");
        for k in ["blocks.0.attn.wq", "diffusion_model.blocks.0.attn.wq", "transformer.blocks.0.attn.wq", "lora_unet_blocks_0_attn_wq", "lycoris_blocks_0_attn_wq", "model.diffusion_model.blocks.0.attn.wq", "base_model.model.blocks.0.attn.wq"] {
            assert_eq!(m.get(k), Some(&t), "{k}");
        }
        assert!(m.get("blocks.0.attn.qknorm.qnorm").is_none());
    }

    #[test]
    fn delta_matches_naive() {
        let (n, k, r) = (5, 7, 3);
        let down: Vec<f32> = (0..r * k).map(|i| (i as f32 * 0.37).sin()).collect();
        let up: Vec<f32> = (0..n * r).map(|i| (i as f32 * 0.91).cos()).collect();
        let p = Part { patch: Patch::LowRank { down: down.clone(), up: up.clone(), r }, row0: 0, n, k, module: "m".into(), file: "f".into() };
        let d = p.delta();
        for i in 0..n {
            for j in 0..k {
                let want: f32 = (0..r).map(|x| up[i * r + x] * down[x * k + j]).sum();
                assert!((d[i * k + j] - want).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn take_checks_shape_and_marks() {
        let mut parts = HashMap::new();
        parts.insert("w".to_string(), vec![Part { patch: Patch::Full(vec![1.0; 2 * 4]), row0: 2, n: 2, k: 4, module: "m".into(), file: "f".into() }]);
        let m = Merges { parts, applied: Mutex::new(HashSet::new()), key: String::new(), notes: Vec::new() };
        assert_eq!(m.unapplied(""), vec!["w".to_string()]);
        assert!(m.take("w", 3, 4).is_err());
        let mut w = vec![0f32; 4 * 4];
        m.apply_host("w", &mut w, 4, 4).unwrap();
        assert_eq!(&w[..8], &[0.0; 8]);
        assert_eq!(&w[8..], &[1.0; 8]);
        assert!(m.unapplied("").is_empty());
    }

    /// A safetensors file of f32 tensors (name, shape, values).
    pub(crate) fn write_st(path: &Path, tensors: &[(&str, Vec<usize>, Vec<f32>)]) {
        let mut header = serde_json::Map::new();
        let mut data: Vec<u8> = Vec::new();
        for (name, shape, v) in tensors {
            let start = data.len();
            for x in v {
                data.extend_from_slice(&x.to_le_bytes());
            }
            header.insert(name.to_string(), serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [start, data.len()]}));
        }
        let h = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut out = (h.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(&h);
        out.extend_from_slice(&data);
        std::fs::write(path, out).unwrap();
    }

    #[test]
    fn plan_maps_scales_and_reports() {
        let dir = std::env::temp_dir().join(format!("lora-merge-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (n, k, r) = (4usize, 3usize, 2usize);
        let down: Vec<f32> = (0..r * k).map(|i| i as f32 * 0.5 - 1.0).collect();
        let up: Vec<f32> = (0..n * r).map(|i| 1.0 - i as f32 * 0.25).collect();
        let lora = dir.join("l.safetensors");
        write_st(
            &lora,
            &[
                ("lora_unet_blocks_0_attn_wq.lora_down.weight", vec![r, k], down.clone()),
                ("lora_unet_blocks_0_attn_wq.lora_up.weight", vec![n, r], up.clone()),
                ("lora_unet_blocks_0_attn_wq.alpha", vec![], vec![1.0]),
                ("lora_unet_not_in_model.lora_down.weight", vec![r, k], down.clone()),
                ("lora_unet_not_in_model.lora_up.weight", vec![n, r], up.clone()),
                ("lora_te_layers_0_mlp.lora_down.weight", vec![r, k], down.clone()),
                ("lora_te_layers_0_mlp.lora_up.weight", vec![n, r], up.clone()),
            ],
        );
        let mut map = KeyMap::new();
        map.add_model(["model.diffusion_model.blocks.0.attn.wq.weight"], "model.diffusion_model.");
        let m = Merges::plan(&[Spec { path: lora.clone(), strength: 0.5 }], &map, "Test").unwrap();
        assert!(m.notes.iter().any(|n| n.contains("1 weights")), "{:?}", m.notes);
        assert!(m.notes.iter().any(|n| n.contains("text encoder")), "{:?}", m.notes);
        assert!(m.notes.iter().any(|n| n.contains("does not have")), "{:?}", m.notes);
        let w = "model.diffusion_model.blocks.0.attn.wq.weight";
        let mut vals = vec![0f32; n * k];
        m.apply_host(w, &mut vals, n, k).unwrap();
        let scale = 0.5 * 1.0 / r as f32; // strength * alpha / rank
        for i in 0..n {
            for j in 0..k {
                let want: f32 = (0..r).map(|x| up[i * r + x] * down[x * k + j]).sum::<f32>() * scale;
                assert!((vals[i * k + j] - want).abs() < 1e-5);
            }
        }
        // a LoRA for another model is refused
        let mut other = KeyMap::new();
        other.add_model(["model.diffusion_model.layers.0.proj.q.weight"], "model.diffusion_model.");
        let e = Merges::plan(&[Spec { path: lora.clone(), strength: 1.0 }], &other, "Test").err().unwrap().to_string();
        assert!(e.contains("another architecture"), "{e}");
        // a slice of a fused weight must have its width
        let mut sliced = KeyMap::new();
        sliced.insert("lora_unet_blocks_0_attn_wq", Target::rows("qkv.weight", 4, 5));
        assert!(Merges::plan(&[Spec { path: lora, strength: 1.0 }], &sliced, "Test").is_err());
        std::fs::remove_dir_all(&dir).ok();
    }
}
