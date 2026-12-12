//! LoRAs on Qwen4's projections, applied unmerged: y = W x + scale * (alpha / r) * B (A x).
//!
//! File format (shared with the native trainer and the llama.cpp converter; see voice-lora/NATIVE_TRAINER_PLAN.md):
//! safetensors with `blk.{L}.{tensor}.lora_a` [r, K] and `blk.{L}.{tensor}.lora_b` [N, r] (BF16, F16 or F32), where
//! `{tensor}` is the base GGUF weight's name without `.weight` (GGUF layout: merged / V-head-reordered rows exactly as
//! in the base file), and metadata `lora_alpha` (default: the rank) and `rank`.
//!
//! Every targeted linear keeps its quantized weight and gets two small extra products. Several LoRAs stack by
//! concatenating their ranks (zero-padded to a multiple of 8 for the tensor-core GEMM), with scale * alpha / r folded
//! into B: A [R, K] and B [N, R] in bf16. Prefill (bf16 GEMM path): t = x A^T (bf16), then out += t B^T through the
//! GEMM's add-residual epilogue. Decode (q8 GEMV path, <= 8 rows): both products in one kernel from the f32 rows
//! (k_lora_gemv; projections that read the same rows, e.g. attn_q/k/v, share one launch).
use crate::cuda::{Arg, Device};
use crate::ops::{self, Epi};
use crate::tensor::{bf16_bits, DType, Tensor};
use anyhow::{bail, ensure, Context, Result};
use std::collections::BTreeMap;
use std::path::PathBuf;

/// Largest combined rank of one linear (the decode kernel keeps 8 rows of t in shared memory).
pub const MAX_RANK: usize = 1024;

/// A LoRA file and its scale, as given on the command line (`FILE[:SCALE]`).
#[derive(Clone, Debug)]
pub struct LoraSpec {
    pub path: PathBuf,
    pub scale: f32,
}

impl LoraSpec {
    pub fn parse(s: &str) -> Result<LoraSpec> {
        if let Some((p, v)) = s.rsplit_once(':') {
            if let Ok(x) = v.trim().parse::<f32>() {
                if !p.is_empty() {
                    ensure!(x.is_finite(), "--lora {s}: the scale must be a finite number");
                    return Ok(LoraSpec { path: PathBuf::from(p), scale: x });
                }
            }
        }
        Ok(LoraSpec { path: PathBuf::from(s), scale: 1.0 })
    }
}

/// What a loaded LoRA set depends on (paths, scales, file sizes and times): equal keys need no reload.
pub fn key(specs: &[LoraSpec]) -> String {
    specs
        .iter()
        .map(|s| {
            let m = std::fs::metadata(&s.path).ok();
            let len = m.as_ref().map(|m| m.len()).unwrap_or(0);
            let t = m.and_then(|m| m.modified().ok()).and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_nanos()).unwrap_or(0);
            format!("{}:{}:{len}:{t}", s.path.display(), s.scale)
        })
        .collect::<Vec<_>>()
        .join("|")
}

/// One tensor pair of a LoRA file, as f32.
pub struct LoraPair {
    pub layer: usize,
    /// the base weight's name without `blk.{L}.` and `.weight`, e.g. `attn_qkv_gate`
    pub name: String,
    /// [r, k]
    pub a: Vec<f32>,
    /// [n, r]
    pub b: Vec<f32>,
    pub r: usize,
    pub k: usize,
    pub n: usize,
}

/// A LoRA file: its pairs (sorted by layer, then name) and alpha.
pub struct LoraFile {
    pub path: PathBuf,
    pub alpha: Option<f32>,
    pub pairs: Vec<LoraPair>,
}

impl LoraFile {
    /// alpha / r of a pair (alpha defaults to the rank).
    pub fn ratio(&self, p: &LoraPair) -> f32 {
        self.alpha.unwrap_or(p.r as f32) / p.r as f32
    }
}

struct StInfo {
    dtype: String,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

fn values(bytes: &[u8], dtype: &str, n: usize, what: &str) -> Result<Vec<f32>> {
    Ok(match dtype {
        "F32" => bytes.chunks_exact(4).take(n).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
        "BF16" => bytes.chunks_exact(2).take(n).map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).collect(),
        "F16" => bytes.chunks_exact(2).take(n).map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).collect(),
        o => bail!("{what}: dtype {o} (want BF16, F16 or F32)"),
    })
}

/// Read and check a LoRA file's structure (names, pairs, ranks); shapes against the model are checked by the caller.
pub fn read(path: &std::path::Path) -> Result<LoraFile> {
    let p = path.display();
    let bytes = std::fs::read(path).with_context(|| format!("reading LoRA {p}"))?;
    ensure!(bytes.len() >= 8, "{p}: not a safetensors file");
    let hl = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    ensure!(8 + hl <= bytes.len(), "{p}: not a safetensors file (header length {hl})");
    let head: serde_json::Value = serde_json::from_slice(&bytes[8..8 + hl]).with_context(|| format!("{p}: not a safetensors file (bad header)"))?;
    let obj = head.as_object().with_context(|| format!("{p}: not a safetensors file"))?;
    let data = &bytes[8 + hl..];
    let mut alpha = None;
    let mut infos: BTreeMap<String, StInfo> = BTreeMap::new();
    for (k, v) in obj {
        if k == "__metadata__" {
            if let Some(a) = v.get("lora_alpha") {
                let s = a.as_str().map(str::to_string).unwrap_or_else(|| a.to_string());
                let x: f32 = s.trim().parse().map_err(|_| anyhow::anyhow!("{p}: metadata lora_alpha {s:?} is not a number"))?;
                ensure!(x.is_finite() && x > 0.0, "{p}: metadata lora_alpha {x} must be positive");
                alpha = Some(x);
            }
            continue;
        }
        let dtype = v.get("dtype").and_then(|d| d.as_str()).with_context(|| format!("{p}: {k}: no dtype"))?.to_string();
        let shape: Vec<usize> = v.get("shape").and_then(|s| s.as_array()).with_context(|| format!("{p}: {k}: no shape"))?.iter().map(|d| d.as_u64().unwrap_or(0) as usize).collect();
        let off = v.get("data_offsets").and_then(|s| s.as_array()).with_context(|| format!("{p}: {k}: no data_offsets"))?;
        let (start, end) = (off.first().and_then(|x| x.as_u64()).unwrap_or(0) as usize, off.get(1).and_then(|x| x.as_u64()).unwrap_or(0) as usize);
        ensure!(start <= end && end <= data.len(), "{p}: {k}: data out of range");
        infos.insert(k.clone(), StInfo { dtype, shape, start, end });
    }
    // modules: blk.{L}.{name} with both .lora_a and .lora_b
    let mut modules: BTreeMap<(usize, String), ()> = BTreeMap::new();
    for k in infos.keys() {
        let module = k.strip_suffix(".lora_a").or_else(|| k.strip_suffix(".lora_b"));
        let parsed = module.and_then(|m| m.strip_prefix("blk.")).and_then(|r| r.split_once('.')).and_then(|(l, n)| Some((l.parse::<usize>().ok()?, n.to_string())));
        match parsed {
            Some((l, n)) if !n.is_empty() => {
                modules.insert((l, n), ());
            }
            _ => bail!("{p}: tensor {k:?} is not a LoRA tensor of this format (want blk.N.NAME.lora_a [r, K] / blk.N.NAME.lora_b [N, r])"),
        }
    }
    ensure!(!modules.is_empty(), "{p}: no LoRA tensors (want blk.N.NAME.lora_a / .lora_b)");
    let mut pairs = Vec::with_capacity(modules.len());
    for (layer, name) in modules.into_keys() {
        let m = format!("blk.{layer}.{name}");
        let ia = infos.get(&format!("{m}.lora_a")).with_context(|| format!("{p}: {m} has lora_b but no lora_a"))?;
        let ib = infos.get(&format!("{m}.lora_b")).with_context(|| format!("{p}: {m} has lora_a but no lora_b"))?;
        ensure!(ia.shape.len() == 2 && ib.shape.len() == 2, "{p}: {m}: lora_a {:?} / lora_b {:?} must be 2-D ([r, K] / [N, r])", ia.shape, ib.shape);
        let (r, k, n) = (ia.shape[0], ia.shape[1], ib.shape[0]);
        ensure!(ib.shape[1] == r, "{p}: {m}: lora_a is [{r}, {k}] but lora_b is {:?} (want [N, {r}])", ib.shape);
        ensure!(r >= 1 && k >= 1 && n >= 1, "{p}: {m}: empty LoRA tensor");
        let size = |d: &str| if d == "F32" { 4 } else { 2 };
        ensure!(ia.end - ia.start == r * k * size(&ia.dtype) && ib.end - ib.start == n * r * size(&ib.dtype), "{p}: {m}: data size does not match the shapes");
        let a = values(&data[ia.start..ia.end], &ia.dtype, r * k, &format!("{p}: {m}.lora_a"))?;
        let b = values(&data[ib.start..ib.end], &ib.dtype, n * r, &format!("{p}: {m}.lora_b"))?;
        pairs.push(LoraPair { layer, name, a, b, r, k, n });
    }
    Ok(LoraFile { path: path.to_path_buf(), alpha, pairs })
}

/// One linear's stacked LoRA on the GPU: A [R, K] and B [N, R] (scale * alpha / r folded in), bf16, R % 8 == 0.
pub struct LoraW {
    pub a: Tensor,
    pub b: Tensor,
    pub r: usize,
}

impl LoraW {
    /// Stack `pieces` (A [r, k], B [n_real, r], factor) into one; B rows past n_real (a padded weight) stay 0.
    pub fn build(dev: &Device, pieces: &[(&[f32], &[f32], usize, f32)], k: usize, n_real: usize, n: usize) -> Result<LoraW> {
        let r_real: usize = pieces.iter().map(|p| p.2).sum();
        let r = (r_real + 7) / 8 * 8;
        ensure!(r <= MAX_RANK, "combined LoRA rank {r} exceeds {MAX_RANK}");
        ensure!(n_real <= n && k % 8 == 0, "LoRA shape {n_real}/{n} x {k} unsupported (K must be a multiple of 8)");
        let mut a = vec![0u16; r * k];
        let mut b = vec![0u16; n * r];
        let mut r0 = 0;
        for (pa, pb, pr, f) in pieces {
            for i in 0..*pr {
                for j in 0..k {
                    a[(r0 + i) * k + j] = bf16_bits(pa[i * k + j]);
                }
            }
            for row in 0..n_real {
                for i in 0..*pr {
                    b[row * r + r0 + i] = bf16_bits(pb[row * pr + i] * f);
                }
            }
            r0 += pr;
        }
        Ok(LoraW { a: Tensor::from_bf16(dev, &a, &[r, k])?, b: Tensor::from_bf16(dev, &b, &[n, r])?, r })
    }

    pub fn bytes(&self) -> usize {
        self.a.bytes() + self.b.bytes()
    }

    /// Prefill: out[M, N] (f32) += (x[M, K] (bf16) A^T) B^T; `t` is bf16 scratch of >= M * R.
    pub fn gemm(&self, dev: &Device, x: &Tensor, m: usize, out: &Tensor, t: &Tensor) -> Result<()> {
        let n = self.b.shape[0];
        ensure!(t.dtype == DType::BF16 && t.numel() >= m * self.r, "LoRA scratch too small for {m} rows");
        let tv = ops::view(t, DType::BF16, &[m, self.r]);
        let o = ops::view(out, DType::F32, &[m, n]);
        ops::gemm_bf16(dev, x, &self.a, None, ops::Act::None, Epi::Store, &tv)?;
        ops::gemm_bf16(dev, &tv, &self.b, None, ops::Act::None, Epi::AddRes(&o), &o)
    }

    /// Decode: out[M, N] += (x[M, K] (f32) A^T) B^T for M <= 8 (one launch).
    pub fn gemv(&self, dev: &Device, x: &Tensor, m: usize, out: &Tensor) -> Result<()> {
        gemv_many(dev, x, m, &[(self, out)])
    }
}

/// Outputs per block of k_lora_gemv.
const OPB: usize = 1024;
/// Projections per k_lora_gemv launch.
pub const MAX_GROUP: usize = 4;

/// Decode, several projections reading the same rows x[M, K] (f32), M <= 8: out_p += (x A_p^T) B_p^T, one launch.
pub fn gemv_many(dev: &Device, x: &Tensor, m: usize, items: &[(&LoraW, &Tensor)]) -> Result<()> {
    ensure!((1..=8).contains(&m) && !items.is_empty() && items.len() <= MAX_GROUP, "LoRA decode: {m} rows, {} projections", items.len());
    let k = items[0].0.a.shape[1];
    let mut args = vec![Arg::Ptr(x.ptr), Arg::I32(k as i32), Arg::I32(m as i32), Arg::I32(OPB as i32)];
    let (mut blocks, mut rmax) = (0, 0);
    for i in 0..MAX_GROUP {
        match items.get(i) {
            Some((w, out)) => {
                let n = w.b.shape[0];
                ensure!(w.a.shape[1] == k && out.numel() >= m * n, "LoRA decode: projection shapes");
                blocks = blocks.max((n + OPB - 1) / OPB);
                rmax = rmax.max(w.r);
                args.extend([Arg::Ptr(w.a.ptr), Arg::Ptr(w.b.ptr), Arg::Ptr(out.ptr), Arg::I32(n as i32), Arg::I32(w.r as i32)]);
            }
            None => args.extend([Arg::Ptr(0), Arg::Ptr(0), Arg::Ptr(0), Arg::I32(0), Arg::I32(0)]),
        }
    }
    dev.launch("k_lora_gemv", (blocks as u32, items.len() as u32, 1), (256, 1, 1), (m * rmax * 4) as u32, &args)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_scale() {
        let s = LoraSpec::parse("voice.safetensors:0.75").unwrap();
        assert_eq!((s.path.to_str().unwrap(), s.scale), ("voice.safetensors", 0.75));
        let s = LoraSpec::parse(r"C:\loras\x.safetensors").unwrap();
        assert_eq!((s.path.to_str().unwrap(), s.scale), (r"C:\loras\x.safetensors", 1.0));
        let s = LoraSpec::parse(r"C:\loras\x.safetensors:0").unwrap();
        assert_eq!((s.path.to_str().unwrap(), s.scale), (r"C:\loras\x.safetensors", 0.0));
    }
}
