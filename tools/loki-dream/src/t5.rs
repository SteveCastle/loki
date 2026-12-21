//! T5-XXL v1.1 encoder (FLUX.1's text encoder), from the HF / ComfyUI single file (`t5xxl_fp16.safetensors`:
//! `encoder.block.N.layer.0.SelfAttention.{q,k,v,o}`, `layer.1.DenseReluDense.{wi_0,wi_1,wo}`, RMS layer norms,
//! `shared` embedding). Follows ComfyUI's `comfy/text_encoders/t5.py`:
//!   - 24 blocks, d_model 4096, 64 heads x 64, gated-GELU (tanh) FFN 10240, no biases;
//!   - T5LayerNorm = x * rsqrt(mean(x^2) + 1e-6) * w (no mean, no bias), pre-norm residual blocks, final norm;
//!   - attention without the 1/sqrt(d) scale, plus a learned relative position bias (32 buckets, max distance 128,
//!     bidirectional) from block 0 shared by every block;
//!   - no attention mask: FLUX.1 encodes the prompt padded to 256 tokens and conditions on all of them.
//!
//! Weights run in bf16 (the reference model was trained in bf16; fp16 files are converted as they load).
use crate::cuda::{Arg, Device};
use crate::linear::{self, Lin, Want};
use crate::ops::{self, Epi};
use crate::safetensors::SafeTensors;
use crate::tensor::{DType, Tensor};
use crate::weights::Loader;
use anyhow::{ensure, Context, Result};
use std::path::Path;
use std::sync::Arc;

const EPS: f32 = 1e-6;
const HD: usize = 64;
const BUCKETS: usize = 32;
const MAX_DISTANCE: f32 = 128.0;
/// ComfyUI pads FLUX.1's T5 prompt to at least this many tokens (`min_length=256`).
pub const MIN_TOKENS: usize = 256;
pub const PAD: u32 = 0;

struct Block {
    ln0: Tensor,
    qkv: Lin,
    o: Lin,
    ln1: Tensor,
    wi: Lin,
    wo: Lin,
}

pub struct T5 {
    dev: Arc<Device>,
    pub dim: usize,
    heads: usize,
    ff: usize,
    emb: Tensor,
    /// relative attention bias [32, heads] f32
    rel: Tensor,
    blocks: Vec<Block>,
    final_ln: Tensor,
}

/// The bucket of a relative position (key - query), ComfyUI's `_relative_position_bucket(bidirectional=True)`.
pub fn bucket(rel: i64) -> i32 {
    let half = (BUCKETS / 2) as i64;
    let base = if rel > 0 { half } else { 0 };
    let n = rel.abs();
    let max_exact = half / 2;
    if n < max_exact {
        return (base + n) as i32;
    }
    // f32 like the reference (the divisor is a Python float cast to f32)
    let denom = ((MAX_DISTANCE as f64) / max_exact as f64).ln() as f32;
    let large = max_exact + ((n as f32 / max_exact as f32).ln() / denom * (half - max_exact) as f32) as i64;
    (base + large.min(half - 1)) as i32
}

impl T5 {
    pub fn load(dev: Arc<Device>, path: &Path) -> Result<T5> {
        let st = SafeTensors::open(path)?;
        // `encoder.` (HF / ComfyUI) or under a checkpoint's text encoder prefix
        let p = ["", "text_encoders.t5xxl.transformer.", "t5xxl.transformer."].into_iter().find(|p| st.has(&format!("{p}encoder.final_layer_norm.weight"))).with_context(|| format!("{} is not a T5 encoder (no encoder.final_layer_norm)", path.display()))?;
        let n = |s: &str| format!("{p}{s}");
        let mut l = Loader::new(&st, dev.clone());
        let t0 = std::time::Instant::now();
        let emb_name = if st.has(&n("shared.weight")) { n("shared.weight") } else { n("encoder.embed_tokens.weight") };
        let emb = linear::small_bf16(&mut l, &emb_name)?;
        let dim = emb.shape[1];
        let rel_name = n("encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight");
        ensure!(st.has(&rel_name), "{}: no relative attention bias (UMT5 is not supported; FLUX.1 uses T5-XXL v1.1)", path.display());
        let rel_host = st.f32s(&rel_name)?;
        let heads = st.info(&rel_name)?.shape[1];
        ensure!(heads * HD == dim, "T5: {heads} heads of {HD} != {dim}");
        ensure!(!st.has(&n("encoder.block.1.layer.0.SelfAttention.relative_attention_bias.weight")), "T5: per-block position biases (UMT5) are not supported");
        let mut blocks = Vec::new();
        while st.has(&n(&format!("encoder.block.{}.layer.0.layer_norm.weight", blocks.len()))) {
            let b = n(&format!("encoder.block.{}.layer.", blocks.len()));
            let a = format!("{b}0.SelfAttention.");
            let f = format!("{b}1.DenseReluDense.");
            blocks.push(Block {
                ln0: linear::small_bf16(&mut l, &format!("{b}0.layer_norm.weight"))?,
                qkv: linear::lin_cat(&mut l, &[&format!("{a}q"), &format!("{a}k"), &format!("{a}v")], Want::Bf16)?,
                o: linear::lin(&mut l, &format!("{a}o"), Want::Bf16)?,
                ln1: linear::small_bf16(&mut l, &format!("{b}1.layer_norm.weight"))?,
                wi: linear::lin_cat(&mut l, &[&format!("{f}wi_0"), &format!("{f}wi_1")], Want::Bf16)?,
                wo: linear::lin(&mut l, &format!("{f}wo"), Want::Bf16)?,
            });
        }
        ensure!(!blocks.is_empty(), "T5: no encoder blocks");
        let ff = blocks[0].wo.k();
        let final_ln = linear::small_bf16(&mut l, &n("encoder.final_layer_norm.weight"))?;
        let rel = Tensor::from_f32(&dev, &rel_host, &[BUCKETS, heads])?;
        crate::info!("  t5: {} blocks, {:.1} GB uploaded in {:.1}s", blocks.len(), l.uploaded as f64 / 1e9, t0.elapsed().as_secs_f64());
        drop(l);
        st.drop_in_background();
        Ok(T5 { dev, dim, heads, ff, emb, rel, blocks, final_ln })
    }

    /// The final hidden states [ids.len(), dim] bf16 of one token sequence (no mask).
    pub fn encode(&self, ids: &[u32]) -> Result<Tensor> {
        let dev = &self.dev;
        let (s, d) = (ids.len(), self.dim);
        ensure!(s > 0, "T5: empty input");
        let ids_i: Vec<i32> = ids.iter().map(|&x| x as i32).collect();
        let ids_t = Tensor::from_buf(dev.upload(&ids_i)?, DType::F32, &[s]);
        let buckets: Vec<i32> = (0..2 * s - 1).map(|r| bucket(r as i64 - (s as i64 - 1))).collect();
        let bucket_t = Tensor::from_buf(dev.upload(&buckets)?, DType::F32, &[2 * s - 1]);
        let mut cur = Tensor::new(dev, DType::BF16, &[s, d])?;
        dev.launch_n("k_embed_bf16", s * d, &[Arg::Ptr(self.emb.ptr), Arg::Ptr(ids_t.ptr), Arg::Ptr(cur.ptr), Arg::I32(s as i32), Arg::I32(d as i32)])?;
        let mut other = Tensor::new(dev, DType::BF16, &[s, d])?;
        let normed = Tensor::new(dev, DType::BF16, &[s, d])?;
        let qkv = Tensor::new(dev, DType::BF16, &[s, 3 * d])?;
        let att = Tensor::new(dev, DType::BF16, &[s, d])?;
        let hid2 = Tensor::new(dev, DType::BF16, &[s, 2 * self.ff])?;
        let hid = Tensor::new(dev, DType::BF16, &[s, self.ff])?;
        for b in &self.blocks {
            ops::rmsnorm(dev, &cur, Some(&b.ln0), false, EPS, &normed)?;
            b.qkv.forward(dev, &normed, None, Epi::Store, &qkv)?;
            ops::t5_attention(dev, &qkv, s, self.heads, &self.rel, &bucket_t, &att)?;
            b.o.forward(dev, &att, None, Epi::AddRes(&cur), &other)?;
            std::mem::swap(&mut cur, &mut other);
            ops::rmsnorm(dev, &cur, Some(&b.ln1), false, EPS, &normed)?;
            b.wi.forward(dev, &normed, None, Epi::Store, &hid2)?;
            ops::geglu(dev, &hid2, &hid)?;
            b.wo.forward(dev, &hid, None, Epi::AddRes(&cur), &other)?;
            std::mem::swap(&mut cur, &mut other);
        }
        let out = Tensor::new(dev, DType::BF16, &[s, d])?;
        ops::rmsnorm(dev, &cur, Some(&self.final_ln), false, EPS, &out)?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buckets_like_comfy() {
        // values from ComfyUI's _relative_position_bucket(bidirectional=True, 32, 128)
        assert_eq!(bucket(0), 0);
        assert_eq!(bucket(-1), 1);
        assert_eq!(bucket(1), 17);
        assert_eq!(bucket(-7), 7);
        assert_eq!(bucket(-8), 8);
        assert_eq!(bucket(-12), 9);
        assert_eq!(bucket(-16), 10);
        assert_eq!(bucket(-127), 15);
        assert_eq!(bucket(-500), 15);
        assert_eq!(bucket(500), 31);
        assert_eq!(bucket(20), 26);
        assert_eq!(bucket(-32), 12);
        assert_eq!(bucket(-64), 14);
        assert_eq!(bucket(-128), 15);
    }
}
