//! Gemma 4 vision transformer. Reuses the 72-wide split-bf16 attention
//! kernel and tensor-core GEMMs of the Qwen tower.
use crate::cuda::{Arg, Device};
use crate::gguf::{GgmlType, Gguf};
use crate::ops::{self, view, Act, Epi};
use crate::tensor::{DType::*, Tensor};
use crate::vision::Prepared;
use anyhow::{ensure, Result};
use std::sync::Arc;

struct Block {
    norm1: Tensor,
    norm2: Tensor,
    qkv: Tensor,
    q_norm: Tensor,
    k_norm: Tensor,
    out: Tensor,
    attn_post: Tensor,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
    ffn_post: Tensor,
}

pub struct GemmaVision {
    dev: Arc<Device>,
    blocks: Vec<Block>,
    patch: Tensor,
    position: Tensor,
    std_bias: Tensor,
    std_scale: Tensor,
    project: Tensor,
    eps: f32,
    pub vram_bytes: usize,
}

impl GemmaVision {
    pub fn load(dev: Arc<Device>, g: &Gguf, out: usize) -> Result<Self> {
        ensure!(
            g.s("clip.vision.projector_type") == Some("gemma4v")
                && g.u("clip.vision.patch_size")? == 16
                && g.u("clip.vision.projection_dim")? == out,
            "expected a matching Gemma 4 vision projector"
        );
        let c = g.u("clip.vision.embedding_length")?;
        let f = g.u("clip.vision.feed_forward_length")?;
        ensure!(c == 72 * g.u("clip.vision.attention.head_count")? && c > 0 && f > 0 && f % 8 == 0, "unsupported Gemma vision dimensions");
        let eps = g.f("clip.vision.attention.layer_norm_epsilon")? as f32;
        let vector = |name: &str, n| -> Result<Tensor> {
            let v = g.f32(name)?;
            ensure!(v.len() == n, "bad {name} size");
            Tensor::from_f32(&dev, &v, &[n])
        };
        let weight = |names: &[String], n, k| -> Result<Tensor> {
            let mut vals = Vec::new();
            for name in names {
                let t = g.tensor(name)?;
                ensure!(t.numel() == n * k, "bad {name} size");
                if t.ty == GgmlType::BF16 {
                    vals.extend(g.data(t).chunks_exact(2).map(|p| u16::from_le_bytes([p[0], p[1]])));
                } else {
                    vals.extend(g.f32(name)?.into_iter().map(crate::tensor::bf16_bits));
                }
            }
            Tensor::from_bf16(&dev, &vals, &[n * names.len(), k])
        };
        let mut blocks = Vec::new();
        for i in 0..g.u("clip.vision.block_count")? {
            let name = |s: &str| format!("v.blk.{i}.{s}.weight");
            blocks.push(Block {
                norm1: vector(&name("ln1"), c)?,
                norm2: vector(&name("ln2"), c)?,
                qkv: weight(&[name("attn_q"), name("attn_k"), name("attn_v")], c, c)?,
                q_norm: vector(&name("attn_q_norm"), 72)?,
                k_norm: vector(&name("attn_k_norm"), 72)?,
                out: weight(&[name("attn_out")], c, c)?,
                attn_post: vector(&name("attn_post_norm"), c)?,
                gate: weight(&[name("ffn_gate")], f, c)?,
                up: weight(&[name("ffn_up")], f, c)?,
                down: weight(&[name("ffn_down")], c, f)?,
                ffn_post: vector(&name("ffn_post_norm"), c)?,
            });
        }
        ensure!(!blocks.is_empty(), "empty vision tower");
        let pos = g.tensor("v.position_embd.weight")?;
        ensure!(pos.dims.len() == 3 && pos.dims[0] == c && pos.dims[2] == 2, "bad XY position table");
        Ok(Self {
            blocks,
            patch: weight(&["v.patch_embd.weight".into()], c, 768)?,
            position: vector("v.position_embd.weight", pos.numel())?,
            std_bias: vector("v.std_bias", c)?,
            std_scale: vector("v.std_scale", c)?,
            project: weight(&["mm.input_projection.weight".into()], out, c)?,
            eps,
            vram_bytes: g.tensor_bytes(),
            dev,
        })
    }

    pub fn encode(&self, img: &Prepared) -> Result<Vec<f32>> {
        let d = &*self.dev;
        let (h, w) = (img.h / 16, img.w / 16);
        let n = w * h;
        let c = self.patch.dim(0);
        let heads = c / 72;
        let f = self.blocks[0].gate.dim(0);
        let len = self.position.numel() / (2 * c);
        ensure!(w.max(h) <= len && n == 9 * img.tokens(), "invalid Gemma image grid");
        let mut pixels = Vec::with_capacity(n * 768);
        for y in 0..h {
            for x in 0..w {
                for ch in 0..3 {
                    for r in 0..16 {
                        let off = (ch * img.h + y * 16 + r) * img.w + x * 16;
                        pixels.extend(img.chw[off..off + 16].iter().map(|v| crate::tensor::bf16_bits(*v)));
                    }
                }
            }
        }
        let patches = Tensor::from_bf16(d, &pixels, &[n, 768])?;
        let x = Tensor::new(d, F32, &[n, c])?;
        let y = Tensor::new(d, F32, &[n, c])?;
        let attn = Tensor::new(d, F32, &[n, c])?;
        let tmp = Tensor::new(d, BF16, &[n * f.max(3 * c)])?;
        let lo = Tensor::new(d, BF16, &[n * 3 * c])?;
        let gate = Tensor::new(d, F32, &[n, f])?;
        let up = Tensor::new(d, F32, &[n, f])?;
        let qkv = Tensor::new(d, F32, &[n, 3 * c])?;
        let mat = |a: &Tensor, b: &Tensor, o: &Tensor| ops::gemm_bf16(d, a, b, None, Act::None, Epi::Store, o);
        let act = view(&tmp, BF16, &[n, c]);
        let post = |norm: &Tensor| {
            d.launch(
                "k_g4_post",
                (n as u32, 1, 1),
                (256, 1, 1),
                0,
                &[x.ptr.into(), y.ptr.into(), norm.ptr.into(), c.into(), self.eps.into(), Arg::F32(1.)],
            )
        };
        mat(&patches, &self.patch, &x)?;
        d.launch_n("k_g4_pos", n * c, &[x.ptr.into(), self.position.ptr.into(), n.into(), w.into(), c.into(), len.into()])?;
        for b in &self.blocks {
            ops::rmsnorm(d, &x, n, c, &b.norm1, self.eps, None, Some(&act))?;
            mat(&act, &b.qkv, &qkv)?;
            d.launch_n(
                "k_g4_vision_qkv",
                n * 3 * heads * 32,
                &[qkv.ptr.into(), b.q_norm.ptr.into(), b.k_norm.ptr.into(), n.into(), w.into(), heads.into(), self.eps.into()],
            )?;
            d.launch_n("k_split_hilo_bf16", n * 3 * c, &[qkv.ptr.into(), tmp.ptr.into(), lo.ptr.into(), Arg::I64((n * 3 * c) as i64)])?;
            d.launch(
                "k_attn_split_d72",
                (n.div_ceil(128) as u32, heads as u32, 1),
                (256, 1, 1),
                ops::VIS_ATTN_SMEM,
                &[tmp.ptr.into(), lo.ptr.into(), attn.ptr.into(), n.into(), heads.into(), std::f32::consts::LOG2_E.into()],
            )?;
            ops::to_bf16(d, &attn, &act)?;
            mat(&act, &b.out, &y)?;
            post(&b.attn_post)?;
            ops::rmsnorm(d, &x, n, c, &b.norm2, self.eps, None, Some(&act))?;
            mat(&act, &b.gate, &gate)?;
            mat(&act, &b.up, &up)?;
            d.launch_n("k_g4_geglu", n * f, &[gate.ptr.into(), up.ptr.into(), Arg::Ptr(0), tmp.ptr.into(), (n * f).into()])?;
            mat(&view(&tmp, BF16, &[n, f]), &b.down, &y)?;
            post(&b.ffn_post)?;
        }
        let rows = n / 9;
        d.launch(
            "k_g4_pool",
            (rows as u32, 1, 1),
            (256, 1, 1),
            0,
            &[x.ptr.into(), self.std_bias.ptr.into(), self.std_scale.ptr.into(), y.ptr.into(), w.into(), c.into(), self.eps.into()],
        )?;
        let pooled = view(&tmp, BF16, &[rows, c]);
        ops::to_bf16(d, &view(&y, F32, &[rows, c]), &pooled)?;
        let out = Tensor::new(d, F32, &[rows, self.project.dim(0)])?;
        mat(&pooled, &self.project, &out)?;
        out.to_f32_vec(d)
    }
}
