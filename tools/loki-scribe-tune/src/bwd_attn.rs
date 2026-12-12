//! Backward of Qwen4's gated full attention (10 of the 40 layers), kernels in `kernels/attn_bwd.cu`.
//!
//! Scope: from the grad of the gated attention output `y` (= the `attn_output` linear's input; dX through
//! `attn_output` and the LoRA grads are P3b's) back to the grads of the three projection outputs: `qg` (`attn_q`:
//! per head q 256 | gate 256), `k` (`attn_k`) and `v` (`attn_v`). Frozen here: the q / k norm weights.
//!
//! # Forward with LSE
//!
//! `attn_fwd_lse` runs `k_attn_prefill_lse`: loki-scribe's `k_attn_prefill` (same code; the output is bit-identical,
//! checked by `bwd_check_mix`) that also writes each row's softmax log-sum-exp in the log2 domain
//! (`lse2 = m + log2(l)` of the scores times scale*log2(e)), f32 [HQ, T]. P4 calls it in place of
//! `k_attn_prefill` when it recomputes an attention block (fwd.rs is unchanged). `attn_fwd_lse_tc` is the same
//! contract on bf16 tensor cores (~20x faster; bf16-level differences, so use it in both forward and recompute or in
//! neither).
//!
//! # What the backward needs from the forward (P4 recomputes the block from its saved input)
//!
//! | input | shape | where the forward has it (fwd.rs `Mixer::Attn`) |
//! |---|---|---|
//! | `qg`   | f32 [T, HQ*512]  | `qg` (sc.big), the `attn_q` output: pre-norm q and the gate pre-sigmoid |
//! | `k`    | f32 [T, HK*256]  | `kk`, the `attn_k` output (pre-norm) |
//! | `q`    | f32 [T, HQ, 256] | `qf` (sc.cv), q after norm + RoPE |
//! | `kc`, `vc` | bf16 [T, HK, 256] | sc.kc / sc.vc, k after norm + RoPE and v, as the attention read them |
//! | `o`    | f32 [T, HQ*256]  | the attention output **before** the gate (fwd.rs gates `ao` in place: keep a copy, or run `attn_fwd_lse` into a separate buffer and gate a copy) |
//! | `lse2` | f32 [HQ, T]      | from `attn_fwd_lse` |
//! | `rope` | f32 [T, 32, 2]   | sc.rope (rows = positions 0..T) |
//! | `wq`, `wk` | f32 [256]    | `q_norm`, `k_norm` |
//!
//! `v` itself is not needed (its grad is dV straight through the bf16 rounding).
//!
//! # Kernels and precision
//!
//! `k_attn_gate_bwd` (dO = dy sigmoid(gate) rounded to bf16, dgate, Dsum = rowsum(dO*O) in f32, q -> bf16),
//! `k_attn_bwd_dkdv` + `k_attn_bwd_kv_reduce` (dK, dV: one CTA per 64 keys and q head, partials per q head
//! summed over the 8 q heads of each kv head in a fixed order), `k_attn_bwd_dq`, then `k_qk_norm_rope_bwd`.
//! FlashAttention-2 recurrences on bf16 tensor cores (mma.m16n8k16, f32 accumulate), causal, GQA 16/2, head dim
//! 256. P is recomputed from the bf16-rounded q against the forward's lse (computed from f32 q): the score error
//! from rounding q is ~1e-3 absolute, below P's own bf16 rounding. Deterministic (no atomics).
//!
//! VRAM at T = 2048 (`AttnBwd::new(2048)`): qb, dob 32 MiB + dsum + dK/dV partials 64 MiB + dq 32 MiB + dk 4 MiB
//! = ~132 MiB.
use anyhow::{ensure, Result};
use loki_scribe::cuda::{Arg, Device};
use loki_scribe::qwen4::Config;
use loki_scribe::tensor::{DType, Tensor};

pub const HEAD_DIM: usize = 256;
/// smem of k_attn_prefill_lse (= loki-scribe's ATTN_PREFILL_SMEM)
pub const ATTN_FWD_SMEM: u32 = 2 * 32 * 256 * 4;
/// K + V 64 rows + 2 stages x (Q + dO 16 rows) of 512 B, + 2 x 2 x 16 floats
pub const ATTN_DKDV_SMEM: u32 = (2 * 64 * 512 + 2 * 2 * 16 * 512 + 2 * 2 * 16 * 4) as u32;
/// Q + dO 64 rows + 2 stages x (K + V 16 rows) of 512 B
pub const ATTN_DQ_SMEM: u32 = (2 * 64 * 512 + 2 * 2 * 16 * 512) as u32;
/// Q hi + lo 64 rows + 2 stages x (K + V 16 rows) of 512 B
pub const ATTN_FWD_TC_SMEM: u32 = (2 * 64 * 512 + 2 * 2 * 16 * 512) as u32;

#[derive(Clone, Copy, Debug)]
pub struct AttnDims {
    /// q heads (16)
    pub hq: usize,
    /// kv heads (2)
    pub hk: usize,
    pub eps: f32,
}

impl AttnDims {
    pub fn from_config(c: &Config) -> AttnDims {
        assert_eq!(c.head_dim, HEAD_DIM, "the attention kernels assume head dim 256");
        AttnDims { hq: c.n_head, hk: c.n_head_kv, eps: c.eps }
    }
    pub fn qwen4() -> AttnDims {
        AttnDims { hq: 16, hk: 2, eps: 1e-6 }
    }
    pub fn scale(&self) -> f32 {
        1.0 / (HEAD_DIM as f32).sqrt()
    }
    pub fn scale_log2(&self) -> f32 {
        self.scale() * std::f32::consts::LOG2_E
    }
}

/// Opt the attention kernels into > 48 KB of shared memory (once per device).
pub fn init(dev: &Device) -> Result<()> {
    dev.set_max_smem("k_attn_prefill_lse", ATTN_FWD_SMEM)?;
    dev.set_max_smem("k_attn_fwd_lse_tc", ATTN_FWD_TC_SMEM)?;
    dev.set_max_smem("k_attn_bwd_dkdv", ATTN_DKDV_SMEM)?;
    dev.set_max_smem("k_attn_bwd_dq", ATTN_DQ_SMEM)
}

/// Causal attention forward with LSE for one sequence of `t` rows (positions 0..t):
/// q f32 [t, hq, 256], kc / vc bf16 [t, hk, 256] -> out f32 [t, hq, 256] (before the gate), lse2 f32 [hq, t].
pub fn attn_fwd_lse(dev: &Device, d: &AttnDims, q: &Tensor, kc: &Tensor, vc: &Tensor, out: &Tensor, lse2: &Tensor, t: usize) -> Result<()> {
    ensure!(lse2.numel() >= d.hq * t && out.numel() >= t * d.hq * HEAD_DIM);
    dev.launch(
        "k_attn_prefill_lse",
        (((t + 31) / 32) as u32, d.hq as u32, 1),
        (256, 1, 1),
        ATTN_FWD_SMEM,
        &[Arg::Ptr(q.ptr), Arg::Ptr(kc.ptr), Arg::Ptr(vc.ptr), Arg::Ptr(out.ptr), Arg::Ptr(lse2.ptr), Arg::I32(t as i32), Arg::I32(0), Arg::I32(d.hq as i32), Arg::I32(d.hk as i32), Arg::F32(d.scale_log2())],
    )
}

/// `attn_fwd_lse` on bf16 tensor cores (`k_attn_fwd_lse_tc`): same contract, ~20x faster at T = 2048; scores from q
/// split into bf16 hi + lo (f32-q accurate lse2), P rounded to bf16 for P.V (output within ~3e-3 relative of
/// `k_attn_prefill`, see `bwd_check_mix`). If P4 uses it for the
/// recompute, the training forward (fwd.rs) should use it too, so the loss and the gradient see the same function.
pub fn attn_fwd_lse_tc(dev: &Device, d: &AttnDims, q: &Tensor, kc: &Tensor, vc: &Tensor, out: &Tensor, lse2: &Tensor, t: usize) -> Result<()> {
    ensure!(lse2.numel() >= d.hq * t && out.numel() >= t * d.hq * HEAD_DIM);
    dev.launch(
        "k_attn_fwd_lse_tc",
        (((t + 63) / 64) as u32, d.hq as u32, 1),
        (256, 1, 1),
        ATTN_FWD_TC_SMEM,
        &[Arg::Ptr(q.ptr), Arg::Ptr(kc.ptr), Arg::Ptr(vc.ptr), Arg::Ptr(out.ptr), Arg::Ptr(lse2.ptr), Arg::I32(t as i32), Arg::I32(d.hq as i32), Arg::I32(d.hk as i32), Arg::F32(d.scale_log2())],
    )
}

/// The forward intermediates (see the module doc).
pub struct AttnSaved<'a> {
    pub qg: &'a Tensor,
    pub k: &'a Tensor,
    pub q: &'a Tensor,
    pub kc: &'a Tensor,
    pub vc: &'a Tensor,
    pub o: &'a Tensor,
    pub lse2: &'a Tensor,
    pub rope: &'a Tensor,
    pub wq: &'a Tensor,
    pub wk: &'a Tensor,
}

/// Scratch for sequences of up to `max_rows` rows.
pub struct AttnBwd {
    pub dims: AttnDims,
    pub max_rows: usize,
    /// q rounded to bf16 [T, hq, 256]
    pub qb: Tensor,
    /// grad of the pre-gate output, bf16 [T, hq, 256]
    pub dob: Tensor,
    /// rowsum(dO * O) f32 [hq, T]
    pub dsum: Tensor,
    pdk: Tensor,
    pdv: Tensor,
    /// grad of q after norm + rope, f32 [T, hq, 256]
    pub dq: Tensor,
    /// grad of k after norm + rope, f32 [T, hk, 256]
    pub dk: Tensor,
}

impl AttnBwd {
    /// Scratch bytes for `max_rows` rows when carved from an arena (`in_arena`).
    pub fn arena_bytes(dims: AttnDims, max_rows: usize) -> usize {
        let r = max_rows.max(1);
        let al = |b: usize| (b + 255) / 256 * 256;
        let (hq, hk) = (dims.hq, dims.hk);
        2 * al(r * hq * HEAD_DIM * 2) + al(hq * r * 4) + 3 * al(hq * r * HEAD_DIM * 4) + al(r * hk * HEAD_DIM * 4)
    }

    /// The scratch as views into `arena` (U8, >= `arena_bytes`), e.g. a region shared with other backward scratch.
    pub fn in_arena(dims: AttnDims, max_rows: usize, arena: &Tensor) -> Result<AttnBwd> {
        let r = max_rows.max(1);
        ensure!(arena.dtype == DType::U8 && arena.bytes() >= Self::arena_bytes(dims, r), "attention backward: arena too small");
        let (hq, hk) = (dims.hq, dims.hk);
        let mut a = crate::bwd_linear::Carve::new(arena);
        Ok(AttnBwd {
            dims,
            max_rows: r,
            qb: a.bf16(&[r * hq * HEAD_DIM]),
            dob: a.bf16(&[r * hq * HEAD_DIM]),
            dsum: a.f32(&[hq * r]),
            pdk: a.f32(&[hq * r * HEAD_DIM]),
            pdv: a.f32(&[hq * r * HEAD_DIM]),
            dq: a.f32(&[r * hq * HEAD_DIM]),
            dk: a.f32(&[r * hk * HEAD_DIM]),
        })
    }

    pub fn new(dev: &Device, dims: AttnDims, max_rows: usize) -> Result<AttnBwd> {
        let r = max_rows.max(1);
        let (hq, hk) = (dims.hq, dims.hk);
        let f = |n: usize| Tensor::new(dev, DType::F32, &[n]);
        Ok(AttnBwd {
            dims,
            max_rows: r,
            qb: Tensor::new(dev, DType::BF16, &[r * hq * HEAD_DIM])?,
            dob: Tensor::new(dev, DType::BF16, &[r * hq * HEAD_DIM])?,
            dsum: f(hq * r)?,
            pdk: f(hq * r * HEAD_DIM)?,
            pdv: f(hq * r * HEAD_DIM)?,
            dq: f(r * hq * HEAD_DIM)?,
            dk: f(r * hk * HEAD_DIM)?,
        })
    }

    pub fn bytes(&self) -> usize {
        [&self.qb, &self.dob, &self.dsum, &self.pdk, &self.pdv, &self.dq, &self.dk].iter().map(|t| t.bytes()).sum()
    }

    /// The whole attention mixer backward for one sequence of `t` rows:
    /// `dy` f32 [t, hq*256] (grad of the gated output) ->
    /// `dqg` f32 [t, hq*512] (grad of the attn_q output: q half and gate half; fully overwritten),
    /// `dk_in` f32 [t, hk*256] (grad of the attn_k output), `dv` f32 [t, hk*256] (grad of the attn_v output).
    pub fn backward(&self, dev: &Device, s: &AttnSaved, dy: &Tensor, t: usize, dqg: &Tensor, dk_in: &Tensor, dv: &Tensor) -> Result<()> {
        let d = &self.dims;
        let (hq, hk) = (d.hq, d.hk);
        ensure!(t >= 1 && t <= self.max_rows, "attention backward: {t} rows, scratch for {}", self.max_rows);
        for (x, n, name) in [(s.qg, t * hq * 512, "qg"), (s.k, t * hk * 256, "k"), (s.q, t * hq * 256, "q"), (s.o, t * hq * 256, "o"), (s.lse2, hq * t, "lse2"), (s.rope, t * 64, "rope"), (dy, t * hq * 256, "dy"), (dqg, t * hq * 512, "dqg"), (dk_in, t * hk * 256, "dk_in"), (dv, t * hk * 256, "dv")] {
            ensure!(x.dtype == DType::F32 && x.numel() >= n, "attention backward: {name} must be f32 with >= {n} elements");
        }
        ensure!(s.kc.dtype == DType::BF16 && s.vc.dtype == DType::BF16, "attention backward: kc / vc must be bf16");
        self.gate_bwd(dev, s, dy, t, dqg)?;
        self.core_bwd(dev, s.kc, s.vc, s.lse2, t, dv)?;
        self.norm_rope_bwd(dev, s, t, dqg, dk_in)
    }

    /// 1. gate: dy -> self.dob, self.dsum, self.qb, and the gate half of dqg.
    pub fn gate_bwd(&self, dev: &Device, s: &AttnSaved, dy: &Tensor, t: usize, dqg: &Tensor) -> Result<()> {
        let hq = self.dims.hq;
        dev.launch_n("k_attn_gate_bwd", t * hq * 32, &[Arg::Ptr(dy.ptr), Arg::Ptr(s.o.ptr), Arg::Ptr(s.qg.ptr), Arg::Ptr(s.q.ptr), Arg::Ptr(self.dob.ptr), Arg::Ptr(dqg.ptr), Arg::Ptr(self.dsum.ptr), Arg::Ptr(self.qb.ptr), Arg::I32(t as i32), Arg::I32(hq as i32)])
    }

    /// 2. the attention core: self.qb, self.dob, self.dsum + kc, vc, lse2 -> self.dq, self.dk, and dv
    /// (f32 [t, hk, 256]).
    pub fn core_bwd(&self, dev: &Device, kc: &Tensor, vc: &Tensor, lse2: &Tensor, t: usize, dv: &Tensor) -> Result<()> {
        let d = &self.dims;
        let (hq, hk) = (d.hq, d.hk);
        let nt = ((t + 63) / 64) as u32;
        dev.launch(
            "k_attn_bwd_dkdv",
            (nt, hq as u32, 1),
            (256, 1, 1),
            ATTN_DKDV_SMEM,
            &[Arg::Ptr(self.qb.ptr), Arg::Ptr(kc.ptr), Arg::Ptr(vc.ptr), Arg::Ptr(self.dob.ptr), Arg::Ptr(lse2.ptr), Arg::Ptr(self.dsum.ptr), Arg::Ptr(self.pdk.ptr), Arg::Ptr(self.pdv.ptr), Arg::I32(t as i32), Arg::I32(hq as i32), Arg::I32(hk as i32), Arg::F32(d.scale_log2()), Arg::F32(d.scale())],
        )?;
        dev.launch_n("k_attn_bwd_kv_reduce", t * hk * HEAD_DIM, &[Arg::Ptr(self.pdk.ptr), Arg::Ptr(self.pdv.ptr), Arg::Ptr(self.dk.ptr), Arg::Ptr(dv.ptr), Arg::I32(t as i32), Arg::I32(hq as i32), Arg::I32(hk as i32)])?;
        dev.launch(
            "k_attn_bwd_dq",
            (nt, hq as u32, 1),
            (256, 1, 1),
            ATTN_DQ_SMEM,
            &[Arg::Ptr(self.qb.ptr), Arg::Ptr(kc.ptr), Arg::Ptr(vc.ptr), Arg::Ptr(self.dob.ptr), Arg::Ptr(lse2.ptr), Arg::Ptr(self.dsum.ptr), Arg::Ptr(self.dq.ptr), Arg::I32(t as i32), Arg::I32(hq as i32), Arg::I32(hk as i32), Arg::F32(d.scale_log2()), Arg::F32(d.scale())],
        )
    }

    /// 3. q / k RMSNorm + RoPE: self.dq, self.dk -> the q half of dqg, dk_in.
    pub fn norm_rope_bwd(&self, dev: &Device, s: &AttnSaved, t: usize, dqg: &Tensor, dk_in: &Tensor) -> Result<()> {
        let d = &self.dims;
        dev.launch_n(
            "k_qk_norm_rope_bwd",
            t * (d.hq + d.hk) * 32,
            &[Arg::Ptr(s.qg.ptr), Arg::Ptr(s.k.ptr), Arg::Ptr(s.wq.ptr), Arg::Ptr(s.wk.ptr), Arg::Ptr(s.rope.ptr), Arg::Ptr(self.dq.ptr), Arg::Ptr(self.dk.ptr), Arg::Ptr(dqg.ptr), Arg::Ptr(dk_in.ptr), Arg::I32(t as i32), Arg::I32(d.hq as i32), Arg::I32(d.hk as i32), Arg::F32(d.eps)],
        )
    }
}
