//! loki-scribe-tune: LoRA training for Qwen4 (GGUF "qwen4exp", e.g. Qwen4-35B-A3B) directly on the quantized GGUF,
//! on loki-scribe's engine. Phase P2: the stateless full-sequence training forward and the fused masked
//! cross-entropy (`fwd`), checked against the PyTorch reference (voice-lora/ref) by `scribe_tune_check`; P3/P4: the
//! backward and the training step (`bwd_*`, `step`); P5: the training loop and the `loki-scribe-tune` CLI (`cli`,
//! `data`, `plan`, `gguf_out`).
pub mod bwd_attn;
pub mod bwd_gdn;
pub mod bwd_hc;
pub mod bwd_head;
pub mod bwd_linear;
pub mod bwd_lora;
pub mod bwd_moe;
pub mod bwd_ple;
pub mod cli;
pub mod data;
pub mod fwd;
pub mod gguf_out;
pub mod gpu;
pub mod optim;
pub mod plan;
pub mod st;
pub mod step;
