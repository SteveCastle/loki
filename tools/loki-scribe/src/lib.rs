//! loki-scribe: Qwen3.5 / Qwen3.8, Qwen4 and dense Gemma 4 multimodal text generation on a
//! standalone CUDA engine.
pub mod chat;
pub mod cuda;
pub mod decoder;
pub mod engine;
pub mod gemma4;
mod gemma4_vision;
pub mod gguf;
pub mod iq_tables;
pub mod lora;
pub mod model;
pub mod models;
pub mod ops;
pub mod quant;
pub mod qwen4;
pub mod tensor;
pub mod tokenizer;
pub mod vision;
pub mod worker;

/// Progress/diagnostic output (stderr), silenced by `--quiet`. Results go to stdout, never through this.
pub mod log {
    use std::sync::atomic::{AtomicBool, Ordering};
    static QUIET: AtomicBool = AtomicBool::new(false);
    pub fn set_quiet(q: bool) {
        QUIET.store(q, Ordering::Relaxed);
    }
    pub fn quiet() -> bool {
        QUIET.load(Ordering::Relaxed)
    }
}

#[macro_export]
macro_rules! info {
    ($($t:tt)*) => {
        if !$crate::log::quiet() {
            eprintln!($($t)*);
        }
    };
}
