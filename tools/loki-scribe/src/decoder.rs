//! The text decoder selected by GGUF architecture. The engine sees one interface.
use crate::cuda::Device;
use crate::gguf::Gguf;
use crate::{gemma4, model, qwen4};
use anyhow::{bail, Result};
use std::sync::Arc;

pub enum Decoder {
    Gemma4(gemma4::Model),
    Qwen35(model::TextModel),
    Qwen4(qwen4::Qwen4Model),
}

pub enum State {
    Gemma4(gemma4::SeqState),
    Qwen35(model::SeqState),
    Qwen4(qwen4::SeqState),
}

impl State {
    pub fn len(&self) -> usize {
        match self {
            State::Gemma4(s) => s.len,
            State::Qwen35(s) => s.len,
            State::Qwen4(s) => s.len,
        }
    }
    pub fn cap(&self) -> usize {
        match self {
            State::Gemma4(s) => s.cap,
            State::Qwen35(s) => s.cap,
            State::Qwen4(s) => s.cap,
        }
    }
}

/// The architectures this engine runs, as named in GGUF metadata.
pub const ARCHS: &str = "qwen35 (Qwen3.5 / Qwen3.8 dense), qwen4exp (Qwen4 MoE), gemma4 (dense 31B)";

impl Decoder {
    pub fn load(dev: Arc<Device>, g: Arc<Gguf>, max_ctx: usize, progress: &dyn Fn(usize, usize)) -> Result<Decoder> {
        Ok(match g.s("general.architecture").unwrap_or("") {
            "gemma4" => Decoder::Gemma4(gemma4::Model::load(dev, &g, max_ctx, progress)?),
            "qwen35" => Decoder::Qwen35(model::TextModel::load(dev, g, max_ctx, progress)?),
            "qwen4exp" => Decoder::Qwen4(qwen4::Qwen4Model::load(dev, g, max_ctx, progress)?),
            a => bail!("{}: architecture {a:?} is not supported (loki-scribe runs {ARCHS})", g.path.display()),
        })
    }
    pub fn style(&self) -> crate::chat::Style {
        match self {
            Self::Gemma4(_) => crate::chat::Style::Gemma4,
            Self::Qwen35(_) => crate::chat::Style::Qwen35,
            Self::Qwen4(_) => crate::chat::Style::Qwen4,
        }
    }
    pub fn is_qwen4(&self) -> bool {
        matches!(self, Decoder::Qwen4(_))
    }
    pub fn dev(&self) -> &Arc<Device> {
        match self {
            Decoder::Qwen35(m) => &m.dev,
            Decoder::Gemma4(m) => &m.dev,
            Decoder::Qwen4(m) => &m.dev,
        }
    }
    pub fn n_embd(&self) -> usize {
        match self {
            Decoder::Qwen35(m) => m.cfg.n_embd,
            Decoder::Gemma4(m) => m.cfg.n_embd,
            Decoder::Qwen4(m) => m.cfg.n_embd,
        }
    }
    pub fn n_layer(&self) -> usize {
        match self {
            Decoder::Qwen35(m) => m.cfg.n_layer,
            Decoder::Gemma4(m) => m.cfg.n_layer,
            Decoder::Qwen4(m) => m.cfg.n_layer,
        }
    }
    pub fn vram_bytes(&self) -> usize {
        match self {
            Decoder::Qwen35(m) => m.vram_bytes,
            Decoder::Gemma4(m) => m.vram_bytes,
            Decoder::Qwen4(m) => m.vram_bytes,
        }
    }
    pub fn max_ctx(&self) -> usize {
        match self {
            Decoder::Qwen35(m) => m.max_ctx,
            Decoder::Gemma4(m) => m.max_ctx,
            Decoder::Qwen4(m) => m.max_ctx,
        }
    }
    pub fn output_n(&self) -> usize {
        match self {
            Decoder::Qwen35(m) => m.output_n(),
            Decoder::Gemma4(m) => m.cfg.vocab,
            Decoder::Qwen4(m) => m.cfg.vocab,
        }
    }
    pub fn prefill_chunk(&self) -> usize {
        match self {
            Decoder::Qwen35(_) => model::PREFILL_CHUNK,
            Decoder::Gemma4(_) => gemma4::PREFILL_CHUNK,
            Decoder::Qwen4(_) => qwen4::PREFILL_CHUNK,
        }
    }
    pub fn drop_scratch(&self) {
        match self {
            Decoder::Qwen35(m) => m.drop_scratch(),
            Decoder::Gemma4(m) => m.drop_scratch(),
            Decoder::Qwen4(m) => m.drop_scratch(),
        }
    }
    pub fn scratch_bytes(&self) -> usize {
        match self {
            Decoder::Qwen35(m) => m.scratch_bytes(),
            Decoder::Gemma4(m) => m.scratch_bytes(),
            Decoder::Qwen4(m) => m.scratch_bytes(),
        }
    }
    pub fn new_state(&self, cap: usize) -> Result<State> {
        Ok(match self {
            Decoder::Gemma4(m) => State::Gemma4(gemma4::SeqState::new(&m.dev, &m.cfg, cap)?),
            Decoder::Qwen35(m) => State::Qwen35(model::SeqState::new(&m.dev, &m.cfg, cap)?),
            Decoder::Qwen4(m) => State::Qwen4(qwen4::SeqState::new(&m.dev, &m.cfg, cap, m.has_mtp())?),
        })
    }
    pub fn embed(&self, tok: u32, out: &mut [f32]) -> Result<()> {
        match self {
            Decoder::Gemma4(m) => m.embed(tok, out),
            Decoder::Qwen35(m) => m.embed(tok, out),
            Decoder::Qwen4(m) => m.embed(tok, out),
        }
    }
    /// Run rows through the decoder: `toks` is each row's token (None for image rows), the rest as model.rs. Qwen4
    /// also decodes several rows per sequence (a speculative verify, `snap` keeping the states to roll back to).
    #[allow(clippy::too_many_arguments)]
    pub fn forward(&self, x: &[f32], toks: &[Option<u32>], pos: &[[i64; 3]], states: &mut [&mut State], prefill: bool, want_logits: bool, snap: bool) -> Result<Option<Vec<f32>>> {
        match self {
            Decoder::Gemma4(m) => {
                let mut ss: Vec<_> = states.iter_mut().map(|s| match &mut **s {
                    State::Gemma4(s) => s, _ => unreachable!("state of another decoder"),
                }).collect();
                m.forward(x, toks, &mut ss, prefill, want_logits)
            }
            Decoder::Qwen35(m) => {
                anyhow::ensure!(!snap && (prefill || x.len() == states.len() * m.cfg.n_embd), "Qwen3.5 decodes one row per sequence");
                let mut ss: Vec<&mut model::SeqState> = states.iter_mut().map(|s| match &mut **s { State::Qwen35(s) => s, _ => unreachable!("state of another decoder") }).collect();
                m.forward(x, pos, &mut ss, prefill, want_logits)
            }
            Decoder::Qwen4(m) => m.forward(x, toks, pos, &mut q4_states(states), prefill, want_logits, snap),
        }
    }

    /// Apply LoRAs (stacked) from the next forward on, replacing the previous set; none = the base model. Qwen4 only.
    pub fn set_loras(&self, specs: &[crate::lora::LoraSpec]) -> Result<()> {
        match self {
            Decoder::Qwen4(m) => m.set_loras(specs),
            Decoder::Gemma4(_) if specs.is_empty() => Ok(()),
            Decoder::Gemma4(_) => bail!("--lora needs a Qwen4 (qwen4exp) model"),
            Decoder::Qwen35(_) if specs.is_empty() => Ok(()),
            Decoder::Qwen35(_) => bail!("--lora needs a Qwen4 (qwen4exp) model; this one is qwen35"),
        }
    }

    /// The MTP draft head, when one is loaded (Qwen4).
    pub fn mtp_model(&self) -> Option<&qwen4::Qwen4Model> {
        match self {
            Decoder::Qwen4(m) if m.has_mtp() => Some(m),
            _ => None,
        }
    }
}

/// The Qwen4 states of `states`.
pub fn q4_states<'a>(states: &'a mut [&mut State]) -> Vec<&'a mut qwen4::SeqState> {
    states.iter_mut().map(|s| match &mut **s { State::Qwen4(s) => s, _ => unreachable!("state of another decoder") }).collect()
}

impl State {
    pub fn q4(&mut self) -> &mut qwen4::SeqState {
        match self {
            State::Qwen4(s) => s,
            _ => unreachable!("not a Qwen4 state"),
        }
    }
}
