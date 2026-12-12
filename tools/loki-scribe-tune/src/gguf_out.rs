//! A LoRA of the plan's format (safetensors, GGUF tensor layout) as a llama.cpp GGUF LoRA adapter:
//! `general.type = adapter`, `adapter.type = lora`, `adapter.lora.alpha`, tensors `blk.N.X.weight.lora_a` (ggml ne
//! [K, r], i.e. the safetensors [r, K] row-major bytes) and `blk.N.X.weight.lora_b` (ne [r, N]), F32. The names are the
//! base GGUF's (merged / V-reordered tensors), which is what llama-adapter.cpp matches against.
use anyhow::{ensure, Context, Result};
use std::io::Write;
use std::path::Path;

const ALIGN: usize = 32;

fn s(out: &mut Vec<u8>, v: &str) {
    out.extend((v.len() as u64).to_le_bytes());
    out.extend(v.as_bytes());
}

fn kv_str(out: &mut Vec<u8>, k: &str, v: &str) {
    s(out, k);
    out.extend(8u32.to_le_bytes());
    s(out, v);
}

fn kv_f32(out: &mut Vec<u8>, k: &str, v: f32) {
    s(out, k);
    out.extend(6u32.to_le_bytes());
    out.extend(v.to_le_bytes());
}

fn kv_u32(out: &mut Vec<u8>, k: &str, v: u32) {
    s(out, k);
    out.extend(4u32.to_le_bytes());
    out.extend(v.to_le_bytes());
}

/// Convert `src` (read with loki-scribe's LoRA loader) to `dst`. `arch` is the base model's `general.architecture`.
pub fn export(src: &Path, dst: &Path, arch: &str, name: &str) -> Result<usize> {
    let f = loki_scribe::lora::read(src)?;
    ensure!(!f.pairs.is_empty(), "{}: no LoRA tensors", src.display());
    let rank = f.pairs[0].r;
    let alpha = f.alpha.unwrap_or(rank as f32);
    ensure!(f.pairs.iter().all(|p| p.r == rank), "{}: mixed ranks (llama.cpp takes one alpha per adapter)", src.display());
    // tensors: (name, ne, f32 data)
    let mut tensors: Vec<(String, [u64; 2], &[f32])> = Vec::new();
    for p in &f.pairs {
        let base = format!("blk.{}.{}.weight", p.layer, p.name);
        tensors.push((format!("{base}.lora_a"), [p.k as u64, p.r as u64], &p.a));
        tensors.push((format!("{base}.lora_b"), [p.r as u64, p.n as u64], &p.b));
    }
    let mut h = Vec::new();
    h.extend(b"GGUF");
    h.extend(3u32.to_le_bytes());
    h.extend((tensors.len() as u64).to_le_bytes());
    h.extend(5u64.to_le_bytes());
    kv_str(&mut h, "general.architecture", arch);
    kv_str(&mut h, "general.type", "adapter");
    kv_str(&mut h, "general.name", name);
    kv_str(&mut h, "adapter.type", "lora");
    kv_f32(&mut h, "adapter.lora.alpha", alpha);
    let _ = kv_u32;
    let mut off = 0usize;
    for (n, ne, d) in &tensors {
        s(&mut h, n);
        h.extend(2u32.to_le_bytes());
        h.extend(ne[0].to_le_bytes());
        h.extend(ne[1].to_le_bytes());
        h.extend(0u32.to_le_bytes()); // GGML_TYPE_F32
        h.extend((off as u64).to_le_bytes());
        off += (d.len() * 4).div_ceil(ALIGN) * ALIGN;
    }
    while h.len() % ALIGN != 0 {
        h.push(0);
    }
    let part = dst.with_extension("gguf.part");
    {
        let file = std::fs::File::create(&part).with_context(|| format!("creating {}", part.display()))?;
        let mut w = std::io::BufWriter::with_capacity(8 << 20, file);
        w.write_all(&h)?;
        for (_, _, d) in &tensors {
            let bytes: Vec<u8> = d.iter().flat_map(|x| x.to_le_bytes()).collect();
            w.write_all(&bytes)?;
            let pad = bytes.len().div_ceil(ALIGN) * ALIGN - bytes.len();
            w.write_all(&vec![0u8; pad])?;
        }
        w.flush()?;
    }
    std::fs::rename(&part, dst).with_context(|| format!("writing {}", dst.display()))?;
    Ok(f.pairs.len())
}
