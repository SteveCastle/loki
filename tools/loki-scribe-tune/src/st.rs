//! Minimal safetensors I/O: reading the fixed batch (`batch{N}.safetensors`) and writing dumps in the reference's
//! format (voice-lora/ref/README.md).
use anyhow::{bail, ensure, Context, Result};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

pub struct StTensor {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

impl StTensor {
    pub fn i32s(&self) -> Result<Vec<i32>> {
        ensure!(self.dtype == "I32", "dtype {} (want I32)", self.dtype);
        Ok(self.data.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect())
    }
    pub fn u8s(&self) -> Result<Vec<u8>> {
        ensure!(self.dtype == "U8" || self.dtype == "BOOL", "dtype {} (want U8)", self.dtype);
        Ok(self.data.clone())
    }
    pub fn f32s(&self) -> Result<Vec<f32>> {
        Ok(match self.dtype.as_str() {
            "F32" => self.data.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            "F64" => self.data.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32).collect(),
            "BF16" => self.data.chunks_exact(2).map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).collect(),
            o => bail!("dtype {o} (want F32/F64/BF16)"),
        })
    }
}

/// Every tensor of a safetensors file and its string metadata.
pub fn read(path: &Path) -> Result<(BTreeMap<String, StTensor>, BTreeMap<String, String>)> {
    let p = path.display();
    let bytes = std::fs::read(path).with_context(|| format!("reading {p}"))?;
    ensure!(bytes.len() >= 8, "{p}: not a safetensors file");
    let hl = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    ensure!(8 + hl <= bytes.len(), "{p}: not a safetensors file");
    let head: serde_json::Value = serde_json::from_slice(&bytes[8..8 + hl]).with_context(|| format!("{p}: bad header"))?;
    let data = &bytes[8 + hl..];
    let mut out = BTreeMap::new();
    let mut meta = BTreeMap::new();
    for (k, v) in head.as_object().context("header")? {
        if k == "__metadata__" {
            for (mk, mv) in v.as_object().into_iter().flatten() {
                meta.insert(mk.clone(), mv.as_str().map(str::to_string).unwrap_or_else(|| mv.to_string()));
            }
            continue;
        }
        let dtype = v["dtype"].as_str().context("dtype")?.to_string();
        let shape = v["shape"].as_array().context("shape")?.iter().map(|d| d.as_u64().unwrap_or(0) as usize).collect();
        let o = v["data_offsets"].as_array().context("data_offsets")?;
        let (a, b) = (o[0].as_u64().unwrap_or(0) as usize, o[1].as_u64().unwrap_or(0) as usize);
        ensure!(a <= b && b <= data.len(), "{p}: {k}: data out of range");
        out.insert(k.clone(), StTensor { dtype, shape, data: data[a..b].to_vec() });
    }
    Ok((out, meta))
}

#[derive(Default)]
pub struct Out {
    entries: Vec<(String, String, Vec<usize>, Vec<u8>)>,
}

impl Out {
    pub fn add(&mut self, name: &str, dtype: &str, shape: &[usize], bytes: Vec<u8>) {
        self.entries.push((name.to_string(), dtype.to_string(), shape.to_vec(), bytes));
    }
    pub fn f32(&mut self, name: &str, shape: &[usize], v: &[f32]) {
        assert_eq!(v.len(), shape.iter().product::<usize>(), "{name}");
        self.add(name, "F32", shape, v.iter().flat_map(|x| x.to_le_bytes()).collect());
    }
    pub fn f64(&mut self, name: &str, shape: &[usize], v: &[f64]) {
        self.add(name, "F64", shape, v.iter().flat_map(|x| x.to_le_bytes()).collect());
    }
    pub fn i32(&mut self, name: &str, shape: &[usize], v: &[i32]) {
        self.add(name, "I32", shape, v.iter().flat_map(|x| x.to_le_bytes()).collect());
    }
}

/// Write `out` to `path` atomically (a `.part` file renamed into place), tensors sorted by name.
pub fn write(path: &Path, out: &Out, meta: &BTreeMap<String, String>) -> Result<()> {
    let mut idx: Vec<usize> = (0..out.entries.len()).collect();
    idx.sort_by(|&a, &b| out.entries[a].0.cmp(&out.entries[b].0));
    let mut header = serde_json::Map::new();
    if !meta.is_empty() {
        header.insert("__metadata__".into(), serde_json::to_value(meta)?);
    }
    let mut off = 0usize;
    for &i in &idx {
        let (name, dtype, shape, bytes) = &out.entries[i];
        header.insert(name.clone(), serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [off, off + bytes.len()]}));
        off += bytes.len();
    }
    let mut h = serde_json::to_vec(&serde_json::Value::Object(header))?;
    while h.len() % 8 != 0 {
        h.push(b' ');
    }
    let part = path.with_extension("safetensors.part");
    {
        let f = std::fs::File::create(&part).with_context(|| format!("creating {}", part.display()))?;
        let mut w = std::io::BufWriter::with_capacity(8 << 20, f);
        w.write_all(&(h.len() as u64).to_le_bytes())?;
        w.write_all(&h)?;
        for &i in &idx {
            w.write_all(&out.entries[i].3)?;
        }
        w.flush()?;
    }
    std::fs::rename(&part, path).with_context(|| format!("writing {}", path.display()))?;
    Ok(())
}

/// One training example: token ids and the reply mask (1 = this token is a loss target).
#[derive(Clone)]
pub struct Example {
    pub ids: Vec<u32>,
    pub mask: Vec<u8>,
}

/// The examples of a `batch{N}.safetensors` (input_ids / mask [N, Tmax], lengths [N]).
pub fn read_batch(path: &Path) -> Result<Vec<Example>> {
    let (t, _) = read(path)?;
    let ids = t.get("input_ids").context("batch: no input_ids")?;
    let mask = t.get("mask").context("batch: no mask")?;
    let lens = t.get("lengths").context("batch: no lengths")?.i32s()?;
    ensure!(ids.shape.len() == 2 && mask.shape == ids.shape && lens.len() == ids.shape[0], "batch: shapes");
    let tmax = ids.shape[1];
    let (iv, mv) = (ids.i32s()?, mask.u8s()?);
    Ok((0..lens.len())
        .map(|i| {
            let n = lens[i] as usize;
            Example { ids: iv[i * tmax..i * tmax + n].iter().map(|&x| x as u32).collect(), mask: mv[i * tmax..i * tmax + n].to_vec() }
        })
        .collect())
}
