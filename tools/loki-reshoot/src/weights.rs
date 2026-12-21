//! Loading safetensors weights onto the GPU, including ComfyUI int8 ConvRot linears.
use crate::cuda::Device;
use crate::safetensors::SafeTensors;
use crate::tensor::{DType, Tensor};
use anyhow::{bail, ensure, Context, Result};
use std::sync::Arc;

/// An int8 ConvRot linear: weight [N, K] int8, per-row scale [N] f32.
pub struct QLinear {
    pub w: Tensor,
    pub scale: Tensor,
    pub n: usize,
    pub k: usize,
}

pub struct Loader<'a> {
    pub st: &'a SafeTensors,
    pub dev: Arc<Device>,
    pub uploaded: usize,
}

impl<'a> Loader<'a> {
    pub fn new(st: &'a SafeTensors, dev: Arc<Device>) -> Loader<'a> {
        Loader { st, dev, uploaded: 0 }
    }

    fn upload_raw(&mut self, name: &str, dtype: DType, shape: Vec<usize>) -> Result<Tensor> {
        let bytes = self.st.bytes(name)?;
        let t = Tensor::new(&self.dev, dtype, &shape)?;
        ensure!(t.bytes() == bytes.len(), "tensor {name}: byte size mismatch {} vs {}", t.bytes(), bytes.len());
        self.dev.htod_at(t.ptr, bytes)?;
        self.uploaded += bytes.len();
        Ok(t)
    }

    /// bf16 tensor as stored.
    pub fn bf16(&mut self, name: &str) -> Result<Tensor> {
        let info = self.st.info(name)?.clone();
        ensure!(info.dtype == "BF16", "tensor {name}: expected BF16, got {}", info.dtype);
        self.upload_raw(name, DType::BF16, info.shape)
    }
    /// Any float tensor converted to f32 on the host (used for biases and small vectors).
    pub fn f32(&mut self, name: &str) -> Result<Tensor> {
        let v = self.st.f32s(name)?;
        let shape = self.st.info(name)?.shape.clone();
        self.uploaded += v.len() * 4;
        Tensor::from_f32(&self.dev, &v, &shape)
    }
    pub fn f32_opt(&mut self, name: &str) -> Result<Option<Tensor>> {
        if self.st.has(name) {
            Ok(Some(self.f32(name)?))
        } else {
            Ok(None)
        }
    }

    /// ComfyUI int8 ConvRot linear (`<prefix>.weight`, `.weight_scale`, `.comfy_quant`).
    pub fn qlinear(&mut self, prefix: &str) -> Result<QLinear> {
        let meta = self.st.bytes(&format!("{prefix}.comfy_quant")).with_context(|| format!("{prefix} quant metadata"))?;
        let meta: serde_json::Value = serde_json::from_slice(meta)?;
        ensure!(meta["format"] == "int8_tensorwise", "{prefix}: unsupported quant format {}", meta["format"]);
        ensure!(meta["convrot"] == true && meta["convrot_groupsize"] == 256, "{prefix}: expected convrot groupsize 256");
        let winfo = self.st.info(&format!("{prefix}.weight"))?.clone();
        ensure!(winfo.dtype == "I8" && winfo.shape.len() == 2, "{prefix}: expected 2D I8 weight");
        let (n, k) = (winfo.shape[0], winfo.shape[1]);
        let w = self.upload_raw(&format!("{prefix}.weight"), DType::I8, vec![n, k])?;
        let sinfo = self.st.info(&format!("{prefix}.weight_scale"))?.clone();
        ensure!(sinfo.dtype == "F32" && sinfo.shape.iter().product::<usize>() == n, "{prefix}: bad weight_scale");
        let scale = self.upload_raw(&format!("{prefix}.weight_scale"), DType::F32, vec![n])?;
        Ok(QLinear { w, scale, n, k })
    }

    /// A linear's weight as dense bf16 [N, K]: stored bf16, or an int8 ConvRot linear dequantized (and un-rotated) on the GPU.
    pub fn dense_bf16(&mut self, prefix: &str) -> Result<Tensor> {
        let name = format!("{prefix}.weight");
        if self.st.info(&name)?.dtype == "BF16" {
            return self.bf16(&name);
        }
        let q = self.qlinear(prefix)?;
        let out = dequantize(&self.dev, &q)?;
        self.dev.sync()?;
        Ok(out)
    }

    /// Several int8 linears with identical K concatenated along N (e.g. q|k|v or gate|up).
    pub fn qlinear_cat(&mut self, prefixes: &[&str]) -> Result<QLinear> {
        let mut n_total = 0;
        let mut k = 0;
        for p in prefixes {
            let meta: serde_json::Value = serde_json::from_slice(self.st.bytes(&format!("{p}.comfy_quant"))?)?;
            ensure!(meta["format"] == "int8_tensorwise" && meta["convrot"] == true, "{p}: unsupported quant format");
            let info = self.st.info(&format!("{p}.weight"))?;
            ensure!(info.dtype == "I8");
            if k == 0 {
                k = info.shape[1];
            }
            ensure!(info.shape[1] == k, "qlinear_cat: K mismatch");
            n_total += info.shape[0];
        }
        let w = Tensor::new(&self.dev, DType::I8, &[n_total, k])?;
        let scale = Tensor::new(&self.dev, DType::F32, &[n_total])?;
        let mut off = 0;
        for p in prefixes {
            let wb = self.st.bytes(&format!("{p}.weight"))?;
            self.dev.htod_at(w.ptr + (off * k) as u64, wb)?;
            let sb = self.st.bytes(&format!("{p}.weight_scale"))?;
            self.dev.htod_at(scale.ptr + (off * 4) as u64, sb)?;
            off += wb.len() / k;
            self.uploaded += wb.len() + sb.len();
        }
        Ok(QLinear { w, scale, n: n_total, k })
    }

    /// bf16 linears concatenated along N.
    pub fn bf16_cat(&mut self, names: &[&str]) -> Result<Tensor> {
        let mut n_total = 0;
        let mut k = 0;
        for name in names {
            let info = self.st.info(name)?;
            ensure!(info.dtype == "BF16");
            let kk: usize = info.shape[1..].iter().product();
            if k == 0 {
                k = kk;
            }
            ensure!(kk == k);
            n_total += info.shape[0];
        }
        let t = Tensor::new(&self.dev, DType::BF16, &[n_total, k])?;
        let mut off = 0;
        for name in names {
            let b = self.st.bytes(name)?;
            self.dev.htod_at(t.ptr + (off * k * 2) as u64, b)?;
            off += b.len() / (k * 2);
            self.uploaded += b.len();
        }
        Ok(t)
    }
    /// f32 vectors concatenated.
    pub fn f32_cat(&mut self, names: &[&str]) -> Result<Tensor> {
        let mut v = Vec::new();
        for n in names {
            v.extend(self.st.f32s(n)?);
        }
        let len = v.len();
        self.uploaded += len * 4;
        Tensor::from_f32(&self.dev, &v, &[len])
    }
}

/// An int8 ConvRot linear back to dense bf16 [N, K] (dequantized and un-rotated on the GPU, in chunks of rows).
pub fn dequantize(dev: &Device, q: &QLinear) -> Result<Tensor> {
    let out = Tensor::new(dev, DType::BF16, &[q.n, q.k])?;
    let chunk = ((64usize << 20) / (q.k * 4)).clamp(1, q.n);
    let tmp = Tensor::new(dev, DType::F32, &[chunk, q.k])?;
    let idx: Vec<i32> = (0..chunk as i32).collect();
    let tokens = Tensor::from_buf(dev.upload(&idx)?, DType::F32, &[chunk]); // i32 row indices
    let mut r = 0;
    while r < q.n {
        let c = chunk.min(q.n - r);
        let (t, s) = (q.w.rows(r, c), q.scale.reshape(&[q.n, 1]).rows(r, c));
        crate::ops::embed_int8(dev, &t, &s, &tokens.rows(0, c), &tmp.rows(0, c))?;
        crate::ops::to_bf16(dev, &tmp.rows(0, c), &out.rows(r, c))?;
        r += c;
    }
    Ok(out)
}

/// Add the LoRA parts of `weight` (a full tensor name) to its bf16 values `w` [n, k] on the GPU: the large low-rank
/// ones as one GEMM (up . down accumulated in f32 onto the weight), the rest as a host-computed delta.
pub fn merge_bf16(dev: &Device, m: &crate::lora_merge::Merges, weight: &str, w: &Tensor) -> Result<()> {
    use crate::lora_merge::Patch;
    use crate::ops::{Act, Epi};
    use crate::tensor::bf16_bits;
    if !m.targets(weight) {
        return Ok(());
    }
    let n = w.shape[0];
    let k = w.numel() / n;
    for p in m.take(weight, n, k)? {
        let dst = w.rows(p.row0, p.n).reshape(&[p.n, k]);
        match &p.patch {
            Patch::LowRank { down, up, r } if k % 8 == 0 && p.work() > (1 << 22) => {
                let r8 = r.div_ceil(8) * 8;
                let mut a = vec![0u16; p.n * r8];
                for i in 0..p.n {
                    for j in 0..*r {
                        a[i * r8 + j] = bf16_bits(up[i * r + j]);
                    }
                }
                let mut b = vec![0u16; k * r8];
                for j in 0..*r {
                    for c in 0..k {
                        b[c * r8 + j] = bf16_bits(down[j * k + c]);
                    }
                }
                let at = Tensor::from_bf16(dev, &a, &[p.n, r8])?;
                let bt = Tensor::from_bf16(dev, &b, &[k, r8])?;
                crate::ops::gemm_bf16(dev, &at, &bt, None, Act::None, Epi::AddRes(&dst), &dst)?;
            }
            _ => {
                let d: Vec<u16> = p.delta().iter().map(|&x| bf16_bits(x)).collect();
                let dt = Tensor::from_bf16(dev, &d, &[p.n, k])?;
                crate::ops::add_inplace(dev, &dst, &dt)?;
            }
        }
    }
    Ok(())
}

impl QLinear {
    /// Reorder rows [gate(0..H) | up(H..2H)] into interleaved pairs (gate_j, up_j) for the fused SwiGLU epilogue.
    pub fn interleave_gate_up(&self, dev: &Device) -> Result<QLinear> {
        let h = self.n / 2;
        let idx: Vec<i32> = (0..self.n).map(|r| if r % 2 == 0 { (r / 2) as i32 } else { (h + r / 2) as i32 }).collect();
        let idx_t = Tensor::from_buf(dev.upload(&idx)?, DType::F32, &[self.n]);
        let w = Tensor::new(dev, DType::I8, &[self.n, self.k])?;
        crate::ops::gather_rows_i8(dev, &self.w, &idx_t, &w)?;
        let scale = Tensor::new(dev, DType::F32, &[self.n])?;
        crate::ops::gather_rows_f32(dev, &self.scale.reshape(&[self.n, 1]), &idx_t, &scale.reshape(&[self.n, 1]))?;
        Ok(QLinear { w, scale, n: self.n, k: self.k })
    }
}

pub fn expect_shape(t: &Tensor, shape: &[usize], what: &str) -> Result<()> {
    if t.shape != shape {
        bail!("{what}: expected shape {:?}, got {:?}", shape, t.shape);
    }
    Ok(())
}
