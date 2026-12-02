use crate::gemv::{quantize_row_iq4xs, quantize_row_q4_0, quantize_row_q8_0};
use crate::gguf::GgufFile;
use anyhow::{Context, Result, bail};
use half::bf16;
use memmap2::Mmap;
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Seek, Write};
use std::path::Path;

#[derive(Debug, Clone)]
pub struct Eagle3Config {
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub draft_vocab: usize,
    pub rms_eps: f32,
    pub rope_base: f32,
    pub aux_layers: [usize; 3],
}

impl Eagle3Config {
    pub fn from_gguf(file: &GgufFile) -> Result<Self> {
        let arch = file.get_str("general.architecture").unwrap_or("");
        if arch != "eagle3" {
            bail!("expected general.architecture='eagle3', got '{arch}'");
        }
        let get_u = |k: &str| -> Result<usize> {
            file.get_u64(&format!("eagle3.{k}"))
                .map(|v| v as usize)
                .ok_or_else(|| anyhow::anyhow!("missing eagle3.{k}"))
        };
        let n_embd = get_u("embedding_length")?;
        let n_ff = get_u("feed_forward_length")?;
        let n_head = get_u("attention.head_count")?;
        let n_head_kv = get_u("attention.head_count_kv")?;
        let head_dim = get_u("attention.key_length")?;
        let draft_vocab = get_u("draft_vocab_size")?;
        let rms_eps = file
            .get("eagle3.attention.layer_norm_rms_epsilon")
            .and_then(|v| v.as_f64())
            .unwrap_or(1e-6) as f32;
        let rope_base = file
            .get("eagle3.rope.freq_base")
            .and_then(|v| v.as_f64())
            .unwrap_or(10_000_000.0) as f32;
        let aux_layers = match file.get("eagle3.aux_layers") {
            Some(crate::gguf::Value::Array(arr)) if arr.len() == 3 => [
                arr[0].as_u64().unwrap_or(2) as usize,
                arr[1].as_u64().unwrap_or(20) as usize,
                arr[2].as_u64().unwrap_or(37) as usize,
            ],
            _ => [2, 20, 37],
        };
        Ok(Self {
            n_embd,
            n_ff,
            n_head,
            n_head_kv,
            head_dim,
            draft_vocab,
            rms_eps,
            rope_base,
            aux_layers,
        })
    }
}

struct StTensorMeta {
    dtype: String,
    shape: Vec<u64>,
    start: usize,
    end: usize,
}

fn write_gguf_str<W: Write>(w: &mut W, s: &str) -> Result<()> {
    w.write_all(&(s.len() as u64).to_le_bytes())?;
    w.write_all(s.as_bytes())?;
    Ok(())
}

fn write_kv_str<W: Write>(w: &mut W, k: &str, v: &str) -> Result<()> {
    write_gguf_str(w, k)?;
    w.write_all(&8u32.to_le_bytes())?;
    write_gguf_str(w, v)?;
    Ok(())
}

fn write_kv_u32<W: Write>(w: &mut W, k: &str, v: u32) -> Result<()> {
    write_gguf_str(w, k)?;
    w.write_all(&4u32.to_le_bytes())?;
    w.write_all(&v.to_le_bytes())?;
    Ok(())
}

fn write_kv_f32<W: Write>(w: &mut W, k: &str, v: f32) -> Result<()> {
    write_gguf_str(w, k)?;
    w.write_all(&6u32.to_le_bytes())?;
    w.write_all(&v.to_le_bytes())?;
    Ok(())
}

fn write_kv_u32_array<W: Write>(w: &mut W, k: &str, vals: &[u32]) -> Result<()> {
    write_gguf_str(w, k)?;
    w.write_all(&9u32.to_le_bytes())?; // array
    w.write_all(&4u32.to_le_bytes())?; // uint32
    w.write_all(&(vals.len() as u64).to_le_bytes())?;
    for &v in vals {
        w.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

fn decode_row_to_f32(raw: &[u8], dtype: &str, out: &mut [f32]) -> Result<()> {
    match dtype {
        "BF16" => {
            for (i, dst) in out.iter_mut().enumerate() {
                let bits = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
                *dst = bf16::from_bits(bits).to_f32();
            }
        }
        "F16" => {
            for (i, dst) in out.iter_mut().enumerate() {
                let bits = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
                *dst = half::f16::from_bits(bits).to_f32();
            }
        }
        "F32" => {
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = f32::from_le_bytes([raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]]);
            }
        }
        other => bail!("unsupported safetensors float dtype '{other}'"),
    }
    Ok(())
}

/// Convert a HuggingFace `LlamaForCausalLMEagle3` directory (`config.json` + `model.safetensors`) into a GGUF file.
/// `quant` may be `"mixed"` (Q8_0 for `fc`/attn, IQ4_XS for MLP/`lm_head`), `"q8_0"`, `"iq4_xs"`, or `"q4_0"`.
pub fn convert_eagle3_safetensors_to_gguf(
    src_dir: &Path,
    dst_gguf: &Path,
    quant: &str,
) -> Result<()> {
    let cfg_text = fs::read_to_string(src_dir.join("config.json"))
        .with_context(|| format!("read {}/config.json", src_dir.display()))?;
    let cfg: serde_json::Value = serde_json::from_str(&cfg_text)?;
    let n_embd = cfg["hidden_size"].as_u64().context("hidden_size")? as u32;
    let n_ff = cfg["intermediate_size"].as_u64().context("intermediate_size")? as u32;
    let n_head = cfg["num_attention_heads"].as_u64().context("num_attention_heads")? as u32;
    let n_head_kv = cfg["num_key_value_heads"].as_u64().context("num_key_value_heads")? as u32;
    let head_dim = cfg["head_dim"]
        .as_u64()
        .unwrap_or((n_embd / n_head) as u64) as u32;
    let draft_vocab = cfg["draft_vocab_size"]
        .as_u64()
        .or_else(|| cfg["vocab_size"].as_u64())
        .context("draft_vocab_size")? as u32;
    let rms_eps = cfg["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32;
    let rope_base = cfg["rope_theta"].as_f64().unwrap_or(10_000_000.0) as f32;

    let st_file = File::open(src_dir.join("model.safetensors"))
        .with_context(|| format!("open {}/model.safetensors", src_dir.display()))?;
    let mmap = unsafe { Mmap::map(&st_file)? };
    if mmap.len() < 8 {
        bail!("invalid safetensors file");
    }
    let hlen = u64::from_le_bytes(mmap[..8].try_into().unwrap()) as usize;
    let data_base = 8 + hlen;
    let hdr: serde_json::Value = serde_json::from_slice(&mmap[8..data_base])?;
    let obj = hdr.as_object().context("safetensors header must be object")?;

    let mut st_map: BTreeMap<String, StTensorMeta> = BTreeMap::new();
    for (name, val) in obj {
        if name == "__metadata__" {
            continue;
        }
        let dtype = val["dtype"].as_str().unwrap_or("").to_string();
        let shape = val["shape"]
            .as_array()
            .context("shape")?
            .iter()
            .filter_map(|v| v.as_u64())
            .collect::<Vec<_>>();
        let offs = val["data_offsets"].as_array().context("data_offsets")?;
        let start = data_base + offs[0].as_u64().context("start")? as usize;
        let end = data_base + offs[1].as_u64().context("end")? as usize;
        st_map.insert(name.clone(), StTensorMeta { dtype, shape, start, end });
    }

    struct OutTensor {
        name: String,
        dims: Vec<u64>, // gguf order: [cols, rows] (innermost first)
        ty: u32,
        bytes: Vec<u8>,
    }

    let mut out_tensors: Vec<OutTensor> = Vec::new();
    for (name, meta) in &st_map {
        if name == "t2d" {
            continue;
        }
        let raw = &mmap[meta.start..meta.end];
        if name == "d2t" {
            if meta.dtype != "I64" || meta.shape.len() != 1 {
                bail!("unexpected d2t dtype/shape: {} {:?}", meta.dtype, meta.shape);
            }
            let n = meta.shape[0] as usize;
            let mut bytes = Vec::with_capacity(n * 4);
            for i in 0..n {
                let delta = i64::from_le_bytes(raw[i * 8..(i + 1) * 8].try_into().unwrap());
                let tid = (i as i64 + delta) as i32;
                bytes.extend_from_slice(&tid.to_le_bytes());
            }
            out_tensors.push(OutTensor {
                name: "d2t".to_string(),
                dims: vec![n as u64],
                ty: 26, // I32
                bytes,
            });
            continue;
        }
        if meta.shape.len() == 1 {
            let n = meta.shape[0] as usize;
            let mut f32v = vec![0.0f32; n];
            decode_row_to_f32(raw, &meta.dtype, &mut f32v)?;
            let mut bytes = Vec::with_capacity(n * 4);
            for v in f32v {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            out_tensors.push(OutTensor {
                name: name.clone(),
                dims: vec![n as u64],
                ty: 0, // F32
                bytes,
            });
            continue;
        }
        if meta.shape.len() != 2 {
            bail!("unexpected tensor rank for '{name}': {:?}", meta.shape);
        }
        let rows = meta.shape[0] as usize;
        let cols = meta.shape[1] as usize;
        let elem_bytes = match meta.dtype.as_str() {
            "BF16" | "F16" => 2,
            "F32" => 4,
            o => bail!("unsupported dtype {o}"),
        };
        let src_row_bytes = cols * elem_bytes;
        let (ty, dst_row_bytes) = match quant {
            "iq4_xs" if cols % 256 == 0 => (23u32, (cols / 256) * 136),
            "iq4_xs" | "q8_0" => (8u32, (cols / 32) * 34),
            "q4_0" if cols % 32 == 0 => (2u32, (cols / 32) * 18),
            "q4_0" => (8u32, (cols / 32) * 34),
            "mixed" => {
                if (name.contains(".mlp.") || name == "lm_head.weight") && cols % 256 == 0 {
                    (23u32, (cols / 256) * 136)
                } else {
                    (8u32, (cols / 32) * 34)
                }
            }
            other => bail!("unknown quant '{other}' (expected mixed, q8_0, iq4_xs, or q4_0)"),
        };
        let mut qdata = vec![0u8; rows * dst_row_bytes];
        qdata
            .par_chunks_mut(dst_row_bytes)
            .enumerate()
            .try_for_each(|(r, dst)| -> Result<()> {
                let mut row = vec![0.0f32; cols];
                decode_row_to_f32(&raw[r * src_row_bytes..(r + 1) * src_row_bytes], &meta.dtype, &mut row)?;
                match ty {
                    23 => quantize_row_iq4xs(&row, dst),
                    2 => quantize_row_q4_0(&row, dst),
                    _ => quantize_row_q8_0(&row, dst),
                }
            })?;
        out_tensors.push(OutTensor {
            name: name.clone(),
            dims: vec![cols as u64, rows as u64],
            ty,
            bytes: qdata,
        });
    }

    let alignment = 32u64;
    let kv_count = 11u64;
    if let Some(parent) = dst_gguf.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut out = BufWriter::with_capacity(8 << 20, File::create(dst_gguf)?);
    out.write_all(b"GGUF")?;
    out.write_all(&3u32.to_le_bytes())?;
    out.write_all(&(out_tensors.len() as u64).to_le_bytes())?;
    out.write_all(&kv_count.to_le_bytes())?;

    write_kv_str(&mut out, "general.architecture", "eagle3")?;
    write_kv_str(&mut out, "general.name", "Qwen3.5-35B-A3B-Eagle3")?;
    write_kv_u32(&mut out, "eagle3.embedding_length", n_embd)?;
    write_kv_u32(&mut out, "eagle3.feed_forward_length", n_ff)?;
    write_kv_u32(&mut out, "eagle3.attention.head_count", n_head)?;
    write_kv_u32(&mut out, "eagle3.attention.head_count_kv", n_head_kv)?;
    write_kv_u32(&mut out, "eagle3.attention.key_length", head_dim)?;
    write_kv_u32(&mut out, "eagle3.draft_vocab_size", draft_vocab)?;
    write_kv_f32(&mut out, "eagle3.attention.layer_norm_rms_epsilon", rms_eps)?;
    write_kv_f32(&mut out, "eagle3.rope.freq_base", rope_base)?;
    write_kv_u32_array(&mut out, "eagle3.aux_layers", &[2, 20, 37])?;

    let mut cur_off = 0u64;
    let mut offsets = Vec::with_capacity(out_tensors.len());
    for t in &out_tensors {
        write_gguf_str(&mut out, &t.name)?;
        out.write_all(&(t.dims.len() as u32).to_le_bytes())?;
        for &d in &t.dims {
            out.write_all(&d.to_le_bytes())?;
        }
        out.write_all(&t.ty.to_le_bytes())?;
        out.write_all(&cur_off.to_le_bytes())?;
        offsets.push(cur_off);
        let n_bytes = t.bytes.len() as u64;
        cur_off = (cur_off + n_bytes).div_ceil(alignment) * alignment;
    }

    let pos = out.stream_position()?;
    let data_off = pos.div_ceil(alignment) * alignment;
    if data_off > pos {
        out.write_all(&vec![0u8; (data_off - pos) as usize])?;
    }

    let mut written = 0u64;
    for (i, t) in out_tensors.iter().enumerate() {
        let off = offsets[i];
        if off > written {
            out.write_all(&vec![0u8; (off - written) as usize])?;
            written = off;
        }
        out.write_all(&t.bytes)?;
        written += t.bytes.len() as u64;
    }
    out.flush()?;
    Ok(())
}

/// Dequantize a 2D GGUF weight matrix row-by-row into raw little-endian `f16` (`[n_rows, n_in]`).
pub fn dump_tensor_rows_f16(
    file: &GgufFile,
    tensor_name: &str,
    out_path: &Path,
) -> Result<(usize, usize)> {
    let t = file
        .find_tensor(tensor_name)
        .with_context(|| format!("tensor '{tensor_name}' not found"))?;
    if t.n_dims < 2 {
        bail!("tensor '{tensor_name}' is not 2D: {:?}", t.dims);
    }
    let n_in = t.dims[0] as usize;
    let n_rows = t.n_elements as usize / n_in;
    let row_bytes = t.n_bytes as usize / n_rows;
    let src_bytes = file.tensor_bytes(t);

    let mut out = BufWriter::with_capacity(8 << 20, File::create(out_path)?);
    const BATCH_ROWS: usize = 4096;
    let mut batch_u16 = vec![0u16; BATCH_ROWS * n_in];
    for r0 in (0..n_rows).step_by(BATCH_ROWS) {
        let count = (n_rows - r0).min(BATCH_ROWS);
        let dst = &mut batch_u16[..count * n_in];
        dst.par_chunks_mut(n_in)
            .enumerate()
            .try_for_each(|(dr, row_u16)| -> Result<()> {
                let r = r0 + dr;
                let mut f32_row = vec![0.0f32; n_in];
                crate::gemv::dequant_row_into(
                    t.ty,
                    &src_bytes[r * row_bytes..(r + 1) * row_bytes],
                    &mut f32_row,
                )?;
                for (o, &v) in row_u16.iter_mut().zip(f32_row.iter()) {
                    *o = half::f16::from_f32(v).to_bits();
                }
                Ok(())
            })?;
        let raw = unsafe {
            std::slice::from_raw_parts(dst.as_ptr() as *const u8, dst.len() * std::mem::size_of::<u16>())
        };
        out.write_all(raw)?;
    }
    out.flush()?;
    Ok((n_rows, n_in))
}
