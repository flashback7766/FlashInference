use anyhow::{bail, Context, Result};
use memmap2::Mmap;
use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};

/// A GGUF metadata value.
///
/// Strings are kept as raw bytes: tokenizer vocabularies legitimately contain
/// byte sequences that are not valid UTF-8, and rewriting them would corrupt
/// the vocabulary later.
#[derive(Debug, Clone)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(Vec<u8>),
    Array(Vec<Value>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::U8(v) => Some(v as u64),
            Value::I8(v) => (v >= 0).then_some(v as u64),
            Value::U16(v) => Some(v as u64),
            Value::I16(v) => (v >= 0).then_some(v as u64),
            Value::U32(v) => Some(v as u64),
            Value::I32(v) => (v >= 0).then_some(v as u64),
            Value::U64(v) => Some(v),
            Value::I64(v) => (v >= 0).then_some(v as u64),
            Value::F32(v) => (v >= 0.0 && v.is_finite()).then_some(v as u64),
            Value::F64(v) => (v >= 0.0 && v.is_finite()).then_some(v as u64),
            Value::Bool(v) => Some(v as u64),
            Value::String(_) | Value::Array(_) => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(bytes) => std::str::from_utf8(bytes).ok(),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Value::U8(v) => Some(v as f64),
            Value::I8(v) => Some(v as f64),
            Value::U16(v) => Some(v as f64),
            Value::I16(v) => Some(v as f64),
            Value::U32(v) => Some(v as f64),
            Value::I32(v) => Some(v as f64),
            Value::U64(v) => Some(v as f64),
            Value::I64(v) => Some(v as f64),
            Value::F32(v) => Some(v as f64),
            Value::F64(v) => Some(v),
            Value::Bool(v) => Some(v as u8 as f64),
            Value::String(_) | Value::Array(_) => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub n_dims: u32,
    pub dims: [u64; 4],
    pub ty: u32,
    pub offset: u64,
    pub n_elements: u64,
    pub n_bytes: u64,
}

impl TensorInfo {
    pub fn n_rows(&self) -> u64 {
        if self.n_dims >= 2 { self.dims[1] } else { 1 }
    }
}

pub struct GgufFile {
    mmap: Mmap,
    file: File,
    pub meta: BTreeMap<String, Value>,
    pub tensors: Vec<TensorInfo>,
    pub data_offset: u64,
    pub tensor_table_offset: usize,
    pub version: u32,
    pub path: PathBuf,
}

impl GgufFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        // SAFETY: the mapping is read-only and the file handle outlives the map
        // call; memmap2 keeps the mapping alive for the lifetime of `self`.
        let mmap = unsafe { Mmap::map(&file) }
            .with_context(|| format!("mmap {}", path.display()))?;

        // Weight tensors are streamed once into Vulkan buffers.  Ask the
        // kernel to treat the mapping as sequential and to free pages behind
        // the reader; together with the per-tensor fadvise(DONTNEED) this
        // keeps page cache at a few hundred MiB instead of another 18 GiB.
        unsafe {
            libc::madvise(
                mmap.as_ptr() as *mut libc::c_void,
                mmap.len(),
                libc::MADV_SEQUENTIAL,
            );
        }

        let mut reader = Reader::new(&mmap);

        let magic = reader.take(4)?;
        if magic != b"GGUF" {
            bail!("not a GGUF file: {}", path.display());
        }
        let version = reader.u32()?;
        if version != 2 && version != 3 {
            bail!("unsupported GGUF version {version}");
        }
        let n_tensors = reader.u64()?;
        let n_kv = reader.u64()?;
        if n_tensors > 1_000_000 || n_kv > 1_000_000 {
            bail!("implausible GGUF counts: {n_tensors} tensors, {n_kv} metadata entries");
        }

        let mut meta = BTreeMap::new();
        for i in 0..n_kv {
            let key = reader.string().with_context(|| format!("metadata key #{i}"))?;
            let value = read_value(&mut reader, 0)
                .with_context(|| format!("metadata value for '{key}'"))?;
            meta.insert(key, value);
        }

        let tensor_table_offset = reader.pos();
        let mut tensors = Vec::with_capacity(n_tensors as usize);
        for i in 0..n_tensors {
            let name = reader.string().with_context(|| format!("tensor name #{i}"))?;
            let n_dims = reader.u32()?;
            if n_dims == 0 || n_dims > 4 {
                bail!("tensor '{name}': unsupported rank {n_dims}");
            }
            let mut dims = [1u64; 4];
            for d in dims.iter_mut().take(n_dims as usize) {
                *d = reader.u64()?;
            }
            let ty = reader.u32()?;
            let offset = reader.u64()?;

            let n_elements = dims[..n_dims as usize]
                .iter()
                .try_fold(1u64, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| anyhow::anyhow!("tensor '{name}': shape overflow"))?;
            let (block, block_bytes, _) = type_traits(ty)
                .ok_or_else(|| anyhow::anyhow!("tensor '{name}': unknown ggml type {ty}"))?;
            if n_elements % block as u64 != 0 {
                bail!("tensor '{name}': {n_elements} elements is not a multiple of {block}");
            }
            let n_bytes = n_elements / block as u64 * block_bytes as u64;

            tensors.push(TensorInfo {
                name,
                n_dims,
                dims,
                ty,
                offset,
                n_elements,
                n_bytes,
            });
        }

        let alignment = meta
            .get("general.alignment")
            .and_then(Value::as_u64)
            .filter(|v| *v >= 8 && *v <= 4096 && v.is_power_of_two())
            .unwrap_or(32);
        let data_offset = align_up(reader.pos() as u64, alignment);
        let file_len = mmap.len() as u64;
        if data_offset > file_len {
            bail!("GGUF data offset {data_offset} is past the end of the file");
        }
        for t in &tensors {
            if t.offset > file_len - data_offset
                || t.n_bytes > file_len - data_offset - t.offset
            {
                bail!("tensor '{}' points outside the file", t.name);
            }
        }

        Ok(Self {
            mmap,
            file,
            meta,
            tensors,
            data_offset,
            tensor_table_offset,
            version,
            path: path.to_path_buf(),
        })
    }

    /// Quantize all 2D/3D ACED weights into a compact mixed `IQ4_XS` + `Q8_0` GGUF.
    /// Embeddings, lm_head, routers, kv_low/high projections, and kda_beta use Q8_0 (high accuracy);
    /// all 256-aligned dense/MoE/KDA/Attn projections use IQ4_XS. 1D norms/biases stay F32.
    pub fn quantize_aced_mixed(&self, dst: &Path) -> Result<(usize, usize, u64, u64)> {
        use std::collections::HashMap;
        let mut map = HashMap::new();
        let mut iq4_count = 0usize;
        let mut q8_count = 0usize;
        let mut src_bytes = 0u64;
        let mut dst_bytes = 0u64;

        for t in &self.tensors {
            src_bytes += t.n_bytes;
            if t.n_dims < 2 {
                dst_bytes += t.n_bytes;
                continue;
            }
            let n_in = t.dims[0] as usize;
            let keep_q8 = t.name == "token_embd.weight"
                || t.name == "output.weight"
                || t.name == "kv_low_proj.weight"
                || t.name == "kv_high_proj.weight"
                || t.name.ends_with(".ffn_gate_inp.weight")
                || t.name.ends_with(".kda_beta.weight");

            if !keep_q8 && n_in % 256 == 0 {
                let data = self.requant_tensor_rows(t, 256, 136, crate::gemv::quantize_row_iq4xs)?;
                dst_bytes += data.len() as u64;
                map.insert(t.name.clone(), (23u32, data));
                iq4_count += 1;
            } else if n_in % 32 == 0 {
                let data = self.requant_tensor_rows(t, 32, 34, crate::gemv::quantize_row_q8_0)?;
                dst_bytes += data.len() as u64;
                map.insert(t.name.clone(), (8u32, data));
                q8_count += 1;
            } else {
                dst_bytes += t.n_bytes;
            }
        }
        self.write_requantized_gguf(dst, &map)?;
        Ok((iq4_count, q8_count, src_bytes, dst_bytes))
    }

    pub fn requant_tensor_iq4xs(&self, dst: &Path, tensor_name: &str) -> Result<()> {
        use std::collections::HashMap;
        let target = self
            .find_tensor(tensor_name)
            .ok_or_else(|| anyhow::anyhow!("tensor '{tensor_name}' not found"))?;
        if target.n_dims < 2 || target.dims[0] % 256 != 0 {
            bail!("tensor '{tensor_name}' shape {:?} not compatible with IQ4_XS", target.dims);
        }
        let data = self.requant_tensor_rows(target, 256, 136, crate::gemv::quantize_row_iq4xs)?;
        let mut map = HashMap::new();
        map.insert(tensor_name.to_string(), (23u32, data));
        self.write_requantized_gguf(dst, &map)
    }

    /// Surgically requantize all 2D tensors whose name ends with `suffix` into `Q8_0` (`ty = 8`).
    pub fn requant_tensors_q8_0(&self, dst: &Path, suffix: &str) -> Result<usize> {
        use std::collections::HashMap;
        let mut map = HashMap::new();
        for t in &self.tensors {
            if t.name.ends_with(suffix) && t.n_dims >= 2 && t.dims[0] % 32 == 0 && t.ty != 8 {
                let data = self.requant_tensor_rows(t, 32, 34, crate::gemv::quantize_row_q8_0)?;
                map.insert(t.name.clone(), (8u32, data));
            }
        }
        let count = map.len();
        self.write_requantized_gguf(dst, &map)?;
        Ok(count)
    }

    fn requant_tensor_rows<F>(
        &self,
        target: &TensorInfo,
        block_elems: usize,
        block_bytes: usize,
        quant_fn: F,
    ) -> Result<Vec<u8>>
    where
        F: Fn(&[f32], &mut [u8]) -> Result<()> + Sync,
    {
        use rayon::prelude::*;
        let n_in = target.dims[0] as usize;
        let n_rows = target.n_elements as usize / n_in;
        let src_row_bytes = target.n_bytes as usize / n_rows;
        let dst_row_bytes = (n_in / block_elems) * block_bytes;
        let src_bytes = self.tensor_bytes(target);
        let mut out_data = vec![0u8; n_rows * dst_row_bytes];
        out_data
            .par_chunks_mut(dst_row_bytes)
            .enumerate()
            .try_for_each(|(r, out_row)| -> Result<()> {
                let mut f32_row = vec![0.0f32; n_in];
                crate::gemv::dequant_row_into(
                    target.ty,
                    &src_bytes[r * src_row_bytes..(r + 1) * src_row_bytes],
                    &mut f32_row,
                )?;
                quant_fn(&f32_row, out_row)
            })?;
        Ok(out_data)
    }

    fn write_requantized_gguf(
        &self,
        dst: &Path,
        replacements: &std::collections::HashMap<String, (u32, Vec<u8>)>,
    ) -> Result<()> {
        use std::io::{BufWriter, Seek, Write};

        let alignment = self
            .get_u64("general.alignment")
            .filter(|v| *v >= 8 && *v <= 4096 && v.is_power_of_two())
            .unwrap_or(32);

        let mut out = BufWriter::with_capacity(8 << 20, File::create(dst)?);
        out.write_all(&self.mmap[..self.tensor_table_offset])?;

        let mut cur_off = 0u64;
        let mut new_offsets = Vec::with_capacity(self.tensors.len());
        for t in &self.tensors {
            let (ty, n_bytes) = if let Some((new_ty, data)) = replacements.get(&t.name) {
                (*new_ty, data.len() as u64)
            } else {
                (t.ty, t.n_bytes)
            };
            out.write_all(&(t.name.len() as u64).to_le_bytes())?;
            out.write_all(t.name.as_bytes())?;
            out.write_all(&t.n_dims.to_le_bytes())?;
            for &d in &t.dims[..t.n_dims as usize] {
                out.write_all(&d.to_le_bytes())?;
            }
            out.write_all(&ty.to_le_bytes())?;
            out.write_all(&cur_off.to_le_bytes())?;
            new_offsets.push((cur_off, n_bytes));
            cur_off = align_up(cur_off + n_bytes, alignment);
        }

        let pos = out.stream_position()?;
        let data_off = align_up(pos, alignment);
        if data_off > pos {
            let pad = vec![0u8; (data_off - pos) as usize];
            out.write_all(&pad)?;
        }

        let mut written_rel = 0u64;
        for (i, t) in self.tensors.iter().enumerate() {
            let (off, n_bytes) = new_offsets[i];
            if off > written_rel {
                let pad = vec![0u8; (off - written_rel) as usize];
                out.write_all(&pad)?;
                written_rel = off;
            }
            if let Some((_, data)) = replacements.get(&t.name) {
                out.write_all(data)?;
            } else {
                out.write_all(self.tensor_bytes(t))?;
            }
            written_rel += n_bytes;
        }
        out.flush()?;
        Ok(())
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.meta.get(key)
    }

    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.get(key).and_then(Value::as_u64)
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(Value::as_str)
    }

    pub fn find_tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    pub fn tensor_bytes(&self, t: &TensorInfo) -> &[u8] {
        let start = self.data_offset as usize + t.offset as usize;
        &self.mmap[start..start + t.n_bytes as usize]
    }

    /// Drop clean page-cache pages after weights have been copied elsewhere.
    pub fn drop_cache(&self) -> std::io::Result<()> {
        self.drop_cache_range(0, self.mmap.len() as u64);
        Ok(())
    }

    /// Drop page-cache pages covering a byte range of the mapping.
    pub fn drop_cache_range(&self, offset: u64, len: u64) {
        const PAGE: u64 = 4096;
        let map_len = self.mmap.len() as u64;
        if offset >= map_len || len == 0 {
            return;
        }
        let start = offset & !(PAGE - 1);
        let end = (offset.saturating_add(len).saturating_add(PAGE - 1)) & !(PAGE - 1);
        let end = end.min(map_len);
        if end <= start {
            return;
        }
        unsafe {
            libc::madvise(
                self.mmap.as_ptr().add(start as usize) as *mut libc::c_void,
                (end - start) as usize,
                libc::MADV_DONTNEED,
            );
            // MADV_DONTNEED only unmaps the pages from this process.  The
            // clean pages can stay in the page cache; fadvise actually
            // invalidates them, which is what keeps the footprint bounded.
            libc::posix_fadvise(
                std::os::unix::io::AsRawFd::as_raw_fd(&self.file),
                start as libc::off_t,
                (end - start) as libc::off_t,
                libc::POSIX_FADV_DONTNEED,
            );
        }
    }

    /// Force the kernel to drop all cached pages of the model file.
    pub fn evict_page_cache(&self) {
        unsafe {
            libc::posix_fadvise(
                std::os::unix::io::AsRawFd::as_raw_fd(&self.file),
                0,
                0,
                libc::POSIX_FADV_DONTNEED,
            );
        }
    }
}

impl Drop for GgufFile {
    fn drop(&mut self) {
        // Scanning eight models must not leave their metadata - or readahead
        // that slipped into the weight region - in page cache.
        self.evict_page_cache();
    }
}

struct Reader<'a> {
    data: &'a [u8],
    off: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, off: 0 }
    }

    fn pos(&self) -> usize {
        self.off
    }

    fn remaining(&self) -> usize {
        self.data.len() - self.off
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if n > self.remaining() {
            bail!("truncated GGUF: need {n} bytes, have {}", self.remaining());
        }
        let out = &self.data[self.off..self.off + n];
        self.off += n;
        Ok(out)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn string_bytes(&mut self) -> Result<Vec<u8>> {
        let len = self.u64()?;
        if len > self.remaining() as u64 {
            bail!("string length {len} exceeds the remaining file");
        }
        Ok(self.take(len as usize)?.to_vec())
    }

    fn string(&mut self) -> Result<String> {
        let bytes = self.string_bytes()?;
        String::from_utf8(bytes).context("metadata key is not valid UTF-8")
    }
}

fn read_value(reader: &mut Reader<'_>, depth: u8) -> Result<Value> {
    if depth > 8 {
        bail!("metadata nesting is too deep");
    }
    let ty = reader.u32()?;
    read_typed_value(reader, ty, depth)
}

/// Read a value whose type is already known.
///
/// Array elements are stored without per-element type tags: the element type
/// is written once, followed by the raw values. Recursing through `read_value`
/// here would consume the first element's bytes as a type id and desynchronise
/// the whole metadata stream.
fn read_typed_value(reader: &mut Reader<'_>, ty: u32, depth: u8) -> Result<Value> {
    if depth > 8 {
        bail!("metadata nesting is too deep");
    }
    Ok(match ty {
        0 => Value::U8(reader.u8()?),
        1 => Value::I8(reader.u8()? as i8),
        2 => Value::U16(reader.u16()?),
        3 => Value::I16(reader.u16()? as i16),
        4 => Value::U32(reader.u32()?),
        5 => Value::I32(reader.u32()? as i32),
        6 => Value::F32(reader.f32()?),
        7 => Value::Bool(reader.u8()? != 0),
        8 => Value::String(reader.string_bytes()?),
        9 => {
            let element_type = reader.u32()?;
            let count = reader.u64()?;
            if count > reader.remaining() as u64 || count > 50_000_000 {
                bail!("invalid metadata array length {count}");
            }
            let mut items = Vec::with_capacity(count as usize);
            for _ in 0..count {
                items.push(read_typed_value(reader, element_type, depth + 1)?);
            }
            Value::Array(items)
        }
        10 => Value::U64(reader.u64()?),
        11 => Value::I64(reader.i64()?),
        12 => Value::F64(reader.f64()?),
        other => bail!("unknown GGUF metadata type {other}"),
    })
}

fn align_up(value: u64, alignment: u64) -> u64 {
    value.div_ceil(alignment) * alignment
}

fn type_traits(ty: u32) -> Option<(u32, u32, &'static str)> {
    // (ggml type, elements per block, bytes per block, name)
    const TRAITS: &[(u32, u32, u32, &str)] = &[
        (0, 1, 4, "F32"),
        (1, 1, 2, "F16"),
        (2, 32, 18, "Q4_0"),
        (3, 32, 20, "Q4_1"),
        (6, 32, 22, "Q5_0"),
        (7, 32, 24, "Q5_1"),
        (8, 32, 34, "Q8_0"),
        (9, 32, 36, "Q8_1"),
        (10, 256, 84, "Q2_K"),
        (11, 256, 110, "Q3_K"),
        (12, 256, 144, "Q4_K"),
        (13, 256, 176, "Q5_K"),
        (14, 256, 210, "Q6_K"),
        (15, 256, 292, "Q8_K"),
        (16, 256, 66, "IQ2_XXS"),
        (17, 256, 74, "IQ2_XS"),
        (18, 256, 98, "IQ3_XXS"),
        (19, 256, 50, "IQ1_S"),
        (20, 32, 18, "IQ4_NL"),
        (21, 256, 110, "IQ3_S"),
        (22, 256, 82, "IQ2_S"),
        (23, 256, 136, "IQ4_XS"),
        (24, 1, 1, "I8"),
        (25, 1, 2, "I16"),
        (26, 1, 4, "I32"),
        (27, 1, 8, "I64"),
        (28, 1, 8, "F64"),
        (29, 256, 56, "IQ1_M"),
        (30, 1, 2, "BF16"),
        (34, 256, 54, "TQ1_0"),
        (35, 256, 66, "TQ2_0"),
        (36, 32, 17, "MXFP4"),
    ];
    TRAITS
        .iter()
        .find(|(id, _, _, _)| *id == ty)
        .map(|&(_, block, bytes, name)| (block, bytes, name))
}

pub fn type_name(ty: u32) -> &'static str {
    type_traits(ty).map_or("UNKNOWN", |(_, _, name)| name)
}
