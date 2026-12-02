//! Serialized KV-edge and GDN/EAGLE-3 checkpoint payloads for exact prefix caching.

use anyhow::{bail, Result};

const MAGIC_EDGE: &[u8; 8] = b"FMKVEDG1";
const MAGIC_CKPT: &[u8; 8] = b"FMCKPT01";

#[derive(Clone)]
pub struct AttnKvLayerSlice {
    pub kv_slot: usize,
    pub n_kv: usize,
    pub row_u32: usize,
    /// Packed K [n_kv * len_tok * row_u32] followed by V [n_kv * len_tok * row_u32].
    pub kv_data: Vec<u32>,
}

#[derive(Clone)]
pub struct Eagle3KvSlice {
    pub n_kv: usize,
    pub row_u32: usize,
    /// Packed K [n_kv * len_tok * row_u32] followed by V [n_kv * len_tok * row_u32].
    pub kv_data: Vec<u32>,
}

#[derive(Clone)]
pub struct KvEdgeData {
    pub start_tok: usize,
    pub len_tok: usize,
    pub layers: Vec<AttnKvLayerSlice>,
    pub eagle3: Option<Eagle3KvSlice>,
}

#[derive(Clone)]
pub struct GdnLayerSnapshot {
    pub il: usize,
    pub gpu_slot: usize,
    pub conv_parity: usize,
    /// Raw state_bytes (f16 state) followed by active conv_bytes (f32 conv history).
    pub data: Vec<u8>,
}

#[derive(Clone)]
pub struct SessionCheckpoint {
    pub pos: usize,
    pub gdn_layers: Vec<GdnLayerSnapshot>,
    pub last_hidden: Vec<f32>,
    pub eagle_kv_start: usize,
    pub eagle_pending_pos0: usize,
    pub eagle_pending_e_aux: Vec<f32>,
    pub eagle_last_aux: Vec<f32>,
}

impl KvEdgeData {
    pub fn byte_size(&self) -> usize {
        let mut total = std::mem::size_of::<Self>();
        for l in &self.layers {
            total += std::mem::size_of::<AttnKvLayerSlice>() + l.kv_data.len() * 4;
        }
        if let Some(ref e) = self.eagle3 {
            total += std::mem::size_of::<Eagle3KvSlice>() + e.kv_data.len() * 4;
        }
        total
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.byte_size() + 64);
        out.extend_from_slice(MAGIC_EDGE);
        push_u64(&mut out, self.start_tok as u64);
        push_u64(&mut out, self.len_tok as u64);
        push_u32(&mut out, self.layers.len() as u32);
        for l in &self.layers {
            push_u32(&mut out, l.kv_slot as u32);
            push_u32(&mut out, l.n_kv as u32);
            push_u32(&mut out, l.row_u32 as u32);
            push_u32(&mut out, l.kv_data.len() as u32);
            out.extend_from_slice(bytemuck::cast_slice(&l.kv_data));
        }
        match &self.eagle3 {
            Some(e) => {
                out.push(1);
                push_u32(&mut out, e.n_kv as u32);
                push_u32(&mut out, e.row_u32 as u32);
                push_u32(&mut out, e.kv_data.len() as u32);
                out.extend_from_slice(bytemuck::cast_slice(&e.kv_data));
            }
            None => out.push(0),
        }
        out
    }

    pub fn from_bytes(buf: &[u8]) -> Result<Self> {
        let mut cur = Cursor::new(buf);
        cur.expect_magic(MAGIC_EDGE)?;
        let start_tok = cur.read_u64()? as usize;
        let len_tok = cur.read_u64()? as usize;
        let n_layers = cur.read_u32()? as usize;
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let kv_slot = cur.read_u32()? as usize;
            let n_kv = cur.read_u32()? as usize;
            let row_u32 = cur.read_u32()? as usize;
            let n_words = cur.read_u32()? as usize;
            let kv_data = cur.read_u32_vec(n_words)?;
            layers.push(AttnKvLayerSlice {
                kv_slot,
                n_kv,
                row_u32,
                kv_data,
            });
        }
        let has_e3 = cur.read_u8()? != 0;
        let eagle3 = if has_e3 {
            let n_kv = cur.read_u32()? as usize;
            let row_u32 = cur.read_u32()? as usize;
            let n_words = cur.read_u32()? as usize;
            let kv_data = cur.read_u32_vec(n_words)?;
            Some(Eagle3KvSlice {
                n_kv,
                row_u32,
                kv_data,
            })
        } else {
            None
        };
        Ok(Self {
            start_tok,
            len_tok,
            layers,
            eagle3,
        })
    }
}

impl SessionCheckpoint {
    pub fn byte_size(&self) -> usize {
        let mut total = std::mem::size_of::<Self>()
            + self.last_hidden.len() * 4
            + self.eagle_pending_e_aux.len() * 4
            + self.eagle_last_aux.len() * 4;
        for g in &self.gdn_layers {
            total += std::mem::size_of::<GdnLayerSnapshot>() + g.data.len();
        }
        total
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.byte_size() + 64);
        out.extend_from_slice(MAGIC_CKPT);
        push_u64(&mut out, self.pos as u64);
        push_u32(&mut out, self.gdn_layers.len() as u32);
        for g in &self.gdn_layers {
            push_u32(&mut out, g.il as u32);
            push_u32(&mut out, g.gpu_slot as u32);
            push_u32(&mut out, g.conv_parity as u32);
            push_u32(&mut out, g.data.len() as u32);
            out.extend_from_slice(&g.data);
        }
        push_f32_slice(&mut out, &self.last_hidden);
        push_u64(&mut out, self.eagle_kv_start as u64);
        push_u64(&mut out, self.eagle_pending_pos0 as u64);
        push_f32_slice(&mut out, &self.eagle_pending_e_aux);
        push_f32_slice(&mut out, &self.eagle_last_aux);
        out
    }

    pub fn from_bytes(buf: &[u8]) -> Result<Self> {
        let mut cur = Cursor::new(buf);
        cur.expect_magic(MAGIC_CKPT)?;
        let pos = cur.read_u64()? as usize;
        let n_gdn = cur.read_u32()? as usize;
        let mut gdn_layers = Vec::with_capacity(n_gdn);
        for _ in 0..n_gdn {
            let il = cur.read_u32()? as usize;
            let gpu_slot = cur.read_u32()? as usize;
            let conv_parity = cur.read_u32()? as usize;
            let data_len = cur.read_u32()? as usize;
            let data = cur.read_bytes(data_len)?.to_vec();
            gdn_layers.push(GdnLayerSnapshot {
                il,
                gpu_slot,
                conv_parity,
                data,
            });
        }
        let last_hidden = cur.read_f32_vec()?;
        let eagle_kv_start = cur.read_u64()? as usize;
        let eagle_pending_pos0 = cur.read_u64()? as usize;
        let eagle_pending_e_aux = cur.read_f32_vec()?;
        let eagle_last_aux = cur.read_f32_vec()?;
        Ok(Self {
            pos,
            gdn_layers,
            last_hidden,
            eagle_kv_start,
            eagle_pending_pos0,
            eagle_pending_e_aux,
            eagle_last_aux,
        })
    }
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_f32_slice(out: &mut Vec<u8>, s: &[f32]) {
    push_u32(out, s.len() as u32);
    out.extend_from_slice(bytemuck::cast_slice(s));
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| anyhow::anyhow!("corrupt cache record length"))?;
        if end > self.buf.len() {
            bail!("unexpected EOF in cache record");
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn expect_magic(&mut self, magic: &[u8; 8]) -> Result<()> {
        let got = self.read_bytes(8)?;
        if got != magic {
            bail!("invalid cache record magic");
        }
        Ok(())
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes(b.try_into().unwrap()))
    }

    fn read_u64(&mut self) -> Result<u64> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes(b.try_into().unwrap()))
    }

    fn read_u32_vec(&mut self, n: usize) -> Result<Vec<u32>> {
        let bytes = self.read_bytes(n * 4)?;
        let mut v = vec![0u32; n];
        bytemuck::cast_slice_mut(&mut v).copy_from_slice(bytes);
        Ok(v)
    }

    fn read_f32_vec(&mut self) -> Result<Vec<f32>> {
        let n = self.read_u32()? as usize;
        let bytes = self.read_bytes(n * 4)?;
        let mut v = vec![0.0f32; n];
        bytemuck::cast_slice_mut(&mut v).copy_from_slice(bytes);
        Ok(v)
    }
}
