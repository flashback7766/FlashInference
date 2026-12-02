use super::*;
use ash::vk;

pub(super) enum DecodeAttnPlan {
    Gdn {
        cw_off: u64,
        dt_off: u64,
        sa_off: u64,
        sn_off: u64,
        heads: usize,
        kv_heads: usize,
        channels: usize,
        kernel: usize,
        scale: f32,
        dev_y_total: u64,
        z_size: u64,
        gemvs: Vec<(CachedDispatch, u32, u32)>,
        step: CachedDispatch,
        out_gemv: (CachedDispatch, u32, u32),
    },
    Attn {
        slot_off: u64,
        slot_bytes: u64,
        prep_bytes: u64,
        kv_stride: usize,
        heads: usize,
        kv_heads: usize,
        dim: usize,
        half_rot: usize,
        dev_y_total: u64,
        gemvs: Vec<(CachedDispatch, u32, u32)>,
        prep: CachedDispatch,
        dec: CachedDispatch,
        dec_split: Option<CachedDispatch>,
        dec_reduce: Option<CachedDispatch>,
        out_gemv: (CachedDispatch, u32, u32),
    },
}

pub(super) struct DecodeMoePlan {
    pub(super) n_expert: usize,
    pub(super) n_ff: usize,
    pub(super) n_used: usize,
    pub(super) dev_y_end1: u64,
    pub(super) off_sel_w: u64,
    pub(super) sz_sel_w: u64,
    pub(super) off_acts: u64,
    pub(super) sz_acts: u64,
    pub(super) off_act_s: u64,
    pub(super) sz_ff: u64,
    pub(super) off_down_s: u64,
    pub(super) fused_sg: bool,
    pub(super) gemvs1: Vec<(CachedDispatch, u32, u32)>,
    pub(super) topk: CachedDispatch,
    pub(super) dec_gu: CachedDispatch,
    pub(super) ds: (CachedDispatch, u32, u32),
    pub(super) dec_dn: CachedDispatch,
}

pub(super) struct DecodeLayerPlan {
    pub(super) rms_attn: vk::DescriptorSet,
    pub(super) add_delta_a: bool,
    pub(super) attn: DecodeAttnPlan,
    pub(super) rms_post: vk::DescriptorSet,
    pub(super) moe: DecodeMoePlan,
}

pub(super) struct DecodeCache {
    pub(super) _pool: crate::vk::PersistentDescriptorPool,
    pub(super) specs_len: usize,
    pub(super) first_kv_stride: usize,
    pub(super) out_norm_off: u64,
    pub(super) out_norm_sz: u64,
    pub(super) n_embd: usize,
    pub(super) h_final_off: u64,
    pub(super) plans: Vec<DecodeLayerPlan>,
    pub(super) rms_final: vk::DescriptorSet,
    pub(super) head: (CachedDispatch, u32, u32),
}


