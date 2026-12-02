//! Backend-independent interface used by the forward orchestration.
//!
//! Vulkan is the first implementation; CPU AVX2 and CUDA can implement the
//! same trait without changing the layer/MoE/GDN code in `forward.rs`.

use crate::gguf::GgufFile;
use crate::model::QwenConfig;
use crate::runtime::{BatchOp, GemmOp, TensorRef};
use anyhow::Result;

#[derive(Clone, Copy, Debug)]
pub enum EagleAuxRef {
    Store(usize),
    Verify { k: usize, node: usize },
}

#[derive(Clone, Copy)]
pub enum DecodeAttnStatic {
    Attn {
        kv_slot: usize,
        q_norm_off: u64,
        q_norm_sz: u64,
        k_norm_off: u64,
        k_norm_sz: u64,
        inv_freq_off: u64,
        inv_freq_sz: u64,
        kv_stride: usize,
        heads: usize,
        kv_heads: usize,
        dim: usize,
        half_rot: usize,
    },
    Gdn {
        gdn_slot: usize,
        cw_off: u64,
        dt_off: u64,
        sa_off: u64,
        sn_off: u64,
        heads: usize,
        kv_heads: usize,
        s: usize,
        kernel: usize,
        channels: usize,
    },
}

#[derive(Clone)]
pub struct DecodeLayerSpec {
    pub il: usize,
    pub attn_norm_off: u64,
    pub attn_norm_sz: u64,
    pub post_norm_off: u64,
    pub post_norm_sz: u64,
    pub sg_w_off: u64,
    pub sg_w_sz: u64,
    pub kind: DecodeAttnStatic,
    pub n_expert: usize,
    pub n_ff: usize,
    pub n_used: usize,
}

#[derive(Clone)]
pub struct MtpLayerSpec {
    pub layer: DecodeLayerSpec,
    pub enorm_off: u64,
    pub enorm_sz: u64,
    pub hnorm_off: u64,
    pub hnorm_sz: u64,
    pub shared_head_norm_off: u64,
    pub shared_head_norm_sz: u64,
}

#[derive(Clone, Copy)]
pub struct GpuResidualCfg<'a> {
    pub norm_w: &'a [f32],
    pub eps: f32,
    pub h_src_slot: usize,
    pub h_dst_slot: usize,
    pub d_src_slot: usize,
    pub add_prev: bool,
    pub init_h: Option<&'a [f32]>,
    pub shared_gate_w: Option<&'a [f32]>,
}

pub trait Backend {
    fn name(&self) -> &'static str;
    fn config(&self) -> &QwenConfig;
    fn model_file(&self) -> &GgufFile;

    fn tensor(&self, name: &str) -> Result<&TensorRef>;
    fn read_f32(&self, name: &str) -> Result<Vec<f32>>;
    fn read_f32_all(&self, name: &str) -> Result<Vec<f32>>;

    fn embedding(&self, token: usize) -> Result<Vec<f32>>;
    fn logits(&self, hidden: &[f32]) -> Result<Vec<f32>>;

    fn linear(&self, name: &str, x: &[f32], row_start: usize, rows: usize) -> Result<Vec<f32>>;
    fn linear_batch(&self, ops: &[BatchOp<'_>]) -> Result<Vec<Vec<f32>>>;

    fn gemm_prefill(&self, name: &str, x: &[f32], tokens: usize, row_start: usize, rows: usize)
        -> Result<Vec<f32>>;
    fn gemm_prefill_into(
        &self,
        name: &str,
        x: &[f32],
        tokens: usize,
        row_start: usize,
        rows: usize,
        out: &mut [f32],
    ) -> Result<()>;
    fn gemm_prefill_multi(
        &self,
        x: &[f32],
        tokens: usize,
        targets: &[(&str, usize, usize)],
    ) -> Result<Vec<Vec<f32>>>;
    fn gemm_prefill_multi_into(
        &self,
        x: &[f32],
        tokens: usize,
        targets: &[(&str, usize, usize)],
        outs: &mut [Vec<f32>],
    ) -> Result<()>;
    fn gemm_batch_prefill(&self, ops: &[GemmOp<'_>]) -> Result<Vec<Vec<f32>>>;
    fn gemm_batch_prefill_pair(
        &self,
        ops_a: &[GemmOp<'_>],
        ops_b: &[GemmOp<'_>],
    ) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>)>;
    #[allow(clippy::too_many_arguments)]
    fn attention_flash_batch_into(
        &self,
        q_scaled: &[f32],
        k_cache: &[f32],
        v_cache: &[f32],
        gate: Option<&[f32]>,
        tokens: usize,
        kv_len: usize,
        heads: usize,
        kv_heads: usize,
        dim: usize,
        stride: usize,
        base_pos: usize,
        out: &mut [f32],
    ) -> Result<()>;

    #[allow(clippy::too_many_arguments)]
    fn moe_stage1_gpu(
        &self,
        h: &[f32],
        tokens: usize,
        router_name: &str,
        gate_s_name: &str,
        up_s_name: &str,
        down_s_name: &str,
        n_expert: usize,
        n_ff: usize,
        n_embd: usize,
        router_out: &mut [f32],
    ) -> Result<bool>;

    #[allow(clippy::too_many_arguments)]
    fn moe_grouped_into(
        &self,
        gate_name: &str,
        up_name: &str,
        down_name: &str,
        h: &[f32],
        tokens: usize,
        n_used: usize,
        tiles_up_n16: &[[u32; 4]],
        tiles_up_n64: &[[u32; 4]],
        tiles_down_n16: &[[u32; 4]],
        tiles_down_n64: &[[u32; 4]],
        assign_tok: &[u32],
        assign_exp: &[u32],
        slot_assign: &[u32],
        slot_weight: &[f32],
        base_down_s: Option<(&[f32], &[f32])>,
        shared_gates_gpu: Option<&[f32]>,
        reuse_stage1: bool,
        out: &mut [f32],
    ) -> Result<Option<bool>>;

    fn upload_static_f32(&self, _data: &[f32]) -> Result<bool> {
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_token_gpu(
        &self,
        _x_embed: &[f32],
        _specs: &[DecodeLayerSpec],
        _kv_prev_len: usize,
        _gdn_zero: &[bool],
        _gdn_parity: &[usize],
        _out_norm_off: u64,
        _out_norm_sz: u64,
        _n_embd: usize,
        _eps: f32,
        _pos: usize,
        _no_shexp: bool,
        _hidden_out: Option<&mut [f32]>,
        _logits_out: &mut [f32],
    ) -> Result<bool> {
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_batch_gpu(
        &self,
        _x_embeds: &[f32],
        _specs: &[DecodeLayerSpec],
        _positions: &[usize],
        _parents: &[i32],
        _out_banks: &[u8],
        _kv_prev_len: usize,
        _gdn_zero: &[bool],
        _gdn_parity: &[usize],
        _active_gdn_bank: usize,
        _out_norm_off: u64,
        _out_norm_sz: u64,
        _eps: f32,
        _no_shexp: bool,
        _logits_out: Option<&mut [f32]>,
        _argmax_out: Option<&mut [usize]>,
        _topk_out: Option<(&mut [(usize, f32)], usize)>,
        _hidden_out: Option<&mut [f32]>,
        _aux_capture: Option<([usize; 3], &mut [f32])>,
    ) -> Result<bool> {
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_batch_tokens_gpu(
        &self,
        _tokens: &[usize],
        _specs: &[DecodeLayerSpec],
        _positions: &[usize],
        _parents: &[i32],
        _out_banks: &[u8],
        _kv_prev_len: usize,
        _gdn_zero: &[bool],
        _gdn_parity: &[usize],
        _active_gdn_bank: usize,
        _out_norm_off: u64,
        _out_norm_sz: u64,
        _eps: f32,
        _no_shexp: bool,
        _logits_out: Option<&mut [f32]>,
        _argmax_out: Option<&mut [usize]>,
        _topk_out: Option<(&mut [(usize, f32)], usize)>,
        _hidden_out: Option<&mut [f32]>,
        _aux_capture: Option<([usize; 3], &mut [f32])>,
    ) -> Result<bool> {
        Ok(false)
    }

    fn supports_verify_topk(&self) -> bool {
        false
    }

    fn sync_gdn_bank_to_zero(
        &self,
        _active_bank: usize,
        _specs: &[DecodeLayerSpec],
        _gdn_parity: &mut [usize],
    ) -> Result<()> {
        Ok(())
    }

    fn commit_kv_branch(
        &self,
        _specs: &[DecodeLayerSpec],
        _kv_prev_len: usize,
        _chosen_nodes: &[usize],
    ) -> Result<()> {
        Ok(())
    }

    fn upload_mtp_shortlist(&self, _ids: &[u32]) -> Result<()> {
        Ok(())
    }

    fn ensure_dev_kv_buf_bytes(&self, _min_bytes: u64) -> Result<()> {
        Ok(())
    }

    fn py_buf_head_sample(&self, _idx: usize, _out: &mut [f32; 4]) -> Result<()> {
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn mtp_draft_gpu(
        &self,
        _spec: &MtpLayerSpec,
        _catchup_eh: &[f32],
        _catchup_pos0: usize,
        _cur_e: &[f32],
        _cur_h: &[f32],
        _cur_pos: usize,
        _kv_start: usize,
        _n_short: usize,
        _eps: f32,
        _no_shexp: bool,
        _want_h40: bool,
        _h40_out: Option<&mut [f32]>,
        _top4_out: &mut [(usize, f32); 4],
    ) -> Result<bool> {
        Ok(false)
    }

    fn load_eagle3(&self, _path: &std::path::Path, _max_ctx: usize) -> Result<()> {
        anyhow::bail!("eagle3 not supported on this backend")
    }

    fn eagle3_aux_layers(&self) -> Option<[usize; 3]> {
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn eagle3_draft_gpu(
        &self,
        _catchup_e_aux: &[f32],
        _catchup_pos0: usize,
        _cur_e: &[f32],
        _cur_h_or_aux: &[f32],
        _cur_pos: usize,
        _kv_start: usize,
        _want_h_next: bool,
        _h_next_out: Option<&mut [f32]>,
        _top4_out: &mut [(usize, f32); 4],
    ) -> Result<bool> {
        Ok(false)
    }

    fn supports_eagle3_gpu_chain(&self) -> bool {
        false
    }

    fn flush_eagle3_aux_gpu(&self, _ops: &[(usize, usize, usize)]) -> Result<()> {
        Ok(())
    }

    fn read_eagle3_step_h1(&self, _step_idx: usize, _out: &mut [f32]) -> Result<()> {
        Ok(())
    }

    fn read_eagle3_aux_ref(&self, _aux_ref: EagleAuxRef, _out: &mut [f32]) -> Result<()> {
        Ok(())
    }

    fn export_gdn_snapshot(
        &self,
        _specs: &[DecodeLayerSpec],
        _gdn_dirty: &[bool],
        _gdn_parity: &[usize],
    ) -> Result<Vec<crate::prompt_state::GdnLayerSnapshot>> {
        Ok(Vec::new())
    }

    fn import_gdn_snapshot(
        &self,
        _specs: &[DecodeLayerSpec],
        _snap: &[crate::prompt_state::GdnLayerSnapshot],
    ) -> Result<()> {
        Ok(())
    }

    fn export_kv_edge(
        &self,
        _specs: &[DecodeLayerSpec],
        _start_tok: usize,
        _end_tok: usize,
        _include_eagle3: bool,
    ) -> Result<crate::prompt_state::KvEdgeData> {
        anyhow::bail!("export_kv_edge not supported on this backend")
    }

    fn import_kv_edges(
        &self,
        _specs: &[DecodeLayerSpec],
        _edges: &[&crate::prompt_state::KvEdgeData],
    ) -> Result<()> {
        anyhow::bail!("import_kv_edges not supported on this backend")
    }

    #[allow(clippy::too_many_arguments)]
    fn eagle3_draft_chain_gpu(
        &self,
        _catchup_f32: &[f32],
        _catchup_gpu: &[(usize, EagleAuxRef)],
        _catchup_pos0: usize,
        _cur_tok: usize,
        _cur_aux_f32: &[f32],
        _cur_aux_gpu: Option<EagleAuxRef>,
        _cur_pos: usize,
        _kv_start: usize,
        _n_steps: usize,
        _top4s_out: &mut [[(usize, f32); 4]],
    ) -> Result<bool> {
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_decode_gpu(
        &self,
        _router_name: &str,
        _gate_s_name: &str,
        _up_s_name: &str,
        _down_s_name: &str,
        _sg_w_name: &str,
        _gate_name: &str,
        _up_name: &str,
        _down_name: &str,
        _x: &[f32],
        _n_expert: usize,
        _n_ff: usize,
        _n_used: usize,
        _n_embd: usize,
        _no_shexp: bool,
        _out: &mut [f32],
    ) -> Result<bool> {
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_decode_gpu(
        &self,
        _gpu_slot: usize,
        _qkv_name: &str,
        _z_name: &str,
        _beta_name: &str,
        _alpha_name: &str,
        _out_name: &str,
        _x: &[f32],
        _state: &[f32],
        _conv_hist: &[f32],
        _state_is_zero: bool,
        _gpu_valid: &mut bool,
        _conv_parity: &mut usize,
        _conv_w: &[f32],
        _dt_bias: &[f32],
        _ssm_a: &[f32],
        _ssm_norm: &[f32],
        _heads: usize,
        _kv_heads: usize,
        _s: usize,
        _kernel: usize,
        _eps: f32,
        _out: &mut [f32],
    ) -> Result<bool> {
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_decode_gpu_q8(
        &self,
        _gpu_slot: usize,
        _q_name: &str,
        _k_name: &str,
        _v_name: &str,
        _out_name: &str,
        _x: &[f32],
        _pos: usize,
        _q_norm: &[f32],
        _k_norm: &[f32],
        _inv_freq: &[f32],
        _k_cache: &[u32],
        _v_cache: &[u32],
        _prev_len: usize,
        _kv_stride: usize,
        _kv_gpu_valid: &mut bool,
        _heads: usize,
        _kv_heads: usize,
        _dim: usize,
        _half_rot: usize,
        _eps: f32,
        _out: &mut [f32],
    ) -> Result<bool> {
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_prefill_gpu(
        &self,
        q_name: &str,
        k_name: &str,
        v_name: &str,
        out_name: &str,
        h: &[f32],
        tokens: usize,
        base_pos: usize,
        q_norm: &[f32],
        k_norm: &[f32],
        inv_freq: &[f32],
        k_cache: &mut [f32],
        v_cache: &mut [f32],
        prev_len: usize,
        kv_stride: usize,
        heads: usize,
        kv_heads: usize,
        dim: usize,
        half_rot: usize,
        eps: f32,
        out: &mut [f32],
    ) -> Result<bool>;

    #[allow(clippy::too_many_arguments)]
    fn attention_prefill_gpu_q8(
        &self,
        _q_name: &str,
        _k_name: &str,
        _v_name: &str,
        _out_name: &str,
        _h: &[f32],
        _tokens: usize,
        _base_pos: usize,
        _q_norm: &[f32],
        _k_norm: &[f32],
        _inv_freq: &[f32],
        _k_cache: &mut [u32],
        _v_cache: &mut [u32],
        _prev_len: usize,
        _kv_stride: usize,
        _heads: usize,
        _kv_heads: usize,
        _dim: usize,
        _half_rot: usize,
        _eps: f32,
        _out: &mut [f32],
    ) -> Result<bool> {
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_prefill_gpu(
        &self,
        qkv_name: &str,
        z_name: &str,
        beta_name: &str,
        alpha_name: &str,
        out_name: &str,
        h: &[f32],
        tokens: usize,
        state: &mut [f32],
        conv_hist: &mut [f32],
        state_is_zero: bool,
        conv_w: &[f32],
        dt_bias: &[f32],
        ssm_a: &[f32],
        ssm_norm: &[f32],
        heads: usize,
        kv_heads: usize,
        s: usize,
        kernel: usize,
        eps: f32,
        out: &mut [f32],
    ) -> Result<bool>;

    fn integrity_check(&self) -> Result<()>;
    fn verify_exps(&self, max_layers: usize, repair: bool) -> Result<usize>;
    fn total_weight_bytes(&self) -> u64;

    fn supports_gpu_residual(&self, _tokens: usize, _n_embd: usize) -> bool {
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_chunk_gpu(
        &self,
        _chunk_x: &[f32],
        _specs: &[DecodeLayerSpec],
        _moe_ks: &[usize],
        _gdn_dirty: &mut [bool],
        _gdn_gpu_valid: &mut [bool],
        _gdn_parity: &mut [usize],
        _kv_gpu_valid: &mut [bool],
        _kv_prev_len: usize,
        _tokens: usize,
        _n_embd: usize,
        _eps: f32,
        _no_shexp: bool,
        _aux_capture: Option<([usize; 3], usize, usize, &mut [Vec<f32>; 3])>,
    ) -> Result<Option<(usize, usize)>> {
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_prefill_gpu_res(
        &self,
        _qkv_name: &str,
        _z_name: &str,
        _beta_name: &str,
        _alpha_name: &str,
        _out_name: &str,
        _res: GpuResidualCfg<'_>,
        _d_dst_slot: usize,
        _gpu_slot: usize,
        _gpu_valid: &mut bool,
        _conv_parity: &mut usize,
        _tokens: usize,
        _state: &mut [f32],
        _conv_hist: &mut [f32],
        _state_is_zero: bool,
        _conv_w: &[f32],
        _dt_bias: &[f32],
        _ssm_a: &[f32],
        _ssm_norm: &[f32],
        _heads: usize,
        _kv_heads: usize,
        _s: usize,
        _kernel: usize,
        _eps: f32,
    ) -> Result<bool> {
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_prefill_gpu_res(
        &self,
        _q_name: &str,
        _k_name: &str,
        _v_name: &str,
        _out_name: &str,
        _res: GpuResidualCfg<'_>,
        _d_dst_slot: usize,
        _tokens: usize,
        _base_pos: usize,
        _q_norm: &[f32],
        _k_norm: &[f32],
        _inv_freq: &[f32],
        _k_cache: &mut [f32],
        _v_cache: &mut [f32],
        _prev_len: usize,
        _kv_stride: usize,
        _heads: usize,
        _kv_heads: usize,
        _dim: usize,
        _half_rot: usize,
        _eps: f32,
    ) -> Result<bool> {
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention_prefill_gpu_res_q8(
        &self,
        _q_name: &str,
        _k_name: &str,
        _v_name: &str,
        _out_name: &str,
        _res: GpuResidualCfg<'_>,
        _d_dst_slot: usize,
        _gpu_slot: usize,
        _kv_gpu_valid: &mut bool,
        _tokens: usize,
        _base_pos: usize,
        _q_norm: &[f32],
        _k_norm: &[f32],
        _inv_freq: &[f32],
        _k_cache: &mut [u32],
        _v_cache: &mut [u32],
        _prev_len: usize,
        _kv_stride: usize,
        _heads: usize,
        _kv_heads: usize,
        _dim: usize,
        _half_rot: usize,
        _eps: f32,
    ) -> Result<bool> {
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_stage1_gpu_res(
        &self,
        _res: GpuResidualCfg<'_>,
        _tokens: usize,
        _router_name: &str,
        _gate_s_name: &str,
        _up_s_name: &str,
        _down_s_name: &str,
        _n_expert: usize,
        _n_ff: usize,
        _n_embd: usize,
        _router_out: &mut [f32],
        _shared_gates_out: Option<&mut [f32]>,
    ) -> Result<bool> {
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_grouped_into_dev(
        &self,
        _gate_name: &str,
        _up_name: &str,
        _down_name: &str,
        _tokens: usize,
        _n_used: usize,
        _tiles_up_n16: &[[u32; 4]],
        _tiles_up_n64: &[[u32; 4]],
        _tiles_down_n16: &[[u32; 4]],
        _tiles_down_n64: &[[u32; 4]],
        _assign_tok: &[u32],
        _assign_exp: &[u32],
        _slot_assign: &[u32],
        _slot_weight: &[f32],
        _shared_gates_gpu: &[f32],
        _d_dst_slot: usize,
    ) -> Result<Option<bool>> {
        Ok(None)
    }

    fn read_gpu_residual_token(
        &self,
        _h_slot: usize,
        _d_slot: usize,
        _add_delta: bool,
        _token_idx: usize,
        _n_embd: usize,
        _out: &mut [f32],
    ) -> Result<()> {
        anyhow::bail!("gpu residual not supported")
    }

    fn read_gpu_residual_all(
        &self,
        _h_slot: usize,
        _d_slot: usize,
        _add_delta: bool,
        _tokens: usize,
        _n_embd: usize,
        _hidden_out: &mut [f32],
    ) -> Result<()> {
        anyhow::bail!("gpu residual not supported")
    }

    fn read_gpu_residual_range(
        &self,
        _h_slot: usize,
        _d_slot: usize,
        _add_delta: bool,
        _start_tok: usize,
        _count: usize,
        _n_embd: usize,
        _hidden_out: &mut [f32],
    ) -> Result<()> {
        anyhow::bail!("gpu residual not supported")
    }
}
