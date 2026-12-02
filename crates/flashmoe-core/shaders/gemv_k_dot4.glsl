// Shared multi-token dotPacked4x8EXT dot-product helper over quantized weights W_ARR (32 threads/row).
// Expects XQ buffer named `uint xq[]` (K-major SoA Q8_1), MAX_K, QTYPE macros, and:
//   W_ARR, U16_FN_NAME, U32_FN_NAME, DOT_K_FN_NAME

#if QTYPE == QTYPE_IQ4_XS
#ifndef GEMV_K_IQ4NL_DEFINED
#define GEMV_K_IQ4NL_DEFINED
uint iq4nl_byte(uint n) {
    uint w01 = ((n & 4u) == 0u) ? 0xBFAD9881u : 0xF6EADDCFu;
    uint w23 = ((n & 4u) == 0u) ? 0x26190D01u : 0x71594535u;
    return (((n & 8u) == 0u) ? w01 : w23) >> ((n & 3u) * 8u);
}
int pack4_iq4_lo(uint qs) {
    return int((iq4nl_byte(qs & 0x0Fu) & 0xFFu)
             | ((iq4nl_byte((qs >> 8u) & 0x0Fu) & 0xFFu) << 8u)
             | ((iq4nl_byte((qs >> 16u) & 0x0Fu) & 0xFFu) << 16u)
             | ((iq4nl_byte((qs >> 24u) & 0x0Fu) & 0xFFu) << 24u));
}
int pack4_iq4_hi(uint qs) {
    return int((iq4nl_byte((qs >> 4u) & 0x0Fu) & 0xFFu)
             | ((iq4nl_byte((qs >> 12u) & 0x0Fu) & 0xFFu) << 8u)
             | ((iq4nl_byte((qs >> 20u) & 0x0Fu) & 0xFFu) << 16u)
             | ((iq4nl_byte((qs >> 28u) & 0x0Fu) & 0xFFu) << 24u));
}
#endif
#endif

uint U16_FN_NAME(uint hw) {
    uint word = W_ARR[hw >> 1u];
    return (hw & 1u) == 0u ? (word & 0xFFFFu) : (word >> 16u);
}

uint U32_FN_NAME(uint hw) {
    uint idx = hw >> 1u;
    return (hw & 1u) == 0u ? W_ARR[idx] : ((W_ARR[idx] >> 16u) | (W_ARR[idx + 1u] << 16u));
}

void DOT_K_FN_NAME(
    uint row,
    uint cols,
    uint lane,
    uint n_tok,
    uint x_slots[MAX_K],
    uint x_stride,
    inout float acc[MAX_K]
) {
    uint x_blocks = cols >> 5u;
    uint ds_base = x_blocks * x_stride * 8u;

#if QTYPE == QTYPE_Q4_0
    uint blocks = x_blocks;
    uint sub_blk = lane >> 2u;
    uint q4 = lane & 3u;
    uint leader = lane & ~3u;
    for (uint b0 = 0u; b0 < blocks; b0 += 8u) {
        uint blk = b0 + sub_blk;
        if (blk < blocks) {
            uint base_hw = (row * blocks + blk) * 9u;
            uint db = (q4 == 0u) ? U16_FN_NAME(base_hw) : 0u;
            float d = unpackHalf2x16(subgroupShuffle(db, leader)).x;
            uint q = U32_FN_NAME(base_hw + 1u + q4 * 2u);
            int wq_lo = int(q & 0x0F0F0F0Fu);
            int wq_hi = int((q >> 4u) & 0x0F0F0F0Fu);
            uint q_base_lo = (blk * 2u + 0u) * x_stride * 4u + q4;
            uint q_base_hi = (blk * 2u + 1u) * x_stride * 4u + q4;
            uint ds_blk_base = ds_base + blk * x_stride * 2u;
            for (uint t = 0u; t < n_tok; ++t) {
                uint s = x_slots[t];
                float dx = uintBitsToFloat(xq[ds_blk_base + s * 2u + 0u]);
                float sx = uintBitsToFloat(xq[ds_blk_base + s * 2u + 1u]);
                float dot_sum = float(
                    dotPacked4x8EXT(wq_lo, int(xq[q_base_lo + s * 4u]))
                    + dotPacked4x8EXT(wq_hi, int(xq[q_base_hi + s * 4u]))
                );
                float bias = (q4 == 0u) ? (8.0 * d * sx) : 0.0;
                acc[t] += d * dx * dot_sum - bias;
            }
        }
    }
#elif QTYPE == QTYPE_Q8_0
    uint blocks = x_blocks;
    uint sub_blk = lane >> 3u;
    uint in_blk = lane & 7u;
    uint leader = lane & ~7u;
    uint half_b = in_blk >> 2u;
    uint lane4 = in_blk & 3u;
    for (uint b0 = 0u; b0 < blocks; b0 += 4u) {
        uint blk = b0 + sub_blk;
        if (blk < blocks) {
            uint base_hw = (row * blocks + blk) * 17u;
            uint db = (in_blk == 0u) ? U16_FN_NAME(base_hw) : 0u;
            float d = unpackHalf2x16(subgroupShuffle(db, leader)).x;
            int qw = int(U32_FN_NAME(base_hw + 1u + in_blk * 2u));
            uint q_base = (blk * 2u + half_b) * x_stride * 4u + lane4;
            uint ds_blk_base = ds_base + blk * x_stride * 2u;
            for (uint t = 0u; t < n_tok; ++t) {
                uint s = x_slots[t];
                int xq_v = int(xq[q_base + s * 4u]);
                float dx = uintBitsToFloat(xq[ds_blk_base + s * 2u]);
                acc[t] += d * dx * float(dotPacked4x8EXT(qw, xq_v));
            }
        }
    }
#elif QTYPE == QTYPE_Q3_K
    uint blocks = cols >> 8u;
    uint chunk = lane >> 4u;
    uint j_pair = (lane >> 3u) & 1u;
    uint q4 = lane & 7u;
    uint hpart = q4 >> 2u;
    uint j_a = j_pair * 2u;
    uint j_b = j_a + 1u;
    uint g_a = chunk * 8u + j_a * 2u + hpart;
    uint g_b = chunk * 8u + j_b * 2u + hpart;
    uint m_a = chunk * 4u + j_a;
    uint m_b = chunk * 4u + j_b;
    uint sh_a = j_a * 2u;
    uint sh_b = j_b * 2u;
    uint blk_a = chunk * 4u + j_a;
    uint blk_b = chunk * 4u + j_b;
    uint lane4 = q4 & 3u;
    if ((blocks & 1u) == 0u) {
        uint pair_cnt = blocks >> 1u;
        for (uint pair = 0u; pair < pair_cnt; ++pair) {
            uint base_u = (row * pair_cnt + pair) * 55u;
            uint w_lo = (lane < 28u) ? W_ARR[base_u + lane] : 0u;
            uint w_hi = (lane < 28u) ? W_ARR[base_u + 27u + lane] : 0u;
            uint w_hi_next = subgroupShuffle(w_hi, (lane + 1u) & 31u);
            uint w1 = (w_hi >> 16u) | (w_hi_next << 16u);
            uint d0_hw = subgroupShuffle(w_lo, 27u) & 0xFFFFu;
            uint d1_hw = subgroupShuffle(w_hi, 27u) >> 16u;

            {
                uint a0 = subgroupShuffle(w_lo, 24u);
                uint a1 = subgroupShuffle(w_lo, 25u);
                uint a2 = subgroupShuffle(w_lo, 26u);
                float d = unpackHalf2x16(d0_hw).x;
                uint tmp = a2;
                a2 = ((a0 >> 4u) & 0x0f0f0f0fu) | (((tmp >> 4u) & 0x03030303u) << 4u);
                uint a3 = ((a1 >> 4u) & 0x0f0f0f0fu) | (((tmp >> 6u) & 0x03030303u) << 4u);
                a0 = (a0 & 0x0f0f0f0fu) | ((tmp & 0x03030303u) << 4u);
                a1 = (a1 & 0x0f0f0f0fu) | (((tmp >> 2u) & 0x03030303u) << 4u);
                uint wa = g_a < 4u ? a0 : g_a < 8u ? a1 : g_a < 12u ? a2 : a3;
                uint wb = g_b < 4u ? a0 : g_b < 8u ? a1 : g_b < 12u ? a2 : a3;
                float sc_a = d * (float((wa >> ((g_a & 3u) * 8u)) & 0x3Fu) - 32.0);
                float sc_b = d * (float((wb >> ((g_b & 3u) * 8u)) & 0x3Fu) - 32.0);
                uint qs_u = subgroupShuffle(w_lo, 8u + chunk * 8u + q4);
                uint hm_u = subgroupShuffle(w_lo, q4);
                int wq_a = int(((qs_u >> sh_a) & 0x03030303u) + ((~(hm_u >> m_a)) & 0x01010101u) * 0xFCu);
                int wq_b = int(((qs_u >> sh_b) & 0x03030303u) + ((~(hm_u >> m_b)) & 0x01010101u) * 0xFCu);
                uint ga = (pair * 2u) * 8u + blk_a;
                uint gb = (pair * 2u) * 8u + blk_b;
                uint q_base_a = (ga * 2u + hpart) * x_stride * 4u + lane4;
                uint q_base_b = (gb * 2u + hpart) * x_stride * 4u + lane4;
                uint ds_a = ds_base + ga * x_stride * 2u;
                uint ds_b = ds_base + gb * x_stride * 2u;
                for (uint t = 0u; t < n_tok; ++t) {
                    uint s = x_slots[t];
                    float dx_a = uintBitsToFloat(xq[ds_a + s * 2u]);
                    float dx_b = uintBitsToFloat(xq[ds_b + s * 2u]);
                    float da = float(dotPacked4x8EXT(wq_a, int(xq[q_base_a + s * 4u]))) * dx_a;
                    float db = float(dotPacked4x8EXT(wq_b, int(xq[q_base_b + s * 4u]))) * dx_b;
                    acc[t] += sc_a * da + sc_b * db;
                }
            }
            {
                uint a0 = subgroupShuffle(w1, 24u);
                uint a1 = subgroupShuffle(w1, 25u);
                uint a2 = subgroupShuffle(w1, 26u);
                float d = unpackHalf2x16(d1_hw).x;
                uint tmp = a2;
                a2 = ((a0 >> 4u) & 0x0f0f0f0fu) | (((tmp >> 4u) & 0x03030303u) << 4u);
                uint a3 = ((a1 >> 4u) & 0x0f0f0f0fu) | (((tmp >> 6u) & 0x03030303u) << 4u);
                a0 = (a0 & 0x0f0f0f0fu) | ((tmp & 0x03030303u) << 4u);
                a1 = (a1 & 0x0f0f0f0fu) | (((tmp >> 2u) & 0x03030303u) << 4u);
                uint wa = g_a < 4u ? a0 : g_a < 8u ? a1 : g_a < 12u ? a2 : a3;
                uint wb = g_b < 4u ? a0 : g_b < 8u ? a1 : g_b < 12u ? a2 : a3;
                float sc_a = d * (float((wa >> ((g_a & 3u) * 8u)) & 0x3Fu) - 32.0);
                float sc_b = d * (float((wb >> ((g_b & 3u) * 8u)) & 0x3Fu) - 32.0);
                uint qs_u = subgroupShuffle(w1, 8u + chunk * 8u + q4);
                uint hm_u = subgroupShuffle(w1, q4);
                int wq_a = int(((qs_u >> sh_a) & 0x03030303u) + ((~(hm_u >> m_a)) & 0x01010101u) * 0xFCu);
                int wq_b = int(((qs_u >> sh_b) & 0x03030303u) + ((~(hm_u >> m_b)) & 0x01010101u) * 0xFCu);
                uint ga = (pair * 2u + 1u) * 8u + blk_a;
                uint gb = (pair * 2u + 1u) * 8u + blk_b;
                uint q_base_a = (ga * 2u + hpart) * x_stride * 4u + lane4;
                uint q_base_b = (gb * 2u + hpart) * x_stride * 4u + lane4;
                uint ds_a = ds_base + ga * x_stride * 2u;
                uint ds_b = ds_base + gb * x_stride * 2u;
                for (uint t = 0u; t < n_tok; ++t) {
                    uint s = x_slots[t];
                    float dx_a = uintBitsToFloat(xq[ds_a + s * 2u]);
                    float dx_b = uintBitsToFloat(xq[ds_b + s * 2u]);
                    float da = float(dotPacked4x8EXT(wq_a, int(xq[q_base_a + s * 4u]))) * dx_a;
                    float db = float(dotPacked4x8EXT(wq_b, int(xq[q_base_b + s * 4u]))) * dx_b;
                    acc[t] += sc_a * da + sc_b * db;
                }
            }
        }
    } else {
        uint qs_src = lane & ~8u;
        for (uint block = 0u; block < blocks; ++block) {
            uint base_hw = (row * blocks + block) * 55u;
            uint s_my = (lane < 3u) ? U32_FN_NAME(base_hw + 48u + lane * 2u)
                                    : ((lane == 3u) ? U16_FN_NAME(base_hw + 54u) : 0u);
            uint qs_my = (j_pair == 0u) ? U32_FN_NAME(base_hw + 16u + chunk * 16u + q4 * 2u) : 0u;
            uint hm_my = (lane < 8u) ? U32_FN_NAME(base_hw + q4 * 2u) : 0u;
            uint a0 = subgroupShuffle(s_my, 0u);
            uint a1 = subgroupShuffle(s_my, 1u);
            uint a2 = subgroupShuffle(s_my, 2u);
            float d = unpackHalf2x16(subgroupShuffle(s_my, 3u)).x;
            uint tmp = a2;
            a2 = ((a0 >> 4u) & 0x0f0f0f0fu) | (((tmp >> 4u) & 0x03030303u) << 4u);
            uint a3 = ((a1 >> 4u) & 0x0f0f0f0fu) | (((tmp >> 6u) & 0x03030303u) << 4u);
            a0 = (a0 & 0x0f0f0f0fu) | ((tmp & 0x03030303u) << 4u);
            a1 = (a1 & 0x0f0f0f0fu) | (((tmp >> 2u) & 0x03030303u) << 4u);
            uint wa = g_a < 4u ? a0 : g_a < 8u ? a1 : g_a < 12u ? a2 : a3;
            uint wb = g_b < 4u ? a0 : g_b < 8u ? a1 : g_b < 12u ? a2 : a3;
            float sc_a = d * (float((wa >> ((g_a & 3u) * 8u)) & 0x3Fu) - 32.0);
            float sc_b = d * (float((wb >> ((g_b & 3u) * 8u)) & 0x3Fu) - 32.0);
            uint qs_u = subgroupShuffle(qs_my, qs_src);
            uint hm_u = subgroupShuffle(hm_my, q4);
            int wq_a = int(((qs_u >> sh_a) & 0x03030303u) + ((~(hm_u >> m_a)) & 0x01010101u) * 0xFCu);
            int wq_b = int(((qs_u >> sh_b) & 0x03030303u) + ((~(hm_u >> m_b)) & 0x01010101u) * 0xFCu);
            uint ga = block * 8u + blk_a;
            uint gb = block * 8u + blk_b;
            uint q_base_a = (ga * 2u + hpart) * x_stride * 4u + lane4;
            uint q_base_b = (gb * 2u + hpart) * x_stride * 4u + lane4;
            uint ds_a = ds_base + ga * x_stride * 2u;
            uint ds_b = ds_base + gb * x_stride * 2u;
            for (uint t = 0u; t < n_tok; ++t) {
                uint s = x_slots[t];
                float dx_a = uintBitsToFloat(xq[ds_a + s * 2u]);
                float dx_b = uintBitsToFloat(xq[ds_b + s * 2u]);
                float da = float(dotPacked4x8EXT(wq_a, int(xq[q_base_a + s * 4u]))) * dx_a;
                float db = float(dotPacked4x8EXT(wq_b, int(xq[q_base_b + s * 4u]))) * dx_b;
                acc[t] += sc_a * da + sc_b * db;
            }
        }
    }
#elif QTYPE == QTYPE_Q4_K
    uint blocks = cols >> 8u;
    uint pair = lane >> 3u;
    uint in_pair = lane & 7u;
    uint sub_lo = pair * 2u;
    uint sub_hi = sub_lo + 1u;
    uint half_b = in_pair >> 2u;
    uint lane4 = in_pair & 3u;
    for (uint block = 0u; block < blocks; ++block) {
        uint base_u = (row * blocks + block) * 36u;
        uint hdr_w = (lane < 4u) ? W_ARR[base_u + lane] : 0u;
        uint hdr = subgroupShuffle(hdr_w, 0u);
        uint s0  = subgroupShuffle(hdr_w, 1u);
        uint s1  = subgroupShuffle(hdr_w, 2u);
        uint s2  = subgroupShuffle(hdr_w, 3u);
        float d = unpackHalf2x16(hdr & 0xFFFFu).x;
        float dmin = unpackHalf2x16(hdr >> 16u).x;

        uint sc_lo, mn_lo, sc_hi, mn_hi;
        if (pair < 2u) {
            sc_lo = (s0 >> (sub_lo * 8u)) & 0x3Fu;
            mn_lo = (s1 >> (sub_lo * 8u)) & 0x3Fu;
            sc_hi = (s0 >> (sub_hi * 8u)) & 0x3Fu;
            mn_hi = (s1 >> (sub_hi * 8u)) & 0x3Fu;
        } else {
            uint k0 = sub_lo - 4u;
            uint k1 = sub_hi - 4u;
            uint b8_0 = (s2 >> (k0 * 8u)) & 0xFFu;
            uint b0_0 = (s0 >> (k0 * 8u)) & 0xFFu;
            uint b4_0 = (s1 >> (k0 * 8u)) & 0xFFu;
            sc_lo = (b8_0 & 0x0Fu) | ((b0_0 >> 6u) << 4u);
            mn_lo = (b8_0 >> 4u) | ((b4_0 >> 6u) << 4u);
            uint b8_1 = (s2 >> (k1 * 8u)) & 0xFFu;
            uint b0_1 = (s0 >> (k1 * 8u)) & 0xFFu;
            uint b4_1 = (s1 >> (k1 * 8u)) & 0xFFu;
            sc_hi = (b8_1 & 0x0Fu) | ((b0_1 >> 6u) << 4u);
            mn_hi = (b8_1 >> 4u) | ((b4_1 >> 6u) << 4u);
        }

        uint q = W_ARR[base_u + 4u + lane];
        int wq_lo = int(q & 0x0F0F0F0Fu);
        int wq_hi = int((q >> 4u) & 0x0F0F0F0Fu);
        float ds_lo = d * float(sc_lo);
        float ds_hi = d * float(sc_hi);
        float dm_lo = (in_pair == 0u) ? (dmin * float(mn_lo)) : 0.0;
        float dm_hi = (in_pair == 0u) ? (dmin * float(mn_hi)) : 0.0;
        uint g_lo = block * 8u + sub_lo;
        uint g_hi = block * 8u + sub_hi;
        uint q_base_lo = (g_lo * 2u + half_b) * x_stride * 4u + lane4;
        uint q_base_hi = (g_hi * 2u + half_b) * x_stride * 4u + lane4;
        uint ds_lo_off = ds_base + g_lo * x_stride * 2u;
        uint ds_hi_off = ds_base + g_hi * x_stride * 2u;
        for (uint t = 0u; t < n_tok; ++t) {
            uint s = x_slots[t];
            float dx_lo = uintBitsToFloat(xq[ds_lo_off + s * 2u + 0u]);
            float sx_lo = uintBitsToFloat(xq[ds_lo_off + s * 2u + 1u]);
            float dx_hi = uintBitsToFloat(xq[ds_hi_off + s * 2u + 0u]);
            float sx_hi = uintBitsToFloat(xq[ds_hi_off + s * 2u + 1u]);
            float p_lo = float(dotPacked4x8EXT(wq_lo, int(xq[q_base_lo + s * 4u]))) * dx_lo;
            float p_hi = float(dotPacked4x8EXT(wq_hi, int(xq[q_base_hi + s * 4u]))) * dx_hi;
            acc[t] += ds_lo * p_lo + ds_hi * p_hi - dm_lo * sx_lo - dm_hi * sx_hi;
        }
    }
#elif QTYPE == QTYPE_Q5_K
    uint blocks = cols >> 8u;
    uint pair = lane >> 3u;
    uint in_pair = lane & 7u;
    uint sub_lo = pair * 2u;
    uint sub_hi = sub_lo + 1u;
    uint half_b = in_pair >> 2u;
    uint lane4 = in_pair & 3u;
    for (uint block = 0u; block < blocks; ++block) {
        uint base_u = (row * blocks + block) * 44u;
        uint hdr_w = (lane < 4u) ? W_ARR[base_u + lane] : 0u;
        uint hdr = subgroupShuffle(hdr_w, 0u);
        uint s0  = subgroupShuffle(hdr_w, 1u);
        uint s1  = subgroupShuffle(hdr_w, 2u);
        uint s2  = subgroupShuffle(hdr_w, 3u);
        float d = unpackHalf2x16(hdr & 0xFFFFu).x;
        float dmin = unpackHalf2x16(hdr >> 16u).x;

        uint sc_lo, mn_lo, sc_hi, mn_hi;
        if (pair < 2u) {
            sc_lo = (s0 >> (sub_lo * 8u)) & 0x3Fu;
            mn_lo = (s1 >> (sub_lo * 8u)) & 0x3Fu;
            sc_hi = (s0 >> (sub_hi * 8u)) & 0x3Fu;
            mn_hi = (s1 >> (sub_hi * 8u)) & 0x3Fu;
        } else {
            uint k0 = sub_lo - 4u;
            uint k1 = sub_hi - 4u;
            uint b8_0 = (s2 >> (k0 * 8u)) & 0xFFu;
            uint b0_0 = (s0 >> (k0 * 8u)) & 0xFFu;
            uint b4_0 = (s1 >> (k0 * 8u)) & 0xFFu;
            sc_lo = (b8_0 & 0x0Fu) | ((b0_0 >> 6u) << 4u);
            mn_lo = (b8_0 >> 4u) | ((b4_0 >> 6u) << 4u);
            uint b8_1 = (s2 >> (k1 * 8u)) & 0xFFu;
            uint b0_1 = (s0 >> (k1 * 8u)) & 0xFFu;
            uint b4_1 = (s1 >> (k1 * 8u)) & 0xFFu;
            sc_hi = (b8_1 & 0x0Fu) | ((b0_1 >> 6u) << 4u);
            mn_hi = (b8_1 >> 4u) | ((b4_1 >> 6u) << 4u);
        }

        uint qh_u = (lane < 8u) ? W_ARR[base_u + 4u + lane] : 0u;
        uint qh = subgroupShuffle(qh_u, in_pair);
        uint ql = W_ARR[base_u + 12u + lane];
        int wq_lo = int((ql & 0x0F0F0F0Fu) | (((qh >> sub_lo) & 0x01010101u) << 4u));
        int wq_hi = int(((ql >> 4u) & 0x0F0F0F0Fu) | (((qh >> sub_hi) & 0x01010101u) << 4u));
        float ds_lo = d * float(sc_lo);
        float ds_hi = d * float(sc_hi);
        float dm_lo = (in_pair == 0u) ? (dmin * float(mn_lo)) : 0.0;
        float dm_hi = (in_pair == 0u) ? (dmin * float(mn_hi)) : 0.0;
        uint g_lo = block * 8u + sub_lo;
        uint g_hi = block * 8u + sub_hi;
        uint q_base_lo = (g_lo * 2u + half_b) * x_stride * 4u + lane4;
        uint q_base_hi = (g_hi * 2u + half_b) * x_stride * 4u + lane4;
        uint ds_lo_off = ds_base + g_lo * x_stride * 2u;
        uint ds_hi_off = ds_base + g_hi * x_stride * 2u;
        for (uint t = 0u; t < n_tok; ++t) {
            uint s = x_slots[t];
            float dx_lo = uintBitsToFloat(xq[ds_lo_off + s * 2u + 0u]);
            float sx_lo = uintBitsToFloat(xq[ds_lo_off + s * 2u + 1u]);
            float dx_hi = uintBitsToFloat(xq[ds_hi_off + s * 2u + 0u]);
            float sx_hi = uintBitsToFloat(xq[ds_hi_off + s * 2u + 1u]);
            float p_lo = float(dotPacked4x8EXT(wq_lo, int(xq[q_base_lo + s * 4u]))) * dx_lo;
            float p_hi = float(dotPacked4x8EXT(wq_hi, int(xq[q_base_hi + s * 4u]))) * dx_hi;
            acc[t] += ds_lo * p_lo + ds_hi * p_hi - dm_lo * sx_lo - dm_hi * sx_hi;
        }
    }
#elif QTYPE == QTYPE_Q6_K
    uint blocks = cols >> 8u;
    uint n = lane >> 4u;
    uint gpair = (lane >> 3u) & 1u;
    uint q4 = lane & 7u;
    uint is = q4 >> 2u;
    uint sh_lo = gpair * 2u;
    uint sh_hi = 4u + gpair * 2u;
    uint sc_sh = (gpair * 2u + is) * 8u;
    uint qh_src = lane & ~8u;
    uint blk_lo = n * 4u + gpair;
    uint blk_hi = n * 4u + gpair + 2u;
    uint lane4 = q4 & 3u;
    for (uint block = 0u; block < blocks; ++block) {
        uint base_hw = (row * blocks + block) * 105u;
        uint sc_d_my = (lane < 4u) ? U32_FN_NAME(base_hw + 96u + lane * 2u)
                                   : ((lane == 4u) ? U16_FN_NAME(base_hw + 104u) : 0u);
        int sc_w_lo = int(subgroupShuffle(sc_d_my, n * 2u));
        int sc_w_hi = int(subgroupShuffle(sc_d_my, n * 2u + 1u));
        float d = unpackHalf2x16(subgroupShuffle(sc_d_my, 4u)).x;
        float s_lo = d * float(bitfieldExtract(sc_w_lo, int(sc_sh), 8));
        float s_hi = d * float(bitfieldExtract(sc_w_hi, int(sc_sh), 8));

        uint ql = U32_FN_NAME(base_hw + n * 32u + gpair * 16u + q4 * 2u);
        uint qh_my = (gpair == 0u) ? U32_FN_NAME(base_hw + 64u + n * 16u + q4 * 2u) : 0u;
        uint qh = subgroupShuffle(qh_my, qh_src);

        uint u_lo = (ql & 0x0F0F0F0Fu) | (((qh >> sh_lo) & 0x03030303u) << 4u);
        uint b_lo = ((~u_lo) & 0x20202020u) >> 5u;
        int wq_lo = int((u_lo & 0x1F1F1F1Fu) | (b_lo * 0xE0u));

        uint u_hi = ((ql >> 4u) & 0x0F0F0F0Fu) | (((qh >> sh_hi) & 0x03030303u) << 4u);
        uint b_hi = ((~u_hi) & 0x20202020u) >> 5u;
        int wq_hi = int((u_hi & 0x1F1F1F1Fu) | (b_hi * 0xE0u));

        uint g_lo = block * 8u + blk_lo;
        uint g_hi = block * 8u + blk_hi;
        uint q_base_lo = (g_lo * 2u + is) * x_stride * 4u + lane4;
        uint q_base_hi = (g_hi * 2u + is) * x_stride * 4u + lane4;
        uint ds_lo_off = ds_base + g_lo * x_stride * 2u;
        uint ds_hi_off = ds_base + g_hi * x_stride * 2u;
        for (uint t = 0u; t < n_tok; ++t) {
            uint s = x_slots[t];
            float dx_lo = uintBitsToFloat(xq[ds_lo_off + s * 2u]);
            float dx_hi = uintBitsToFloat(xq[ds_hi_off + s * 2u]);
            float p_lo = float(dotPacked4x8EXT(wq_lo, int(xq[q_base_lo + s * 4u]))) * dx_lo;
            float p_hi = float(dotPacked4x8EXT(wq_hi, int(xq[q_base_hi + s * 4u]))) * dx_hi;
            acc[t] += s_lo * p_lo + s_hi * p_hi;
        }
    }
#elif QTYPE == QTYPE_IQ4_XS
    uint blocks = cols >> 8u;
    uint sub = lane >> 2u;
    uint in_sub = lane & 3u;
    for (uint block = 0u; block < blocks; ++block) {
        uint base_u = (row * blocks + block) * 34u;
        uint hdr_my = (lane < 2u) ? W_ARR[base_u + lane] : 0u;
        uint h0 = subgroupShuffle(hdr_my, 0u);
        uint h1 = subgroupShuffle(hdr_my, 1u);
        float d = unpackHalf2x16(h0 & 0xFFFFu).x;
        uint sh = h0 >> 16u;
        uint sl = (h1 >> ((sub >> 1u) * 8u)) & 0xFFu;
        uint ls = ((sl >> (4u * (sub & 1u))) & 0x0Fu) | (((sh >> (2u * sub)) & 0x03u) << 4u);
        float dl = d * (float(ls) - 32.0);

        uint qs = W_ARR[base_u + 2u + lane];
        int wq_lo = pack4_iq4_lo(qs);
        int wq_hi = pack4_iq4_hi(qs);
        uint g_blk = block * 8u + sub;
        uint q_base_lo = (g_blk * 2u + 0u) * x_stride * 4u + in_sub;
        uint q_base_hi = (g_blk * 2u + 1u) * x_stride * 4u + in_sub;
        uint ds_off = ds_base + g_blk * x_stride * 2u;
        for (uint t = 0u; t < n_tok; ++t) {
            uint s = x_slots[t];
            float dx = uintBitsToFloat(xq[ds_off + s * 2u]);
            int p = dotPacked4x8EXT(wq_lo, int(xq[q_base_lo + s * 4u]))
                  + dotPacked4x8EXT(wq_hi, int(xq[q_base_hi + s * 4u]));
            acc[t] += dl * dx * float(p);
        }
    }
#endif
}

#ifdef DOT_K2_FN_NAME
void DOT_K2_FN_NAME(
    uint r0,
    bool has_r1,
    uint cols,
    uint lane,
    uint n_tok,
    uint x_slots[MAX_K],
    uint x_stride,
    inout float acc0[MAX_K],
    inout float acc1[MAX_K]
) {
    uint r1 = r0 + 1u;
    uint x_blocks = cols >> 5u;
    uint ds_base = x_blocks * x_stride * 8u;

#if QTYPE == QTYPE_Q4_0
    uint blocks = x_blocks;
    uint sub_blk = lane >> 2u;
    uint q4 = lane & 3u;
    uint leader = lane & ~3u;
    for (uint b0 = 0u; b0 < blocks; b0 += 8u) {
        uint blk = b0 + sub_blk;
        if (blk < blocks) {
            uint base_hw0 = (r0 * blocks + blk) * 9u;
            uint db0 = (q4 == 0u) ? U16_FN_NAME(base_hw0) : 0u;
            float d0 = unpackHalf2x16(subgroupShuffle(db0, leader)).x;
            uint q0 = U32_FN_NAME(base_hw0 + 1u + q4 * 2u);
            int wq_lo0 = int(q0 & 0x0F0F0F0Fu);
            int wq_hi0 = int((q0 >> 4u) & 0x0F0F0F0Fu);

            uint base_hw1 = (r1 * blocks + blk) * 9u;
            uint db1 = (has_r1 && q4 == 0u) ? U16_FN_NAME(base_hw1) : 0u;
            float d1 = unpackHalf2x16(subgroupShuffle(db1, leader)).x;
            uint q1 = has_r1 ? U32_FN_NAME(base_hw1 + 1u + q4 * 2u) : 0u;
            int wq_lo1 = int(q1 & 0x0F0F0F0Fu);
            int wq_hi1 = int((q1 >> 4u) & 0x0F0F0F0Fu);

            uint q_base_lo = (blk * 2u + 0u) * x_stride * 4u + q4;
            uint q_base_hi = (blk * 2u + 1u) * x_stride * 4u + q4;
            uint ds_blk_base = ds_base + blk * x_stride * 2u;
            for (uint t = 0u; t < n_tok; ++t) {
                uint s = x_slots[t];
                float dx = uintBitsToFloat(xq[ds_blk_base + s * 2u + 0u]);
                float sx = uintBitsToFloat(xq[ds_blk_base + s * 2u + 1u]);
                int xq_lo = int(xq[q_base_lo + s * 4u]);
                int xq_hi = int(xq[q_base_hi + s * 4u]);
                float dot0 = float(dotPacked4x8EXT(wq_lo0, xq_lo) + dotPacked4x8EXT(wq_hi0, xq_hi));
                float bias0 = (q4 == 0u) ? (8.0 * d0 * sx) : 0.0;
                acc0[t] += d0 * dx * dot0 - bias0;
                if (has_r1) {
                    float dot1 = float(dotPacked4x8EXT(wq_lo1, xq_lo) + dotPacked4x8EXT(wq_hi1, xq_hi));
                    float bias1 = (q4 == 0u) ? (8.0 * d1 * sx) : 0.0;
                    acc1[t] += d1 * dx * dot1 - bias1;
                }
            }
        }
    }
#elif QTYPE == QTYPE_Q8_0
    uint blocks = x_blocks;
    uint sub_blk = lane >> 3u;
    uint in_blk = lane & 7u;
    uint leader = lane & ~7u;
    uint half_b = in_blk >> 2u;
    uint lane4 = in_blk & 3u;
    for (uint b0 = 0u; b0 < blocks; b0 += 4u) {
        uint blk = b0 + sub_blk;
        if (blk < blocks) {
            uint base_hw0 = (r0 * blocks + blk) * 17u;
            uint db0 = (in_blk == 0u) ? U16_FN_NAME(base_hw0) : 0u;
            float d0 = unpackHalf2x16(subgroupShuffle(db0, leader)).x;
            int qw0 = int(U32_FN_NAME(base_hw0 + 1u + in_blk * 2u));

            uint base_hw1 = (r1 * blocks + blk) * 17u;
            uint db1 = (has_r1 && in_blk == 0u) ? U16_FN_NAME(base_hw1) : 0u;
            float d1 = unpackHalf2x16(subgroupShuffle(db1, leader)).x;
            int qw1 = has_r1 ? int(U32_FN_NAME(base_hw1 + 1u + in_blk * 2u)) : 0;

            uint q_base = (blk * 2u + half_b) * x_stride * 4u + lane4;
            uint ds_blk_base = ds_base + blk * x_stride * 2u;
            for (uint t = 0u; t < n_tok; ++t) {
                uint s = x_slots[t];
                int xq_v = int(xq[q_base + s * 4u]);
                float dx = uintBitsToFloat(xq[ds_blk_base + s * 2u]);
                acc0[t] += d0 * dx * float(dotPacked4x8EXT(qw0, xq_v));
                if (has_r1) {
                    acc1[t] += d1 * dx * float(dotPacked4x8EXT(qw1, xq_v));
                }
            }
        }
    }
#elif QTYPE == QTYPE_Q3_K
    uint blocks = cols >> 8u;
    uint chunk = lane >> 4u;
    uint j_pair = (lane >> 3u) & 1u;
    uint q4 = lane & 7u;
    uint hpart = q4 >> 2u;
    uint j_a = j_pair * 2u;
    uint j_b = j_a + 1u;
    uint g_a = chunk * 8u + j_a * 2u + hpart;
    uint g_b = chunk * 8u + j_b * 2u + hpart;
    uint m_a = chunk * 4u + j_a;
    uint m_b = chunk * 4u + j_b;
    uint sh_a = j_a * 2u;
    uint sh_b = j_b * 2u;
    uint blk_a = chunk * 4u + j_a;
    uint blk_b = chunk * 4u + j_b;
    uint lane4 = q4 & 3u;
    if ((blocks & 1u) == 0u) {
        uint pair_cnt = blocks >> 1u;
        for (uint pair = 0u; pair < pair_cnt; ++pair) {
            uint base_u0 = (r0 * pair_cnt + pair) * 55u;
            uint base_u1 = (r1 * pair_cnt + pair) * 55u;

            {
                uint w_lo0 = (lane < 28u) ? W_ARR[base_u0 + lane] : 0u;
                uint d0_hw0 = subgroupShuffle(w_lo0, 27u) & 0xFFFFu;
                uint a0_0 = subgroupShuffle(w_lo0, 24u);
                uint a1_0 = subgroupShuffle(w_lo0, 25u);
                uint a2_0 = subgroupShuffle(w_lo0, 26u);
                float d0 = unpackHalf2x16(d0_hw0).x;
                uint tmp0 = a2_0;
                a2_0 = ((a0_0 >> 4u) & 0x0f0f0f0fu) | (((tmp0 >> 4u) & 0x03030303u) << 4u);
                uint a3_0 = ((a1_0 >> 4u) & 0x0f0f0f0fu) | (((tmp0 >> 6u) & 0x03030303u) << 4u);
                a0_0 = (a0_0 & 0x0f0f0f0fu) | ((tmp0 & 0x03030303u) << 4u);
                a1_0 = (a1_0 & 0x0f0f0f0fu) | (((tmp0 >> 2u) & 0x03030303u) << 4u);
                uint wa0 = g_a < 4u ? a0_0 : g_a < 8u ? a1_0 : g_a < 12u ? a2_0 : a3_0;
                uint wb0 = g_b < 4u ? a0_0 : g_b < 8u ? a1_0 : g_b < 12u ? a2_0 : a3_0;
                float sc_a0 = d0 * (float((wa0 >> ((g_a & 3u) * 8u)) & 0x3Fu) - 32.0);
                float sc_b0 = d0 * (float((wb0 >> ((g_b & 3u) * 8u)) & 0x3Fu) - 32.0);
                uint qs_u0 = subgroupShuffle(w_lo0, 8u + chunk * 8u + q4);
                uint hm_u0 = subgroupShuffle(w_lo0, q4);
                int wq_a0 = int(((qs_u0 >> sh_a) & 0x03030303u) + ((~(hm_u0 >> m_a)) & 0x01010101u) * 0xFCu);
                int wq_b0 = int(((qs_u0 >> sh_b) & 0x03030303u) + ((~(hm_u0 >> m_b)) & 0x01010101u) * 0xFCu);

                uint w_lo1 = (has_r1 && lane < 28u) ? W_ARR[base_u1 + lane] : 0u;
                uint d0_hw1 = subgroupShuffle(w_lo1, 27u) & 0xFFFFu;
                uint a0_1 = subgroupShuffle(w_lo1, 24u);
                uint a1_1 = subgroupShuffle(w_lo1, 25u);
                uint a2_1 = subgroupShuffle(w_lo1, 26u);
                float d1 = unpackHalf2x16(d0_hw1).x;
                uint tmp1 = a2_1;
                a2_1 = ((a0_1 >> 4u) & 0x0f0f0f0fu) | (((tmp1 >> 4u) & 0x03030303u) << 4u);
                uint a3_1 = ((a1_1 >> 4u) & 0x0f0f0f0fu) | (((tmp1 >> 6u) & 0x03030303u) << 4u);
                a0_1 = (a0_1 & 0x0f0f0f0fu) | ((tmp1 & 0x03030303u) << 4u);
                a1_1 = (a1_1 & 0x0f0f0f0fu) | (((tmp1 >> 2u) & 0x03030303u) << 4u);
                uint wa1 = g_a < 4u ? a0_1 : g_a < 8u ? a1_1 : g_a < 12u ? a2_1 : a3_1;
                uint wb1 = g_b < 4u ? a0_1 : g_b < 8u ? a1_1 : g_b < 12u ? a2_1 : a3_1;
                float sc_a1 = d1 * (float((wa1 >> ((g_a & 3u) * 8u)) & 0x3Fu) - 32.0);
                float sc_b1 = d1 * (float((wb1 >> ((g_b & 3u) * 8u)) & 0x3Fu) - 32.0);
                uint qs_u1 = subgroupShuffle(w_lo1, 8u + chunk * 8u + q4);
                uint hm_u1 = subgroupShuffle(w_lo1, q4);
                int wq_a1 = int(((qs_u1 >> sh_a) & 0x03030303u) + ((~(hm_u1 >> m_a)) & 0x01010101u) * 0xFCu);
                int wq_b1 = int(((qs_u1 >> sh_b) & 0x03030303u) + ((~(hm_u1 >> m_b)) & 0x01010101u) * 0xFCu);

                uint ga = (pair * 2u) * 8u + blk_a;
                uint gb = (pair * 2u) * 8u + blk_b;
                uint q_base_a = (ga * 2u + hpart) * x_stride * 4u + lane4;
                uint q_base_b = (gb * 2u + hpart) * x_stride * 4u + lane4;
                uint ds_a = ds_base + ga * x_stride * 2u;
                uint ds_b = ds_base + gb * x_stride * 2u;
                for (uint t = 0u; t < n_tok; ++t) {
                    uint s = x_slots[t];
                    float dx_a = uintBitsToFloat(xq[ds_a + s * 2u]);
                    float dx_b = uintBitsToFloat(xq[ds_b + s * 2u]);
                    int xqa = int(xq[q_base_a + s * 4u]);
                    int xqb = int(xq[q_base_b + s * 4u]);
                    acc0[t] += sc_a0 * (float(dotPacked4x8EXT(wq_a0, xqa)) * dx_a)
                             + sc_b0 * (float(dotPacked4x8EXT(wq_b0, xqb)) * dx_b);
                    if (has_r1) {
                        acc1[t] += sc_a1 * (float(dotPacked4x8EXT(wq_a1, xqa)) * dx_a)
                                 + sc_b1 * (float(dotPacked4x8EXT(wq_b1, xqb)) * dx_b);
                    }
                }
            }
            {
                uint w_hi0 = (lane < 28u) ? W_ARR[base_u0 + 27u + lane] : 0u;
                uint w_hi0_next = subgroupShuffle(w_hi0, (lane + 1u) & 31u);
                uint w1_0 = (w_hi0 >> 16u) | (w_hi0_next << 16u);
                uint d1_hw0 = subgroupShuffle(w_hi0, 27u) >> 16u;
                uint a0_0 = subgroupShuffle(w1_0, 24u);
                uint a1_0 = subgroupShuffle(w1_0, 25u);
                uint a2_0 = subgroupShuffle(w1_0, 26u);
                float d0 = unpackHalf2x16(d1_hw0).x;
                uint tmp0 = a2_0;
                a2_0 = ((a0_0 >> 4u) & 0x0f0f0f0fu) | (((tmp0 >> 4u) & 0x03030303u) << 4u);
                uint a3_0 = ((a1_0 >> 4u) & 0x0f0f0f0fu) | (((tmp0 >> 6u) & 0x03030303u) << 4u);
                a0_0 = (a0_0 & 0x0f0f0f0fu) | ((tmp0 & 0x03030303u) << 4u);
                a1_0 = (a1_0 & 0x0f0f0f0fu) | (((tmp0 >> 2u) & 0x03030303u) << 4u);
                uint wa0 = g_a < 4u ? a0_0 : g_a < 8u ? a1_0 : g_a < 12u ? a2_0 : a3_0;
                uint wb0 = g_b < 4u ? a0_0 : g_b < 8u ? a1_0 : g_b < 12u ? a2_0 : a3_0;
                float sc_a0 = d0 * (float((wa0 >> ((g_a & 3u) * 8u)) & 0x3Fu) - 32.0);
                float sc_b0 = d0 * (float((wb0 >> ((g_b & 3u) * 8u)) & 0x3Fu) - 32.0);
                uint qs_u0 = subgroupShuffle(w1_0, 8u + chunk * 8u + q4);
                uint hm_u0 = subgroupShuffle(w1_0, q4);
                int wq_a0 = int(((qs_u0 >> sh_a) & 0x03030303u) + ((~(hm_u0 >> m_a)) & 0x01010101u) * 0xFCu);
                int wq_b0 = int(((qs_u0 >> sh_b) & 0x03030303u) + ((~(hm_u0 >> m_b)) & 0x01010101u) * 0xFCu);

                uint w_hi1 = (has_r1 && lane < 28u) ? W_ARR[base_u1 + 27u + lane] : 0u;
                uint w_hi1_next = subgroupShuffle(w_hi1, (lane + 1u) & 31u);
                uint w1_1 = (w_hi1 >> 16u) | (w_hi1_next << 16u);
                uint d1_hw1 = subgroupShuffle(w_hi1, 27u) >> 16u;
                uint a0_1 = subgroupShuffle(w1_1, 24u);
                uint a1_1 = subgroupShuffle(w1_1, 25u);
                uint a2_1 = subgroupShuffle(w1_1, 26u);
                float d1 = unpackHalf2x16(d1_hw1).x;
                uint tmp1 = a2_1;
                a2_1 = ((a0_1 >> 4u) & 0x0f0f0f0fu) | (((tmp1 >> 4u) & 0x03030303u) << 4u);
                uint a3_1 = ((a1_1 >> 4u) & 0x0f0f0f0fu) | (((tmp1 >> 6u) & 0x03030303u) << 4u);
                a0_1 = (a0_1 & 0x0f0f0f0fu) | ((tmp1 & 0x03030303u) << 4u);
                a1_1 = (a1_1 & 0x0f0f0f0fu) | (((tmp1 >> 2u) & 0x03030303u) << 4u);
                uint wa1 = g_a < 4u ? a0_1 : g_a < 8u ? a1_1 : g_a < 12u ? a2_1 : a3_1;
                uint wb1 = g_b < 4u ? a0_1 : g_b < 8u ? a1_1 : g_b < 12u ? a2_1 : a3_1;
                float sc_a1 = d1 * (float((wa1 >> ((g_a & 3u) * 8u)) & 0x3Fu) - 32.0);
                float sc_b1 = d1 * (float((wb1 >> ((g_b & 3u) * 8u)) & 0x3Fu) - 32.0);
                uint qs_u1 = subgroupShuffle(w1_1, 8u + chunk * 8u + q4);
                uint hm_u1 = subgroupShuffle(w1_1, q4);
                int wq_a1 = int(((qs_u1 >> sh_a) & 0x03030303u) + ((~(hm_u1 >> m_a)) & 0x01010101u) * 0xFCu);
                int wq_b1 = int(((qs_u1 >> sh_b) & 0x03030303u) + ((~(hm_u1 >> m_b)) & 0x01010101u) * 0xFCu);

                uint ga = (pair * 2u + 1u) * 8u + blk_a;
                uint gb = (pair * 2u + 1u) * 8u + blk_b;
                uint q_base_a = (ga * 2u + hpart) * x_stride * 4u + lane4;
                uint q_base_b = (gb * 2u + hpart) * x_stride * 4u + lane4;
                uint ds_a = ds_base + ga * x_stride * 2u;
                uint ds_b = ds_base + gb * x_stride * 2u;
                for (uint t = 0u; t < n_tok; ++t) {
                    uint s = x_slots[t];
                    float dx_a = uintBitsToFloat(xq[ds_a + s * 2u]);
                    float dx_b = uintBitsToFloat(xq[ds_b + s * 2u]);
                    int xqa = int(xq[q_base_a + s * 4u]);
                    int xqb = int(xq[q_base_b + s * 4u]);
                    acc0[t] += sc_a0 * (float(dotPacked4x8EXT(wq_a0, xqa)) * dx_a)
                             + sc_b0 * (float(dotPacked4x8EXT(wq_b0, xqb)) * dx_b);
                    if (has_r1) {
                        acc1[t] += sc_a1 * (float(dotPacked4x8EXT(wq_a1, xqa)) * dx_a)
                                 + sc_b1 * (float(dotPacked4x8EXT(wq_b1, xqb)) * dx_b);
                    }
                }
            }
        }
    } else {
        uint qs_src = lane & ~8u;
        for (uint block = 0u; block < blocks; ++block) {
            uint base_hw0 = (r0 * blocks + block) * 55u;
            uint s_my0 = (lane < 3u) ? U32_FN_NAME(base_hw0 + 48u + lane * 2u)
                                     : ((lane == 3u) ? U16_FN_NAME(base_hw0 + 54u) : 0u);
            uint qs_my0 = (j_pair == 0u) ? U32_FN_NAME(base_hw0 + 16u + chunk * 16u + q4 * 2u) : 0u;
            uint hm_my0 = (lane < 8u) ? U32_FN_NAME(base_hw0 + q4 * 2u) : 0u;
            uint a0_0 = subgroupShuffle(s_my0, 0u);
            uint a1_0 = subgroupShuffle(s_my0, 1u);
            uint a2_0 = subgroupShuffle(s_my0, 2u);
            float d0 = unpackHalf2x16(subgroupShuffle(s_my0, 3u)).x;
            uint tmp0 = a2_0;
            a2_0 = ((a0_0 >> 4u) & 0x0f0f0f0fu) | (((tmp0 >> 4u) & 0x03030303u) << 4u);
            uint a3_0 = ((a1_0 >> 4u) & 0x0f0f0f0fu) | (((tmp0 >> 6u) & 0x03030303u) << 4u);
            a0_0 = (a0_0 & 0x0f0f0f0fu) | ((tmp0 & 0x03030303u) << 4u);
            a1_0 = (a1_0 & 0x0f0f0f0fu) | (((tmp0 >> 2u) & 0x03030303u) << 4u);
            uint wa0 = g_a < 4u ? a0_0 : g_a < 8u ? a1_0 : g_a < 12u ? a2_0 : a3_0;
            uint wb0 = g_b < 4u ? a0_0 : g_b < 8u ? a1_0 : g_b < 12u ? a2_0 : a3_0;
            float sc_a0 = d0 * (float((wa0 >> ((g_a & 3u) * 8u)) & 0x3Fu) - 32.0);
            float sc_b0 = d0 * (float((wb0 >> ((g_b & 3u) * 8u)) & 0x3Fu) - 32.0);
            uint qs_u0 = subgroupShuffle(qs_my0, qs_src);
            uint hm_u0 = subgroupShuffle(hm_my0, q4);
            int wq_a0 = int(((qs_u0 >> sh_a) & 0x03030303u) + ((~(hm_u0 >> m_a)) & 0x01010101u) * 0xFCu);
            int wq_b0 = int(((qs_u0 >> sh_b) & 0x03030303u) + ((~(hm_u0 >> m_b)) & 0x01010101u) * 0xFCu);

            uint base_hw1 = (r1 * blocks + block) * 55u;
            uint s_my1 = !has_r1 ? 0u : ((lane < 3u) ? U32_FN_NAME(base_hw1 + 48u + lane * 2u)
                                                     : ((lane == 3u) ? U16_FN_NAME(base_hw1 + 54u) : 0u));
            uint qs_my1 = (has_r1 && j_pair == 0u) ? U32_FN_NAME(base_hw1 + 16u + chunk * 16u + q4 * 2u) : 0u;
            uint hm_my1 = (has_r1 && lane < 8u) ? U32_FN_NAME(base_hw1 + q4 * 2u) : 0u;
            uint a0_1 = subgroupShuffle(s_my1, 0u);
            uint a1_1 = subgroupShuffle(s_my1, 1u);
            uint a2_1 = subgroupShuffle(s_my1, 2u);
            float d1 = unpackHalf2x16(subgroupShuffle(s_my1, 3u)).x;
            uint tmp1 = a2_1;
            a2_1 = ((a0_1 >> 4u) & 0x0f0f0f0fu) | (((tmp1 >> 4u) & 0x03030303u) << 4u);
            uint a3_1 = ((a1_1 >> 4u) & 0x0f0f0f0fu) | (((tmp1 >> 6u) & 0x03030303u) << 4u);
            a0_1 = (a0_1 & 0x0f0f0f0fu) | ((tmp1 & 0x03030303u) << 4u);
            a1_1 = (a1_1 & 0x0f0f0f0fu) | (((tmp1 >> 2u) & 0x03030303u) << 4u);
            uint wa1 = g_a < 4u ? a0_1 : g_a < 8u ? a1_1 : g_a < 12u ? a2_1 : a3_1;
            uint wb1 = g_b < 4u ? a0_1 : g_b < 8u ? a1_1 : g_b < 12u ? a2_1 : a3_1;
            float sc_a1 = d1 * (float((wa1 >> ((g_a & 3u) * 8u)) & 0x3Fu) - 32.0);
            float sc_b1 = d1 * (float((wb1 >> ((g_b & 3u) * 8u)) & 0x3Fu) - 32.0);
            uint qs_u1 = subgroupShuffle(qs_my1, qs_src);
            uint hm_u1 = subgroupShuffle(hm_my1, q4);
            int wq_a1 = int(((qs_u1 >> sh_a) & 0x03030303u) + ((~(hm_u1 >> m_a)) & 0x01010101u) * 0xFCu);
            int wq_b1 = int(((qs_u1 >> sh_b) & 0x03030303u) + ((~(hm_u1 >> m_b)) & 0x01010101u) * 0xFCu);

            uint ga = block * 8u + blk_a;
            uint gb = block * 8u + blk_b;
            uint q_base_a = (ga * 2u + hpart) * x_stride * 4u + lane4;
            uint q_base_b = (gb * 2u + hpart) * x_stride * 4u + lane4;
            uint ds_a = ds_base + ga * x_stride * 2u;
            uint ds_b = ds_base + gb * x_stride * 2u;
            for (uint t = 0u; t < n_tok; ++t) {
                uint s = x_slots[t];
                float dx_a = uintBitsToFloat(xq[ds_a + s * 2u]);
                float dx_b = uintBitsToFloat(xq[ds_b + s * 2u]);
                int xqa = int(xq[q_base_a + s * 4u]);
                int xqb = int(xq[q_base_b + s * 4u]);
                acc0[t] += sc_a0 * (float(dotPacked4x8EXT(wq_a0, xqa)) * dx_a)
                         + sc_b0 * (float(dotPacked4x8EXT(wq_b0, xqb)) * dx_b);
                if (has_r1) {
                    acc1[t] += sc_a1 * (float(dotPacked4x8EXT(wq_a1, xqa)) * dx_a)
                             + sc_b1 * (float(dotPacked4x8EXT(wq_b1, xqb)) * dx_b);
                }
            }
        }
    }
#elif QTYPE == QTYPE_Q4_K
    uint blocks = cols >> 8u;
    uint pair = lane >> 3u;
    uint in_pair = lane & 7u;
    uint sub_lo = pair * 2u;
    uint sub_hi = sub_lo + 1u;
    uint half_b = in_pair >> 2u;
    uint lane4 = in_pair & 3u;
    for (uint block = 0u; block < blocks; ++block) {
        uint base_u0 = (r0 * blocks + block) * 36u;
        uint hdr_w0 = (lane < 4u) ? W_ARR[base_u0 + lane] : 0u;
        uint hdr0 = subgroupShuffle(hdr_w0, 0u);
        uint s0_0 = subgroupShuffle(hdr_w0, 1u);
        uint s1_0 = subgroupShuffle(hdr_w0, 2u);
        uint s2_0 = subgroupShuffle(hdr_w0, 3u);
        float d0 = unpackHalf2x16(hdr0 & 0xFFFFu).x;
        float dmin0 = unpackHalf2x16(hdr0 >> 16u).x;
        uint sc_lo0, mn_lo0, sc_hi0, mn_hi0;
        if (pair < 2u) {
            sc_lo0 = (s0_0 >> (sub_lo * 8u)) & 0x3Fu;
            mn_lo0 = (s1_0 >> (sub_lo * 8u)) & 0x3Fu;
            sc_hi0 = (s0_0 >> (sub_hi * 8u)) & 0x3Fu;
            mn_hi0 = (s1_0 >> (sub_hi * 8u)) & 0x3Fu;
        } else {
            uint k0 = sub_lo - 4u;
            uint k1 = sub_hi - 4u;
            uint b8_0 = (s2_0 >> (k0 * 8u)) & 0xFFu;
            uint b0_0 = (s0_0 >> (k0 * 8u)) & 0xFFu;
            uint b4_0 = (s1_0 >> (k0 * 8u)) & 0xFFu;
            sc_lo0 = (b8_0 & 0x0Fu) | ((b0_0 >> 6u) << 4u);
            mn_lo0 = (b8_0 >> 4u) | ((b4_0 >> 6u) << 4u);
            uint b8_1 = (s2_0 >> (k1 * 8u)) & 0xFFu;
            uint b0_1 = (s0_0 >> (k1 * 8u)) & 0xFFu;
            uint b4_1 = (s1_0 >> (k1 * 8u)) & 0xFFu;
            sc_hi0 = (b8_1 & 0x0Fu) | ((b0_1 >> 6u) << 4u);
            mn_hi0 = (b8_1 >> 4u) | ((b4_1 >> 6u) << 4u);
        }
        uint q0 = W_ARR[base_u0 + 4u + lane];
        int wq_lo0 = int(q0 & 0x0F0F0F0Fu);
        int wq_hi0 = int((q0 >> 4u) & 0x0F0F0F0Fu);
        float ds_lo0 = d0 * float(sc_lo0);
        float ds_hi0 = d0 * float(sc_hi0);
        float dm_lo0 = (in_pair == 0u) ? (dmin0 * float(mn_lo0)) : 0.0;
        float dm_hi0 = (in_pair == 0u) ? (dmin0 * float(mn_hi0)) : 0.0;

        uint base_u1 = (r1 * blocks + block) * 36u;
        uint hdr_w1 = (has_r1 && lane < 4u) ? W_ARR[base_u1 + lane] : 0u;
        uint hdr1 = subgroupShuffle(hdr_w1, 0u);
        uint s0_1 = subgroupShuffle(hdr_w1, 1u);
        uint s1_1 = subgroupShuffle(hdr_w1, 2u);
        uint s2_1 = subgroupShuffle(hdr_w1, 3u);
        float d1 = unpackHalf2x16(hdr1 & 0xFFFFu).x;
        float dmin1 = unpackHalf2x16(hdr1 >> 16u).x;
        uint sc_lo1, mn_lo1, sc_hi1, mn_hi1;
        if (pair < 2u) {
            sc_lo1 = (s0_1 >> (sub_lo * 8u)) & 0x3Fu;
            mn_lo1 = (s1_1 >> (sub_lo * 8u)) & 0x3Fu;
            sc_hi1 = (s0_1 >> (sub_hi * 8u)) & 0x3Fu;
            mn_hi1 = (s1_1 >> (sub_hi * 8u)) & 0x3Fu;
        } else {
            uint k0 = sub_lo - 4u;
            uint k1 = sub_hi - 4u;
            uint b8_0 = (s2_1 >> (k0 * 8u)) & 0xFFu;
            uint b0_0 = (s0_1 >> (k0 * 8u)) & 0xFFu;
            uint b4_0 = (s1_1 >> (k0 * 8u)) & 0xFFu;
            sc_lo1 = (b8_0 & 0x0Fu) | ((b0_0 >> 6u) << 4u);
            mn_lo1 = (b8_0 >> 4u) | ((b4_0 >> 6u) << 4u);
            uint b8_1 = (s2_1 >> (k1 * 8u)) & 0xFFu;
            uint b0_1 = (s0_1 >> (k1 * 8u)) & 0xFFu;
            uint b4_1 = (s1_1 >> (k1 * 8u)) & 0xFFu;
            sc_hi1 = (b8_1 & 0x0Fu) | ((b0_1 >> 6u) << 4u);
            mn_hi1 = (b8_1 >> 4u) | ((b4_1 >> 6u) << 4u);
        }
        uint q1 = has_r1 ? W_ARR[base_u1 + 4u + lane] : 0u;
        int wq_lo1 = int(q1 & 0x0F0F0F0Fu);
        int wq_hi1 = int((q1 >> 4u) & 0x0F0F0F0Fu);
        float ds_lo1 = d1 * float(sc_lo1);
        float ds_hi1 = d1 * float(sc_hi1);
        float dm_lo1 = (in_pair == 0u) ? (dmin1 * float(mn_lo1)) : 0.0;
        float dm_hi1 = (in_pair == 0u) ? (dmin1 * float(mn_hi1)) : 0.0;

        uint g_lo = block * 8u + sub_lo;
        uint g_hi = block * 8u + sub_hi;
        uint q_base_lo = (g_lo * 2u + half_b) * x_stride * 4u + lane4;
        uint q_base_hi = (g_hi * 2u + half_b) * x_stride * 4u + lane4;
        uint ds_lo_off = ds_base + g_lo * x_stride * 2u;
        uint ds_hi_off = ds_base + g_hi * x_stride * 2u;
        for (uint t = 0u; t < n_tok; ++t) {
            uint s = x_slots[t];
            float dx_lo = uintBitsToFloat(xq[ds_lo_off + s * 2u + 0u]);
            float sx_lo = uintBitsToFloat(xq[ds_lo_off + s * 2u + 1u]);
            float dx_hi = uintBitsToFloat(xq[ds_hi_off + s * 2u + 0u]);
            float sx_hi = uintBitsToFloat(xq[ds_hi_off + s * 2u + 1u]);
            int xq_lo = int(xq[q_base_lo + s * 4u]);
            int xq_hi = int(xq[q_base_hi + s * 4u]);
            float p_lo0 = float(dotPacked4x8EXT(wq_lo0, xq_lo)) * dx_lo;
            float p_hi0 = float(dotPacked4x8EXT(wq_hi0, xq_hi)) * dx_hi;
            acc0[t] += ds_lo0 * p_lo0 + ds_hi0 * p_hi0 - dm_lo0 * sx_lo - dm_hi0 * sx_hi;
            if (has_r1) {
                float p_lo1 = float(dotPacked4x8EXT(wq_lo1, xq_lo)) * dx_lo;
                float p_hi1 = float(dotPacked4x8EXT(wq_hi1, xq_hi)) * dx_hi;
                acc1[t] += ds_lo1 * p_lo1 + ds_hi1 * p_hi1 - dm_lo1 * sx_lo - dm_hi1 * sx_hi;
            }
        }
    }
#elif QTYPE == QTYPE_Q5_K
    uint blocks = cols >> 8u;
    uint pair = lane >> 3u;
    uint in_pair = lane & 7u;
    uint sub_lo = pair * 2u;
    uint sub_hi = sub_lo + 1u;
    uint half_b = in_pair >> 2u;
    uint lane4 = in_pair & 3u;
    for (uint block = 0u; block < blocks; ++block) {
        uint base_u0 = (r0 * blocks + block) * 44u;
        uint hdr_w0 = (lane < 4u) ? W_ARR[base_u0 + lane] : 0u;
        uint hdr0 = subgroupShuffle(hdr_w0, 0u);
        uint s0_0 = subgroupShuffle(hdr_w0, 1u);
        uint s1_0 = subgroupShuffle(hdr_w0, 2u);
        uint s2_0 = subgroupShuffle(hdr_w0, 3u);
        float d0 = unpackHalf2x16(hdr0 & 0xFFFFu).x;
        float dmin0 = unpackHalf2x16(hdr0 >> 16u).x;
        uint sc_lo0, mn_lo0, sc_hi0, mn_hi0;
        if (pair < 2u) {
            sc_lo0 = (s0_0 >> (sub_lo * 8u)) & 0x3Fu;
            mn_lo0 = (s1_0 >> (sub_lo * 8u)) & 0x3Fu;
            sc_hi0 = (s0_0 >> (sub_hi * 8u)) & 0x3Fu;
            mn_hi0 = (s1_0 >> (sub_hi * 8u)) & 0x3Fu;
        } else {
            uint k0 = sub_lo - 4u;
            uint k1 = sub_hi - 4u;
            uint b8_0 = (s2_0 >> (k0 * 8u)) & 0xFFu;
            uint b0_0 = (s0_0 >> (k0 * 8u)) & 0xFFu;
            uint b4_0 = (s1_0 >> (k0 * 8u)) & 0xFFu;
            sc_lo0 = (b8_0 & 0x0Fu) | ((b0_0 >> 6u) << 4u);
            mn_lo0 = (b8_0 >> 4u) | ((b4_0 >> 6u) << 4u);
            uint b8_1 = (s2_0 >> (k1 * 8u)) & 0xFFu;
            uint b0_1 = (s0_0 >> (k1 * 8u)) & 0xFFu;
            uint b4_1 = (s1_0 >> (k1 * 8u)) & 0xFFu;
            sc_hi0 = (b8_1 & 0x0Fu) | ((b0_1 >> 6u) << 4u);
            mn_hi0 = (b8_1 >> 4u) | ((b4_1 >> 6u) << 4u);
        }
        uint qh_u0 = (lane < 8u) ? W_ARR[base_u0 + 4u + lane] : 0u;
        uint qh0 = subgroupShuffle(qh_u0, in_pair);
        uint ql0 = W_ARR[base_u0 + 12u + lane];
        int wq_lo0 = int((ql0 & 0x0F0F0F0Fu) | (((qh0 >> sub_lo) & 0x01010101u) << 4u));
        int wq_hi0 = int(((ql0 >> 4u) & 0x0F0F0F0Fu) | (((qh0 >> sub_hi) & 0x01010101u) << 4u));
        float ds_lo0 = d0 * float(sc_lo0);
        float ds_hi0 = d0 * float(sc_hi0);
        float dm_lo0 = (in_pair == 0u) ? (dmin0 * float(mn_lo0)) : 0.0;
        float dm_hi0 = (in_pair == 0u) ? (dmin0 * float(mn_hi0)) : 0.0;

        uint base_u1 = (r1 * blocks + block) * 44u;
        uint hdr_w1 = (has_r1 && lane < 4u) ? W_ARR[base_u1 + lane] : 0u;
        uint hdr1 = subgroupShuffle(hdr_w1, 0u);
        uint s0_1 = subgroupShuffle(hdr_w1, 1u);
        uint s1_1 = subgroupShuffle(hdr_w1, 2u);
        uint s2_1 = subgroupShuffle(hdr_w1, 3u);
        float d1 = unpackHalf2x16(hdr1 & 0xFFFFu).x;
        float dmin1 = unpackHalf2x16(hdr1 >> 16u).x;
        uint sc_lo1, mn_lo1, sc_hi1, mn_hi1;
        if (pair < 2u) {
            sc_lo1 = (s0_1 >> (sub_lo * 8u)) & 0x3Fu;
            mn_lo1 = (s1_1 >> (sub_lo * 8u)) & 0x3Fu;
            sc_hi1 = (s0_1 >> (sub_hi * 8u)) & 0x3Fu;
            mn_hi1 = (s1_1 >> (sub_hi * 8u)) & 0x3Fu;
        } else {
            uint k0 = sub_lo - 4u;
            uint k1 = sub_hi - 4u;
            uint b8_0 = (s2_1 >> (k0 * 8u)) & 0xFFu;
            uint b0_0 = (s0_1 >> (k0 * 8u)) & 0xFFu;
            uint b4_0 = (s1_1 >> (k0 * 8u)) & 0xFFu;
            sc_lo1 = (b8_0 & 0x0Fu) | ((b0_0 >> 6u) << 4u);
            mn_lo1 = (b8_0 >> 4u) | ((b4_0 >> 6u) << 4u);
            uint b8_1 = (s2_1 >> (k1 * 8u)) & 0xFFu;
            uint b0_1 = (s0_1 >> (k1 * 8u)) & 0xFFu;
            uint b4_1 = (s1_1 >> (k1 * 8u)) & 0xFFu;
            sc_hi1 = (b8_1 & 0x0Fu) | ((b0_1 >> 6u) << 4u);
            mn_hi1 = (b8_1 >> 4u) | ((b4_1 >> 6u) << 4u);
        }
        uint qh_u1 = (has_r1 && lane < 8u) ? W_ARR[base_u1 + 4u + lane] : 0u;
        uint qh1 = subgroupShuffle(qh_u1, in_pair);
        uint ql1 = has_r1 ? W_ARR[base_u1 + 12u + lane] : 0u;
        int wq_lo1 = int((ql1 & 0x0F0F0F0Fu) | (((qh1 >> sub_lo) & 0x01010101u) << 4u));
        int wq_hi1 = int(((ql1 >> 4u) & 0x0F0F0F0Fu) | (((qh1 >> sub_hi) & 0x01010101u) << 4u));
        float ds_lo1 = d1 * float(sc_lo1);
        float ds_hi1 = d1 * float(sc_hi1);
        float dm_lo1 = (in_pair == 0u) ? (dmin1 * float(mn_lo1)) : 0.0;
        float dm_hi1 = (in_pair == 0u) ? (dmin1 * float(mn_hi1)) : 0.0;

        uint g_lo = block * 8u + sub_lo;
        uint g_hi = block * 8u + sub_hi;
        uint q_base_lo = (g_lo * 2u + half_b) * x_stride * 4u + lane4;
        uint q_base_hi = (g_hi * 2u + half_b) * x_stride * 4u + lane4;
        uint ds_lo_off = ds_base + g_lo * x_stride * 2u;
        uint ds_hi_off = ds_base + g_hi * x_stride * 2u;
        for (uint t = 0u; t < n_tok; ++t) {
            uint s = x_slots[t];
            float dx_lo = uintBitsToFloat(xq[ds_lo_off + s * 2u + 0u]);
            float sx_lo = uintBitsToFloat(xq[ds_lo_off + s * 2u + 1u]);
            float dx_hi = uintBitsToFloat(xq[ds_hi_off + s * 2u + 0u]);
            float sx_hi = uintBitsToFloat(xq[ds_hi_off + s * 2u + 1u]);
            int xq_lo = int(xq[q_base_lo + s * 4u]);
            int xq_hi = int(xq[q_base_hi + s * 4u]);
            float p_lo0 = float(dotPacked4x8EXT(wq_lo0, xq_lo)) * dx_lo;
            float p_hi0 = float(dotPacked4x8EXT(wq_hi0, xq_hi)) * dx_hi;
            acc0[t] += ds_lo0 * p_lo0 + ds_hi0 * p_hi0 - dm_lo0 * sx_lo - dm_hi0 * sx_hi;
            if (has_r1) {
                float p_lo1 = float(dotPacked4x8EXT(wq_lo1, xq_lo)) * dx_lo;
                float p_hi1 = float(dotPacked4x8EXT(wq_hi1, xq_hi)) * dx_hi;
                acc1[t] += ds_lo1 * p_lo1 + ds_hi1 * p_hi1 - dm_lo1 * sx_lo - dm_hi1 * sx_hi;
            }
        }
    }
#elif QTYPE == QTYPE_Q6_K
    uint blocks = cols >> 8u;
    uint n = lane >> 4u;
    uint gpair = (lane >> 3u) & 1u;
    uint q4 = lane & 7u;
    uint is = q4 >> 2u;
    uint sh_lo = gpair * 2u;
    uint sh_hi = 4u + gpair * 2u;
    uint sc_sh = (gpair * 2u + is) * 8u;
    uint qh_src = lane & ~8u;
    uint blk_lo = n * 4u + gpair;
    uint blk_hi = n * 4u + gpair + 2u;
    uint lane4 = q4 & 3u;
    for (uint block = 0u; block < blocks; ++block) {
        uint base_hw0 = (r0 * blocks + block) * 105u;
        uint sc_d_my0 = (lane < 4u) ? U32_FN_NAME(base_hw0 + 96u + lane * 2u)
                                    : ((lane == 4u) ? U16_FN_NAME(base_hw0 + 104u) : 0u);
        int sc_w_lo0 = int(subgroupShuffle(sc_d_my0, n * 2u));
        int sc_w_hi0 = int(subgroupShuffle(sc_d_my0, n * 2u + 1u));
        float d0 = unpackHalf2x16(subgroupShuffle(sc_d_my0, 4u)).x;
        float s_lo0 = d0 * float(bitfieldExtract(sc_w_lo0, int(sc_sh), 8));
        float s_hi0 = d0 * float(bitfieldExtract(sc_w_hi0, int(sc_sh), 8));
        uint ql0 = U32_FN_NAME(base_hw0 + n * 32u + gpair * 16u + q4 * 2u);
        uint qh_my0 = (gpair == 0u) ? U32_FN_NAME(base_hw0 + 64u + n * 16u + q4 * 2u) : 0u;
        uint qh0 = subgroupShuffle(qh_my0, qh_src);
        uint u_lo0 = (ql0 & 0x0F0F0F0Fu) | (((qh0 >> sh_lo) & 0x03030303u) << 4u);
        int wq_lo0 = int((u_lo0 & 0x1F1F1F1Fu) | ((((~u_lo0) & 0x20202020u) >> 5u) * 0xE0u));
        uint u_hi0 = ((ql0 >> 4u) & 0x0F0F0F0Fu) | (((qh0 >> sh_hi) & 0x03030303u) << 4u);
        int wq_hi0 = int((u_hi0 & 0x1F1F1F1Fu) | ((((~u_hi0) & 0x20202020u) >> 5u) * 0xE0u));

        uint base_hw1 = (r1 * blocks + block) * 105u;
        uint sc_d_my1 = !has_r1 ? 0u : ((lane < 4u) ? U32_FN_NAME(base_hw1 + 96u + lane * 2u)
                                                    : ((lane == 4u) ? U16_FN_NAME(base_hw1 + 104u) : 0u));
        int sc_w_lo1 = int(subgroupShuffle(sc_d_my1, n * 2u));
        int sc_w_hi1 = int(subgroupShuffle(sc_d_my1, n * 2u + 1u));
        float d1 = unpackHalf2x16(subgroupShuffle(sc_d_my1, 4u)).x;
        float s_lo1 = d1 * float(bitfieldExtract(sc_w_lo1, int(sc_sh), 8));
        float s_hi1 = d1 * float(bitfieldExtract(sc_w_hi1, int(sc_sh), 8));
        uint ql1 = has_r1 ? U32_FN_NAME(base_hw1 + n * 32u + gpair * 16u + q4 * 2u) : 0u;
        uint qh_my1 = (has_r1 && gpair == 0u) ? U32_FN_NAME(base_hw1 + 64u + n * 16u + q4 * 2u) : 0u;
        uint qh1 = subgroupShuffle(qh_my1, qh_src);
        uint u_lo1 = (ql1 & 0x0F0F0F0Fu) | (((qh1 >> sh_lo) & 0x03030303u) << 4u);
        int wq_lo1 = int((u_lo1 & 0x1F1F1F1Fu) | ((((~u_lo1) & 0x20202020u) >> 5u) * 0xE0u));
        uint u_hi1 = ((ql1 >> 4u) & 0x0F0F0F0Fu) | (((qh1 >> sh_hi) & 0x03030303u) << 4u);
        int wq_hi1 = int((u_hi1 & 0x1F1F1F1Fu) | ((((~u_hi1) & 0x20202020u) >> 5u) * 0xE0u));

        uint g_lo = block * 8u + blk_lo;
        uint g_hi = block * 8u + blk_hi;
        uint q_base_lo = (g_lo * 2u + is) * x_stride * 4u + lane4;
        uint q_base_hi = (g_hi * 2u + is) * x_stride * 4u + lane4;
        uint ds_lo_off = ds_base + g_lo * x_stride * 2u;
        uint ds_hi_off = ds_base + g_hi * x_stride * 2u;
        for (uint t = 0u; t < n_tok; ++t) {
            uint s = x_slots[t];
            float dx_lo = uintBitsToFloat(xq[ds_lo_off + s * 2u]);
            float dx_hi = uintBitsToFloat(xq[ds_hi_off + s * 2u]);
            int xq_lo = int(xq[q_base_lo + s * 4u]);
            int xq_hi = int(xq[q_base_hi + s * 4u]);
            float p_lo0 = float(dotPacked4x8EXT(wq_lo0, xq_lo)) * dx_lo;
            float p_hi0 = float(dotPacked4x8EXT(wq_hi0, xq_hi)) * dx_hi;
            acc0[t] += s_lo0 * p_lo0 + s_hi0 * p_hi0;
            if (has_r1) {
                float p_lo1 = float(dotPacked4x8EXT(wq_lo1, xq_lo)) * dx_lo;
                float p_hi1 = float(dotPacked4x8EXT(wq_hi1, xq_hi)) * dx_hi;
                acc1[t] += s_lo1 * p_lo1 + s_hi1 * p_hi1;
            }
        }
    }
#elif QTYPE == QTYPE_IQ4_XS
    uint blocks = cols >> 8u;
    uint sub = lane >> 2u;
    uint in_sub = lane & 3u;
    for (uint block = 0u; block < blocks; ++block) {
        uint base_u0 = (r0 * blocks + block) * 34u;
        uint hdr_my0 = (lane < 2u) ? W_ARR[base_u0 + lane] : 0u;
        uint h0_0 = subgroupShuffle(hdr_my0, 0u);
        uint h1_0 = subgroupShuffle(hdr_my0, 1u);
        float d0 = unpackHalf2x16(h0_0 & 0xFFFFu).x;
        uint sh0 = h0_0 >> 16u;
        uint sl0 = (h1_0 >> ((sub >> 1u) * 8u)) & 0xFFu;
        uint ls0 = ((sl0 >> (4u * (sub & 1u))) & 0x0Fu) | (((sh0 >> (2u * sub)) & 0x03u) << 4u);
        float dl0 = d0 * (float(ls0) - 32.0);
        uint qs0 = W_ARR[base_u0 + 2u + lane];
        int wq_lo0 = pack4_iq4_lo(qs0);
        int wq_hi0 = pack4_iq4_hi(qs0);

        uint base_u1 = (r1 * blocks + block) * 34u;
        uint hdr_my1 = (has_r1 && lane < 2u) ? W_ARR[base_u1 + lane] : 0u;
        uint h0_1 = subgroupShuffle(hdr_my1, 0u);
        uint h1_1 = subgroupShuffle(hdr_my1, 1u);
        float d1 = unpackHalf2x16(h0_1 & 0xFFFFu).x;
        uint sh1 = h0_1 >> 16u;
        uint sl1 = (h1_1 >> ((sub >> 1u) * 8u)) & 0xFFu;
        uint ls1 = ((sl1 >> (4u * (sub & 1u))) & 0x0Fu) | (((sh1 >> (2u * sub)) & 0x03u) << 4u);
        float dl1 = d1 * (float(ls1) - 32.0);
        uint qs1 = has_r1 ? W_ARR[base_u1 + 2u + lane] : 0u;
        int wq_lo1 = pack4_iq4_lo(qs1);
        int wq_hi1 = pack4_iq4_hi(qs1);

        uint g_blk = block * 8u + sub;
        uint q_base_lo = (g_blk * 2u + 0u) * x_stride * 4u + in_sub;
        uint q_base_hi = (g_blk * 2u + 1u) * x_stride * 4u + in_sub;
        uint ds_off = ds_base + g_blk * x_stride * 2u;
        for (uint t = 0u; t < n_tok; ++t) {
            uint s = x_slots[t];
            float dx = uintBitsToFloat(xq[ds_off + s * 2u]);
            int xq_lo = int(xq[q_base_lo + s * 4u]);
            int xq_hi = int(xq[q_base_hi + s * 4u]);
            int p0 = dotPacked4x8EXT(wq_lo0, xq_lo) + dotPacked4x8EXT(wq_hi0, xq_hi);
            acc0[t] += dl0 * dx * float(p0);
            if (has_r1) {
                int p1 = dotPacked4x8EXT(wq_lo1, xq_lo) + dotPacked4x8EXT(wq_hi1, xq_hi);
                acc1[t] += dl1 * dx * float(p1);
            }
        }
    }
#endif
}
#endif
