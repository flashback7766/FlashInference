// Vectorized Wave32 per-row GEMV dot-product helper over quantized weights W_ARR (32 threads/row).
// Expects X buffer named `vec4 x4[]`, QTYPE macros, and:
//   W_ARR, U16_FN_NAME, U32_FN_NAME, DOT_FN_NAME

#if QTYPE == QTYPE_IQ4_XS
#ifndef GEMV_IQ4NL_DEFINED
#define GEMV_IQ4NL_DEFINED
int iq4nl_i8(uint n) {
    uint w01 = ((n & 4u) == 0u) ? 0xBFAD9881u : 0xF6EADDCFu;
    uint w23 = ((n & 4u) == 0u) ? 0x26190D01u : 0x71594535u;
    uint w = ((n & 8u) == 0u) ? w01 : w23;
    return bitfieldExtract(int(w), int((n & 3u) * 8u), 8);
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

float DOT_FN_NAME(uint row, uint cols, uint x_off4, uint lane) {
    float acc = 0.0;
#if QTYPE == QTYPE_Q8_0
    uint blocks = cols >> 5u;
    uint sub_blk = lane >> 3u;
    uint in_blk = lane & 7u;
    uint leader = lane & ~7u;
    for (uint b0 = 0u; b0 < blocks; b0 += 4u) {
        uint blk = b0 + sub_blk;
        if (blk < blocks) {
            uint base_hw = (row * blocks + blk) * 17u;
            uint db = (in_blk == 0u) ? U16_FN_NAME(base_hw) : 0u;
            float d = unpackHalf2x16(subgroupShuffle(db, leader)).x;
            int qw = int(U32_FN_NAME(base_hw + 1u + in_blk * 2u));
            vec4 wv = vec4(
                bitfieldExtract(qw, 0, 8),
                bitfieldExtract(qw, 8, 8),
                bitfieldExtract(qw, 16, 8),
                bitfieldExtract(qw, 24, 8)
            );
            acc += d * dot(wv, x4[x_off4 + blk * 8u + in_blk]);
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
    uint qs_src = lane & ~8u;
    for (uint block = 0u; block < blocks; ++block) {
        uint base_hw = (row * blocks + block) * 55u;
        uint s_my = (lane < 3u) ? U32_FN_NAME(base_hw + 48u + lane * 2u)
                                : ((lane == 3u) ? U16_FN_NAME(base_hw + 54u) : 0u);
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

        uint qs_my = (j_pair == 0u) ? U32_FN_NAME(base_hw + 16u + chunk * 16u + q4 * 2u) : 0u;
        uint qs_u = subgroupShuffle(qs_my, qs_src);
        uint hm_my = (lane < 8u) ? U32_FN_NAME(base_hw + q4 * 2u) : 0u;
        uint hm_u = subgroupShuffle(hm_my, q4);

        vec4 xv_a = x4[x_off4 + block * 64u + chunk * 32u + j_a * 8u + q4];
        vec4 xv_b = x4[x_off4 + block * 64u + chunk * 32u + j_b * 8u + q4];
        vec4 wv_a = vec4(
            float(int(((qs_u >>  0u) >> sh_a) & 3u) - int((1u - (((hm_u >>  0u) >> m_a) & 1u)) << 2u)),
            float(int(((qs_u >>  8u) >> sh_a) & 3u) - int((1u - (((hm_u >>  8u) >> m_a) & 1u)) << 2u)),
            float(int(((qs_u >> 16u) >> sh_a) & 3u) - int((1u - (((hm_u >> 16u) >> m_a) & 1u)) << 2u)),
            float(int(((qs_u >> 24u) >> sh_a) & 3u) - int((1u - (((hm_u >> 24u) >> m_a) & 1u)) << 2u))
        );
        vec4 wv_b = vec4(
            float(int(((qs_u >>  0u) >> sh_b) & 3u) - int((1u - (((hm_u >>  0u) >> m_b) & 1u)) << 2u)),
            float(int(((qs_u >>  8u) >> sh_b) & 3u) - int((1u - (((hm_u >>  8u) >> m_b) & 1u)) << 2u)),
            float(int(((qs_u >> 16u) >> sh_b) & 3u) - int((1u - (((hm_u >> 16u) >> m_b) & 1u)) << 2u)),
            float(int(((qs_u >> 24u) >> sh_b) & 3u) - int((1u - (((hm_u >> 24u) >> m_b) & 1u)) << 2u))
        );
        acc += sc_a * dot(wv_a, xv_a) + sc_b * dot(wv_b, xv_b);
    }
#elif QTYPE == QTYPE_Q4_K
    uint blocks = cols >> 8u;
    uint pair = lane >> 3u;
    uint in_pair = lane & 7u;
    uint sub_lo = pair * 2u;
    uint sub_hi = sub_lo + 1u;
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
        vec4 q_lo = vec4(q & 0xFu, (q >> 8u) & 0xFu, (q >> 16u) & 0xFu, (q >> 24u) & 0xFu);
        vec4 q_hi = vec4((q >> 4u) & 0xFu, (q >> 12u) & 0xFu, (q >> 20u) & 0xFu, (q >> 28u) & 0xFu);
        vec4 xv_lo = x4[x_off4 + block * 64u + pair * 16u + in_pair];
        vec4 xv_hi = x4[x_off4 + block * 64u + pair * 16u + 8u + in_pair];
        float sx_lo = xv_lo.x + xv_lo.y + xv_lo.z + xv_lo.w;
        float sx_hi = xv_hi.x + xv_hi.y + xv_hi.z + xv_hi.w;
        acc += (d * float(sc_lo)) * dot(q_lo, xv_lo) - (dmin * float(mn_lo)) * sx_lo;
        acc += (d * float(sc_hi)) * dot(q_hi, xv_hi) - (dmin * float(mn_hi)) * sx_hi;
    }
#elif QTYPE == QTYPE_Q5_K
    uint blocks = cols >> 8u;
    uint pair = lane >> 3u;
    uint in_pair = lane & 7u;
    uint sub_lo = pair * 2u;
    uint sub_hi = sub_lo + 1u;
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
        uint hb_lo = (qh >> sub_lo) & 0x01010101u;
        uint hb_hi = (qh >> sub_hi) & 0x01010101u;
        vec4 q_lo = vec4(
            (ql & 0xFu) | ((hb_lo & 1u) << 4u),
            ((ql >> 8u) & 0xFu) | (((hb_lo >> 8u) & 1u) << 4u),
            ((ql >> 16u) & 0xFu) | (((hb_lo >> 16u) & 1u) << 4u),
            ((ql >> 24u) & 0xFu) | (((hb_lo >> 24u) & 1u) << 4u)
        );
        vec4 q_hi = vec4(
            ((ql >> 4u) & 0xFu) | ((hb_hi & 1u) << 4u),
            ((ql >> 12u) & 0xFu) | (((hb_hi >> 8u) & 1u) << 4u),
            ((ql >> 20u) & 0xFu) | (((hb_hi >> 16u) & 1u) << 4u),
            ((ql >> 28u) & 0xFu) | (((hb_hi >> 24u) & 1u) << 4u)
        );
        vec4 xv_lo = x4[x_off4 + block * 64u + pair * 16u + in_pair];
        vec4 xv_hi = x4[x_off4 + block * 64u + pair * 16u + 8u + in_pair];
        float sx_lo = xv_lo.x + xv_lo.y + xv_lo.z + xv_lo.w;
        float sx_hi = xv_hi.x + xv_hi.y + xv_hi.z + xv_hi.w;
        acc += (d * float(sc_lo)) * dot(q_lo, xv_lo) - (dmin * float(mn_lo)) * sx_lo;
        acc += (d * float(sc_hi)) * dot(q_hi, xv_hi) - (dmin * float(mn_hi)) * sx_hi;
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

        vec4 q_lo = vec4(
            float(int((ql & 0xFu) | (((qh >> sh_lo) & 3u) << 4u)) - 32),
            float(int(((ql >> 8u) & 0xFu) | ((((qh >> 8u) >> sh_lo) & 3u) << 4u)) - 32),
            float(int(((ql >> 16u) & 0xFu) | ((((qh >> 16u) >> sh_lo) & 3u) << 4u)) - 32),
            float(int(((ql >> 24u) & 0xFu) | ((((qh >> 24u) >> sh_lo) & 3u) << 4u)) - 32)
        );
        vec4 q_hi = vec4(
            float(int(((ql >> 4u) & 0xFu) | (((qh >> sh_hi) & 3u) << 4u)) - 32),
            float(int(((ql >> 12u) & 0xFu) | ((((qh >> 8u) >> sh_hi) & 3u) << 4u)) - 32),
            float(int(((ql >> 20u) & 0xFu) | ((((qh >> 16u) >> sh_hi) & 3u) << 4u)) - 32),
            float(int(((ql >> 28u) & 0xFu) | ((((qh >> 24u) >> sh_hi) & 3u) << 4u)) - 32)
        );
        vec4 xv_lo = x4[x_off4 + block * 64u + n * 32u + gpair * 8u + q4];
        vec4 xv_hi = x4[x_off4 + block * 64u + n * 32u + (gpair + 2u) * 8u + q4];
        acc += s_lo * dot(q_lo, xv_lo) + s_hi * dot(q_hi, xv_hi);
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
        vec4 w_lo = vec4(
            iq4nl_i8(qs & 0xFu),
            iq4nl_i8((qs >> 8u) & 0xFu),
            iq4nl_i8((qs >> 16u) & 0xFu),
            iq4nl_i8((qs >> 24u) & 0xFu)
        );
        vec4 w_hi = vec4(
            iq4nl_i8((qs >> 4u) & 0xFu),
            iq4nl_i8((qs >> 12u) & 0xFu),
            iq4nl_i8((qs >> 20u) & 0xFu),
            iq4nl_i8((qs >> 28u) & 0xFu)
        );
        vec4 xv_lo = x4[x_off4 + block * 64u + sub * 8u + in_sub];
        vec4 xv_hi = x4[x_off4 + block * 64u + sub * 8u + 4u + in_sub];
        acc += dl * (dot(w_lo, xv_lo) + dot(w_hi, xv_hi));
    }
#endif
    return acc;
}
