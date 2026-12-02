// Shared parameterized weight tile loader for grouped MoE kernels.
// Expects QTYPE, TILE_TOK, W_ARR, LOAD_FN_NAME, U32_FN_NAME, U16_FN_NAME defined before include.

uint U32_FN_NAME(uint hw) {
    uint idx = hw >> 1u;
    return (hw & 1u) == 0u ? W_ARR[idx] : ((W_ARR[idx] >> 16u) | (W_ARR[idx + 1u] << 16u));
}

uint U16_FN_NAME(uint hw) {
    uint word = W_ARR[hw >> 1u];
    return (hw & 1u) == 0u ? (word & 0xFFFFu) : (word >> 16u);
}

#ifndef WG_Y
#define WG_Y 4u
#endif

void LOAD_FN_NAME(uint expert_row_base, uint tile_row, uint k0, uint tid, uint sub4, uint base_lane) {
    uint blocks = pc.cols >> (QTYPE == QTYPE_Q8_0 ? 5u : 8u);
    for (uint iter = 0u; iter < W_LOAD_ITERS; ++iter) {
        uint row = iter * (4u * WG_Y) + (tid >> 2u);
        uint swz_r = row & 7u;
        uint lrow = tile_row + row;
        if (lrow < pc.rows) {
            uint grow = expert_row_base + lrow;
#if QTYPE == QTYPE_Q3_K
            uint block = k0 >> 8u;
            uint chunk = (k0 >> 7u) & 1u;
            uint base_hw = (grow * blocks + block) * 55u;
            uint q_hw = base_hw + 16u + chunk * 16u;
            uint h_hw = base_hw;
            uint qs_my0, qs_my1, hm_my0, hm_my1, s_word;
            if ((blocks & 1u) == 0u) {
                uint qi = (q_hw >> 1u) + sub4 * 2u;
                uint hi = (h_hw >> 1u) + sub4 * 2u;
                uint si = (base_hw >> 1u) + 24u + sub4;
                if ((block & 1u) == 0u) {
                    qs_my0 = W_ARR[qi];
                    qs_my1 = W_ARR[qi + 1u];
                    hm_my0 = W_ARR[hi];
                    hm_my1 = W_ARR[hi + 1u];
                    s_word = (sub4 < 3u) ? W_ARR[si] : (W_ARR[si] & 0xFFFFu);
                } else {
                    uint qa = W_ARR[qi], qb = W_ARR[qi + 1u], qc = W_ARR[qi + 2u];
                    uint ha = W_ARR[hi], hb = W_ARR[hi + 1u], hc = W_ARR[hi + 2u];
                    qs_my0 = (qa >> 16u) | (qb << 16u);
                    qs_my1 = (qb >> 16u) | (qc << 16u);
                    hm_my0 = (ha >> 16u) | (hb << 16u);
                    hm_my1 = (hb >> 16u) | (hc << 16u);
                    s_word = (sub4 < 3u) ? ((W_ARR[si] >> 16u) | (W_ARR[si + 1u] << 16u)) : (W_ARR[si] >> 16u);
                }
            } else {
                qs_my0 = U32_FN_NAME(q_hw + sub4 * 4u);
                qs_my1 = U32_FN_NAME(q_hw + sub4 * 4u + 2u);
                hm_my0 = U32_FN_NAME(h_hw + sub4 * 4u);
                hm_my1 = U32_FN_NAME(h_hw + sub4 * 4u + 2u);
                s_word = (sub4 < 3u) ? U32_FN_NAME(base_hw + 48u + sub4 * 2u) : U16_FN_NAME(base_hw + 54u);
            }
            uint a0 = subgroupShuffle(s_word, base_lane + 0u);
            uint a1 = subgroupShuffle(s_word, base_lane + 1u);
            uint a2 = subgroupShuffle(s_word, base_lane + 2u);
            float d = unpackHalf2x16(subgroupShuffle(s_word, base_lane + 3u)).x;

            uint tmp = a2;
            a2 = ((a0 >> 4u) & 0x0f0f0f0fu) | (((tmp >> 4u) & 0x03030303u) << 4u);
            uint a3 = ((a1 >> 4u) & 0x0f0f0f0fu) | (((tmp >> 6u) & 0x03030303u) << 4u);
            a0 = (a0 & 0x0f0f0f0fu) | ((tmp & 0x03030303u) << 4u);
            a1 = (a1 & 0x0f0f0f0fu) | (((tmp >> 2u) & 0x03030303u) << 4u);

            uint shift2 = sub4 * 2u;
            uint mask = 1u << (chunk * 4u + sub4);
            wq4[row][(sub4 * 2u + 0u) ^ swz_r] = ivec4(
                unpack4_q3k(subgroupShuffle(qs_my0, base_lane + 0u), subgroupShuffle(hm_my0, base_lane + 0u), shift2, mask),
                unpack4_q3k(subgroupShuffle(qs_my1, base_lane + 0u), subgroupShuffle(hm_my1, base_lane + 0u), shift2, mask),
                unpack4_q3k(subgroupShuffle(qs_my0, base_lane + 1u), subgroupShuffle(hm_my0, base_lane + 1u), shift2, mask),
                unpack4_q3k(subgroupShuffle(qs_my1, base_lane + 1u), subgroupShuffle(hm_my1, base_lane + 1u), shift2, mask)
            );
            wq4[row][(sub4 * 2u + 1u) ^ swz_r] = ivec4(
                unpack4_q3k(subgroupShuffle(qs_my0, base_lane + 2u), subgroupShuffle(hm_my0, base_lane + 2u), shift2, mask),
                unpack4_q3k(subgroupShuffle(qs_my1, base_lane + 2u), subgroupShuffle(hm_my1, base_lane + 2u), shift2, mask),
                unpack4_q3k(subgroupShuffle(qs_my0, base_lane + 3u), subgroupShuffle(hm_my0, base_lane + 3u), shift2, mask),
                unpack4_q3k(subgroupShuffle(qs_my1, base_lane + 3u), subgroupShuffle(hm_my1, base_lane + 3u), shift2, mask)
            );
            uint g0 = chunk * 8u + sub4 * 2u;
            uint g1 = g0 + 1u;
            uint w0_sc = g0 < 4u ? a0 : g0 < 8u ? a1 : g0 < 12u ? a2 : a3;
            uint w1_sc = g1 < 4u ? a0 : g1 < 8u ? a1 : g1 < 12u ? a2 : a3;
            ws[row][sub4 * 2u]      = d * (float((w0_sc >> ((g0 & 3u) * 8u)) & 0x3Fu) - 32.0);
            ws[row][sub4 * 2u + 1u] = d * (float((w1_sc >> ((g1 & 3u) * 8u)) & 0x3Fu) - 32.0);
#elif QTYPE == QTYPE_Q4_K
            uint block = k0 >> 8u;
            uint half_blk = (k0 >> 7u) & 1u;
            uint base_u = (grow * blocks + block) * 36u;
            uint pair = half_blk * 2u + (sub4 >> 1u);
            uint half_q = sub4 & 1u;
            uint q_base = base_u + 4u + pair * 8u + half_q * 4u;
            uint q_my0 = W_ARR[q_base + 0u];
            uint q_my1 = W_ARR[q_base + 1u];
            uint q_my2 = W_ARR[q_base + 2u];
            uint q_my3 = W_ARR[q_base + 3u];

            uint h_word = W_ARR[base_u + sub4];
            uint hdr = subgroupShuffle(h_word, base_lane + 0u);
            uint s0  = subgroupShuffle(h_word, base_lane + 1u);
            uint s1  = subgroupShuffle(h_word, base_lane + 2u);
            uint s2  = subgroupShuffle(h_word, base_lane + 3u);

            uint mate_lo = base_lane + (sub4 & 2u);
            uint mate_hi = mate_lo + 1u;
            bool high = half_q != 0u;
            wq4[row][(sub4 * 2u + 0u) ^ swz_r] = ivec4(
                pack4_nibbles(subgroupShuffle(q_my0, mate_lo), high),
                pack4_nibbles(subgroupShuffle(q_my1, mate_lo), high),
                pack4_nibbles(subgroupShuffle(q_my2, mate_lo), high),
                pack4_nibbles(subgroupShuffle(q_my3, mate_lo), high)
            );
            wq4[row][(sub4 * 2u + 1u) ^ swz_r] = ivec4(
                pack4_nibbles(subgroupShuffle(q_my0, mate_hi), high),
                pack4_nibbles(subgroupShuffle(q_my1, mate_hi), high),
                pack4_nibbles(subgroupShuffle(q_my2, mate_hi), high),
                pack4_nibbles(subgroupShuffle(q_my3, mate_hi), high)
            );

            float d = unpackHalf2x16(hdr & 0xFFFFu).x;
            float dmin = unpackHalf2x16(hdr >> 16u).x;
            uint j = half_blk * 4u + sub4;
            uint sc;
            uint mn;
            if (j < 4u) {
                sc = (s0 >> (j * 8u)) & 0x3Fu;
                mn = (s1 >> (j * 8u)) & 0x3Fu;
            } else {
                uint k = j - 4u;
                uint b8 = (s2 >> (k * 8u)) & 0xFFu;
                uint b0 = (s0 >> (k * 8u)) & 0xFFu;
                uint b4 = (s1 >> (k * 8u)) & 0xFFu;
                sc = (b8 & 0x0Fu) | ((b0 >> 6u) << 4u);
                mn = (b8 >> 4u) | ((b4 >> 6u) << 4u);
            }
            ws[row][sub4] = d * float(sc);
            wm[row][sub4] = dmin * float(mn);
#elif QTYPE == QTYPE_Q5_K
            uint block = k0 >> 8u;
            uint half_blk = (k0 >> 7u) & 1u;
            uint base_u = (grow * blocks + block) * 44u;
            uint h_word = W_ARR[base_u + sub4];
            uint hdr = subgroupShuffle(h_word, base_lane + 0u);
            uint s0  = subgroupShuffle(h_word, base_lane + 1u);
            uint s1  = subgroupShuffle(h_word, base_lane + 2u);
            uint s2  = subgroupShuffle(h_word, base_lane + 3u);

            uint qh_my0 = W_ARR[base_u + 4u + sub4 * 2u];
            uint qh_my1 = W_ARR[base_u + 4u + sub4 * 2u + 1u];
            uint qh0 = subgroupShuffle(qh_my0, base_lane + 0u);
            uint qh1 = subgroupShuffle(qh_my1, base_lane + 0u);
            uint qh2 = subgroupShuffle(qh_my0, base_lane + 1u);
            uint qh3 = subgroupShuffle(qh_my1, base_lane + 1u);
            uint qh4 = subgroupShuffle(qh_my0, base_lane + 2u);
            uint qh5 = subgroupShuffle(qh_my1, base_lane + 2u);
            uint qh6 = subgroupShuffle(qh_my0, base_lane + 3u);
            uint qh7 = subgroupShuffle(qh_my1, base_lane + 3u);

            uint pair = half_blk * 2u + (sub4 >> 1u);
            uint half_q = sub4 & 1u;
            uint ql_base = base_u + 12u + pair * 8u + half_q * 4u;
            uint ql_my0 = W_ARR[ql_base + 0u];
            uint ql_my1 = W_ARR[ql_base + 1u];
            uint ql_my2 = W_ARR[ql_base + 2u];
            uint ql_my3 = W_ARR[ql_base + 3u];

            uint mate_lo = base_lane + (sub4 & 2u);
            uint mate_hi = mate_lo + 1u;
            bool high = half_q != 0u;
            uint j = half_blk * 4u + sub4;

            wq4[row][(sub4 * 2u + 0u) ^ swz_r] = ivec4(
                pack4_q5k(subgroupShuffle(ql_my0, mate_lo), qh0, high, j),
                pack4_q5k(subgroupShuffle(ql_my1, mate_lo), qh1, high, j),
                pack4_q5k(subgroupShuffle(ql_my2, mate_lo), qh2, high, j),
                pack4_q5k(subgroupShuffle(ql_my3, mate_lo), qh3, high, j)
            );
            wq4[row][(sub4 * 2u + 1u) ^ swz_r] = ivec4(
                pack4_q5k(subgroupShuffle(ql_my0, mate_hi), qh4, high, j),
                pack4_q5k(subgroupShuffle(ql_my1, mate_hi), qh5, high, j),
                pack4_q5k(subgroupShuffle(ql_my2, mate_hi), qh6, high, j),
                pack4_q5k(subgroupShuffle(ql_my3, mate_hi), qh7, high, j)
            );

            float d = unpackHalf2x16(hdr & 0xFFFFu).x;
            float dmin = unpackHalf2x16(hdr >> 16u).x;
            uint sc;
            uint mn;
            if (j < 4u) {
                sc = (s0 >> (j * 8u)) & 0x3Fu;
                mn = (s1 >> (j * 8u)) & 0x3Fu;
            } else {
                uint k = j - 4u;
                uint b8 = (s2 >> (k * 8u)) & 0xFFu;
                uint b0 = (s0 >> (k * 8u)) & 0xFFu;
                uint b4 = (s1 >> (k * 8u)) & 0xFFu;
                sc = (b8 & 0x0Fu) | ((b0 >> 6u) << 4u);
                mn = (b8 >> 4u) | ((b4 >> 6u) << 4u);
            }
            ws[row][sub4] = d * float(sc);
            wm[row][sub4] = dmin * float(mn);
#elif QTYPE == QTYPE_Q6_K
            uint block = k0 >> 8u;
            uint n = (k0 >> 7u) & 1u;
            uint base_hw = (grow * blocks + block) * 105u;
            uint ql_hw = base_hw + n * 32u + sub4 * 8u;
            uint ql0 = U32_FN_NAME(ql_hw + 0u);
            uint ql1 = U32_FN_NAME(ql_hw + 2u);
            uint ql2 = U32_FN_NAME(ql_hw + 4u);
            uint ql3 = U32_FN_NAME(ql_hw + 6u);

            uint qh_my0 = U32_FN_NAME(base_hw + 64u + n * 16u + sub4 * 4u);
            uint qh_my1 = U32_FN_NAME(base_hw + 64u + n * 16u + sub4 * 4u + 2u);
            uint hpart = sub4 & 1u;
            uint qh0 = subgroupShuffle(qh_my0, base_lane + hpart * 2u);
            uint qh1 = subgroupShuffle(qh_my1, base_lane + hpart * 2u);
            uint qh2 = subgroupShuffle(qh_my0, base_lane + hpart * 2u + 1u);
            uint qh3 = subgroupShuffle(qh_my1, base_lane + hpart * 2u + 1u);

            uint qh_sh0 = (sub4 >> 1u) * 2u;
            uint qh_sh1 = 4u + qh_sh0;
            wq4[row][sub4 ^ swz_r] = ivec4(
                unpack4_q6k(ql0, qh0, false, qh_sh0),
                unpack4_q6k(ql1, qh1, false, qh_sh0),
                unpack4_q6k(ql2, qh2, false, qh_sh0),
                unpack4_q6k(ql3, qh3, false, qh_sh0)
            );
            wq4[row][(4u + sub4) ^ swz_r] = ivec4(
                unpack4_q6k(ql0, qh0, true, qh_sh1),
                unpack4_q6k(ql1, qh1, true, qh_sh1),
                unpack4_q6k(ql2, qh2, true, qh_sh1),
                unpack4_q6k(ql3, qh3, true, qh_sh1)
            );

            uint sc_my = (sub4 < 2u) ? U32_FN_NAME(base_hw + 96u + n * 4u + sub4 * 2u)
                                     : U16_FN_NAME(base_hw + 104u);
            uint sc_lo = subgroupShuffle(sc_my, base_lane + 0u);
            uint sc_hi = subgroupShuffle(sc_my, base_lane + 1u);
            float d = unpackHalf2x16(subgroupShuffle(sc_my, base_lane + 2u)).x;
            ws[row][sub4]      = d * float(bitfieldExtract(int(sc_lo), int(sub4 * 8u), 8));
            ws[row][4u + sub4] = d * float(bitfieldExtract(int(sc_hi), int(sub4 * 8u), 8));
#elif QTYPE == QTYPE_IQ4_XS
            uint block = k0 >> 8u;
            uint sub = ((k0 & 255u) >> 5u) + sub4;
            uint base_u = (grow * blocks + block) * 34u;
            uint qword = base_u + 2u + sub * 4u;
            uint u0 = W_ARR[qword + 0u];
            uint u1 = W_ARR[qword + 1u];
            uint u2 = W_ARR[qword + 2u];
            uint u3 = W_ARR[qword + 3u];
            wq4[row][(sub4 * 2u + 0u) ^ swz_r] = ivec4(
                pack4_nibbles_lo(u0),
                pack4_nibbles_lo(u1),
                pack4_nibbles_lo(u2),
                pack4_nibbles_lo(u3)
            );
            wq4[row][(sub4 * 2u + 1u) ^ swz_r] = ivec4(
                pack4_nibbles_hi(u0),
                pack4_nibbles_hi(u1),
                pack4_nibbles_hi(u2),
                pack4_nibbles_hi(u3)
            );
            uint h_my = (sub4 < 2u) ? W_ARR[base_u + sub4] : 0u;
            uint hdr0 = subgroupShuffle(h_my, base_lane + 0u);
            uint hdr1 = subgroupShuffle(h_my, base_lane + 1u);
            float d = unpackHalf2x16(hdr0 & 0xFFFFu).x;
            uint sh = hdr0 >> 16u;
            uint sl = (hdr1 >> ((sub >> 1u) * 8u)) & 0xFFu;
            uint ls = ((sl >> (4u * (sub & 1u))) & 0x0Fu)
                    | (((sh >> (2u * sub)) & 0x03u) << 4u);
            ws[row][sub4] = d * (float(ls) - 32.0);
#elif QTYPE == QTYPE_Q8_0
            uint blk = (k0 >> 5u) + sub4;
            uint base_hw = (grow * blocks + blk) * 17u;
            uint q_hw = base_hw + 1u;
            wq4[row][(sub4 * 2u + 0u) ^ swz_r] = ivec4(
                int(U32_FN_NAME(q_hw + 0u)),
                int(U32_FN_NAME(q_hw + 2u)),
                int(U32_FN_NAME(q_hw + 4u)),
                int(U32_FN_NAME(q_hw + 6u))
            );
            wq4[row][(sub4 * 2u + 1u) ^ swz_r] = ivec4(
                int(U32_FN_NAME(q_hw + 8u)),
                int(U32_FN_NAME(q_hw + 10u)),
                int(U32_FN_NAME(q_hw + 12u)),
                int(U32_FN_NAME(q_hw + 14u))
            );
            ws[row][sub4] = unpackHalf2x16(U16_FN_NAME(base_hw)).x;
#endif
        } else {
            wq4[row][(sub4 * 2u + 0u) ^ swz_r] = ivec4(0);
            wq4[row][(sub4 * 2u + 1u) ^ swz_r] = ivec4(0);
#if GROUPS_8
            ws[row][sub4 * 2u] = 0.0;
            ws[row][sub4 * 2u + 1u] = 0.0;
#else
            ws[row][sub4] = 0.0;
#endif
#if HAS_MIN
            wm[row][sub4] = 0.0;
#endif
        }
    }
}

#if defined(T_STEP) && !defined(ACCUM_TILE)
#ifndef T_COLS
#define T_COLS 4
#endif
#define DOT4_MOE(a, b) (dotPacked4x8EXT((a).x, (b).x) + dotPacked4x8EXT((a).y, (b).y) + dotPacked4x8EXT((a).z, (b).z) + dotPacked4x8EXT((a).w, (b).w))
#if GROUPS_8
#if T_COLS == 1
#define ACCUM_TILE(A00,A01,A02,A03,A10,A11,A12,A13,A20,A21,A22,A23,A30,A31,A32,A33) \
    for (uint g = 0u; g < 8u; ++g) { \
        uint w_col = g ^ (tx & 7u); \
        uint x_col0 = g ^ (ty & 7u); \
        ivec4 x0 = xq_s4[ty][x_col0]; \
        int s00 = DOT4_MOE(wq4[tx + 0u][w_col], x0); \
        int s10 = DOT4_MOE(wq4[tx + 16u][w_col], x0); \
        int s20 = DOT4_MOE(wq4[tx + 32u][w_col], x0); \
        int s30 = DOT4_MOE(wq4[tx + 48u][w_col], x0); \
        float xs0 = xs[ty][g >> 1u]; \
        A00 = fma(float(s00), ws[tx + 0u][g] * xs0, A00); \
        A10 = fma(float(s10), ws[tx + 16u][g] * xs0, A10); \
        A20 = fma(float(s20), ws[tx + 32u][g] * xs0, A20); \
        A30 = fma(float(s30), ws[tx + 48u][g] * xs0, A30); \
    }
#elif T_COLS == 2
#define ACCUM_TILE(A00,A01,A02,A03,A10,A11,A12,A13,A20,A21,A22,A23,A30,A31,A32,A33) \
    for (uint g = 0u; g < 8u; ++g) { \
        uint w_col = g ^ (tx & 7u); \
        uint x_col0 = g ^ (ty & 7u); \
        uint x_col1 = g ^ ((ty + T_STEP) & 7u); \
        ivec4 w0 = wq4[tx + 0u][w_col], w1 = wq4[tx + 16u][w_col]; \
        ivec4 w2 = wq4[tx + 32u][w_col], w3 = wq4[tx + 48u][w_col]; \
        ivec4 x0 = xq_s4[ty + 0u * T_STEP][x_col0], x1 = xq_s4[ty + 1u * T_STEP][x_col1]; \
        int s00 = DOT4_MOE(w0, x0), s01 = DOT4_MOE(w0, x1); \
        int s10 = DOT4_MOE(w1, x0), s11 = DOT4_MOE(w1, x1); \
        int s20 = DOT4_MOE(w2, x0), s21 = DOT4_MOE(w2, x1); \
        int s30 = DOT4_MOE(w3, x0), s31 = DOT4_MOE(w3, x1); \
        uint xi = g >> 1u; \
        float ws0 = ws[tx + 0u][g], ws1 = ws[tx + 16u][g], ws2 = ws[tx + 32u][g], ws3 = ws[tx + 48u][g]; \
        float xs0 = xs[ty + 0u * T_STEP][xi], xs1 = xs[ty + 1u * T_STEP][xi]; \
        A00 = fma(float(s00), ws0 * xs0, A00); A01 = fma(float(s01), ws0 * xs1, A01); \
        A10 = fma(float(s10), ws1 * xs0, A10); A11 = fma(float(s11), ws1 * xs1, A11); \
        A20 = fma(float(s20), ws2 * xs0, A20); A21 = fma(float(s21), ws2 * xs1, A21); \
        A30 = fma(float(s30), ws3 * xs0, A30); A31 = fma(float(s31), ws3 * xs1, A31); \
    }
#else
#define ACCUM_TILE(A00,A01,A02,A03,A10,A11,A12,A13,A20,A21,A22,A23,A30,A31,A32,A33) \
    for (uint g = 0u; g < 8u; ++g) { \
        uint w_col = g ^ (tx & 7u); \
        uint x_col0 = g ^ (ty & 7u); \
        uint x_col1 = g ^ ((ty + T_STEP) & 7u); \
        ivec4 w0 = wq4[tx + 0u][w_col], w1 = wq4[tx + 16u][w_col]; \
        ivec4 w2 = wq4[tx + 32u][w_col], w3 = wq4[tx + 48u][w_col]; \
        ivec4 x0 = xq_s4[ty + 0u * T_STEP][x_col0], x1 = xq_s4[ty + 1u * T_STEP][x_col1]; \
        ivec4 x2 = xq_s4[ty + 2u * T_STEP][x_col0], x3 = xq_s4[ty + 3u * T_STEP][x_col1]; \
        int s00 = DOT4_MOE(w0, x0), s01 = DOT4_MOE(w0, x1), s02 = DOT4_MOE(w0, x2), s03 = DOT4_MOE(w0, x3); \
        int s10 = DOT4_MOE(w1, x0), s11 = DOT4_MOE(w1, x1), s12 = DOT4_MOE(w1, x2), s13 = DOT4_MOE(w1, x3); \
        int s20 = DOT4_MOE(w2, x0), s21 = DOT4_MOE(w2, x1), s22 = DOT4_MOE(w2, x2), s23 = DOT4_MOE(w2, x3); \
        int s30 = DOT4_MOE(w3, x0), s31 = DOT4_MOE(w3, x1), s32 = DOT4_MOE(w3, x2), s33 = DOT4_MOE(w3, x3); \
        uint xi = g >> 1u; \
        float ws0 = ws[tx + 0u][g], ws1 = ws[tx + 16u][g], ws2 = ws[tx + 32u][g], ws3 = ws[tx + 48u][g]; \
        float xs0 = xs[ty + 0u * T_STEP][xi], xs1 = xs[ty + 1u * T_STEP][xi]; \
        float xs2 = xs[ty + 2u * T_STEP][xi], xs3 = xs[ty + 3u * T_STEP][xi]; \
        A00 = fma(float(s00), ws0 * xs0, A00); A01 = fma(float(s01), ws0 * xs1, A01); A02 = fma(float(s02), ws0 * xs2, A02); A03 = fma(float(s03), ws0 * xs3, A03); \
        A10 = fma(float(s10), ws1 * xs0, A10); A11 = fma(float(s11), ws1 * xs1, A11); A12 = fma(float(s12), ws1 * xs2, A12); A13 = fma(float(s13), ws1 * xs3, A13); \
        A20 = fma(float(s20), ws2 * xs0, A20); A21 = fma(float(s21), ws2 * xs1, A21); A22 = fma(float(s22), ws2 * xs2, A22); A23 = fma(float(s23), ws2 * xs3, A23); \
        A30 = fma(float(s30), ws3 * xs0, A30); A31 = fma(float(s31), ws3 * xs1, A31); A32 = fma(float(s32), ws3 * xs2, A32); A33 = fma(float(s33), ws3 * xs3, A33); \
    }
#endif
#elif HAS_MIN
#if T_COLS == 1
#define ACCUM_TILE(A00,A01,A02,A03,A10,A11,A12,A13,A20,A21,A22,A23,A30,A31,A32,A33) \
    for (uint s = 0u; s < 4u; ++s) { \
        int s00 = 0, s10 = 0, s20 = 0, s30 = 0; \
        for (uint k = 0u; k < 2u; ++k) { \
            uint g = s * 2u + k; \
            uint w_col = g ^ (tx & 7u); \
            uint x_col0 = g ^ (ty & 7u); \
            ivec4 x0 = xq_s4[ty][x_col0]; \
            s00 += DOT4_MOE(wq4[tx + 0u][w_col], x0); \
            s10 += DOT4_MOE(wq4[tx + 16u][w_col], x0); \
            s20 += DOT4_MOE(wq4[tx + 32u][w_col], x0); \
            s30 += DOT4_MOE(wq4[tx + 48u][w_col], x0); \
        } \
        float xs0 = xs[ty][s], xm0 = xsum[ty][s]; \
        A00 = fma(float(s00), ws[tx + 0u][s] * xs0, fma(-wm[tx + 0u][s], xm0, A00)); \
        A10 = fma(float(s10), ws[tx + 16u][s] * xs0, fma(-wm[tx + 16u][s], xm0, A10)); \
        A20 = fma(float(s20), ws[tx + 32u][s] * xs0, fma(-wm[tx + 32u][s], xm0, A20)); \
        A30 = fma(float(s30), ws[tx + 48u][s] * xs0, fma(-wm[tx + 48u][s], xm0, A30)); \
    }
#elif T_COLS == 2
#define ACCUM_TILE(A00,A01,A02,A03,A10,A11,A12,A13,A20,A21,A22,A23,A30,A31,A32,A33) \
    for (uint s = 0u; s < 4u; ++s) { \
        int s00 = 0, s01 = 0, s10 = 0, s11 = 0, s20 = 0, s21 = 0, s30 = 0, s31 = 0; \
        for (uint k = 0u; k < 2u; ++k) { \
            uint g = s * 2u + k; \
            uint w_col = g ^ (tx & 7u); \
            uint x_col0 = g ^ (ty & 7u); \
            uint x_col1 = g ^ ((ty + T_STEP) & 7u); \
            ivec4 w0 = wq4[tx + 0u][w_col], w1 = wq4[tx + 16u][w_col]; \
            ivec4 w2 = wq4[tx + 32u][w_col], w3 = wq4[tx + 48u][w_col]; \
            ivec4 x0 = xq_s4[ty + 0u * T_STEP][x_col0], x1 = xq_s4[ty + 1u * T_STEP][x_col1]; \
            s00 += DOT4_MOE(w0, x0); s01 += DOT4_MOE(w0, x1); \
            s10 += DOT4_MOE(w1, x0); s11 += DOT4_MOE(w1, x1); \
            s20 += DOT4_MOE(w2, x0); s21 += DOT4_MOE(w2, x1); \
            s30 += DOT4_MOE(w3, x0); s31 += DOT4_MOE(w3, x1); \
        } \
        float ws0 = ws[tx + 0u][s], ws1 = ws[tx + 16u][s], ws2 = ws[tx + 32u][s], ws3 = ws[tx + 48u][s]; \
        float wm0 = wm[tx + 0u][s], wm1 = wm[tx + 16u][s], wm2 = wm[tx + 32u][s], wm3 = wm[tx + 48u][s]; \
        float xs0 = xs[ty + 0u * T_STEP][s], xs1 = xs[ty + 1u * T_STEP][s]; \
        float xm0 = xsum[ty + 0u * T_STEP][s], xm1 = xsum[ty + 1u * T_STEP][s]; \
        A00 = fma(float(s00), ws0 * xs0, fma(-wm0, xm0, A00)); A01 = fma(float(s01), ws0 * xs1, fma(-wm0, xm1, A01)); \
        A10 = fma(float(s10), ws1 * xs0, fma(-wm1, xm0, A10)); A11 = fma(float(s11), ws1 * xs1, fma(-wm1, xm1, A11)); \
        A20 = fma(float(s20), ws2 * xs0, fma(-wm2, xm0, A20)); A21 = fma(float(s21), ws2 * xs1, fma(-wm2, xm1, A21)); \
        A30 = fma(float(s30), ws3 * xs0, fma(-wm3, xm0, A30)); A31 = fma(float(s31), ws3 * xs1, fma(-wm3, xm1, A31)); \
    }
#else
#define ACCUM_TILE(A00,A01,A02,A03,A10,A11,A12,A13,A20,A21,A22,A23,A30,A31,A32,A33) \
    for (uint s = 0u; s < 4u; ++s) { \
        int s00 = 0, s01 = 0, s02 = 0, s03 = 0; \
        int s10 = 0, s11 = 0, s12 = 0, s13 = 0; \
        int s20 = 0, s21 = 0, s22 = 0, s23 = 0; \
        int s30 = 0, s31 = 0, s32 = 0, s33 = 0; \
        for (uint k = 0u; k < 2u; ++k) { \
            uint g = s * 2u + k; \
            uint w_col = g ^ (tx & 7u); \
            uint x_col0 = g ^ (ty & 7u); \
            uint x_col1 = g ^ ((ty + T_STEP) & 7u); \
            ivec4 w0 = wq4[tx + 0u][w_col], w1 = wq4[tx + 16u][w_col]; \
            ivec4 w2 = wq4[tx + 32u][w_col], w3 = wq4[tx + 48u][w_col]; \
            ivec4 x0 = xq_s4[ty + 0u * T_STEP][x_col0], x1 = xq_s4[ty + 1u * T_STEP][x_col1]; \
            ivec4 x2 = xq_s4[ty + 2u * T_STEP][x_col0], x3 = xq_s4[ty + 3u * T_STEP][x_col1]; \
            s00 += DOT4_MOE(w0, x0); s01 += DOT4_MOE(w0, x1); s02 += DOT4_MOE(w0, x2); s03 += DOT4_MOE(w0, x3); \
            s10 += DOT4_MOE(w1, x0); s11 += DOT4_MOE(w1, x1); s12 += DOT4_MOE(w1, x2); s13 += DOT4_MOE(w1, x3); \
            s20 += DOT4_MOE(w2, x0); s21 += DOT4_MOE(w2, x1); s22 += DOT4_MOE(w2, x2); s23 += DOT4_MOE(w2, x3); \
            s30 += DOT4_MOE(w3, x0); s31 += DOT4_MOE(w3, x1); s32 += DOT4_MOE(w3, x2); s33 += DOT4_MOE(w3, x3); \
        } \
        float ws0 = ws[tx + 0u][s], ws1 = ws[tx + 16u][s], ws2 = ws[tx + 32u][s], ws3 = ws[tx + 48u][s]; \
        float wm0 = wm[tx + 0u][s], wm1 = wm[tx + 16u][s], wm2 = wm[tx + 32u][s], wm3 = wm[tx + 48u][s]; \
        float xs0 = xs[ty + 0u * T_STEP][s], xs1 = xs[ty + 1u * T_STEP][s], xs2 = xs[ty + 2u * T_STEP][s], xs3 = xs[ty + 3u * T_STEP][s]; \
        float xm0 = xsum[ty + 0u * T_STEP][s], xm1 = xsum[ty + 1u * T_STEP][s], xm2 = xsum[ty + 2u * T_STEP][s], xm3 = xsum[ty + 3u * T_STEP][s]; \
        A00 = fma(float(s00), ws0 * xs0, fma(-wm0, xm0, A00)); A01 = fma(float(s01), ws0 * xs1, fma(-wm0, xm1, A01)); \
        A02 = fma(float(s02), ws0 * xs2, fma(-wm0, xm2, A02)); A03 = fma(float(s03), ws0 * xs3, fma(-wm0, xm3, A03)); \
        A10 = fma(float(s10), ws1 * xs0, fma(-wm1, xm0, A10)); A11 = fma(float(s11), ws1 * xs1, fma(-wm1, xm1, A11)); \
        A12 = fma(float(s12), ws1 * xs2, fma(-wm1, xm2, A12)); A13 = fma(float(s13), ws1 * xs3, fma(-wm1, xm3, A13)); \
        A20 = fma(float(s20), ws2 * xs0, fma(-wm2, xm0, A20)); A21 = fma(float(s21), ws2 * xs1, fma(-wm2, xm1, A21)); \
        A22 = fma(float(s22), ws2 * xs2, fma(-wm2, xm2, A22)); A23 = fma(float(s23), ws2 * xs3, fma(-wm2, xm3, A23)); \
        A30 = fma(float(s30), ws3 * xs0, fma(-wm3, xm0, A30)); A31 = fma(float(s31), ws3 * xs1, fma(-wm3, xm1, A31)); \
        A32 = fma(float(s32), ws3 * xs2, fma(-wm3, xm2, A32)); A33 = fma(float(s33), ws3 * xs3, fma(-wm3, xm3, A33)); \
    }
#endif
#else
#if T_COLS == 1
#define ACCUM_TILE(A00,A01,A02,A03,A10,A11,A12,A13,A20,A21,A22,A23,A30,A31,A32,A33) \
    for (uint s = 0u; s < 4u; ++s) { \
        int s00 = 0, s10 = 0, s20 = 0, s30 = 0; \
        for (uint k = 0u; k < 2u; ++k) { \
            uint g = s * 2u + k; \
            uint w_col = g ^ (tx & 7u); \
            uint x_col0 = g ^ (ty & 7u); \
            ivec4 x0 = xq_s4[ty][x_col0]; \
            s00 += DOT4_MOE(wq4[tx + 0u][w_col], x0); \
            s10 += DOT4_MOE(wq4[tx + 16u][w_col], x0); \
            s20 += DOT4_MOE(wq4[tx + 32u][w_col], x0); \
            s30 += DOT4_MOE(wq4[tx + 48u][w_col], x0); \
        } \
        float xs0 = xs[ty][s]; \
        A00 = fma(float(s00), ws[tx + 0u][s] * xs0, A00); \
        A10 = fma(float(s10), ws[tx + 16u][s] * xs0, A10); \
        A20 = fma(float(s20), ws[tx + 32u][s] * xs0, A20); \
        A30 = fma(float(s30), ws[tx + 48u][s] * xs0, A30); \
    }
#elif T_COLS == 2
#define ACCUM_TILE(A00,A01,A02,A03,A10,A11,A12,A13,A20,A21,A22,A23,A30,A31,A32,A33) \
    for (uint s = 0u; s < 4u; ++s) { \
        int s00 = 0, s01 = 0, s10 = 0, s11 = 0, s20 = 0, s21 = 0, s30 = 0, s31 = 0; \
        for (uint k = 0u; k < 2u; ++k) { \
            uint g = s * 2u + k; \
            uint w_col = g ^ (tx & 7u); \
            uint x_col0 = g ^ (ty & 7u); \
            uint x_col1 = g ^ ((ty + T_STEP) & 7u); \
            ivec4 w0 = wq4[tx + 0u][w_col], w1 = wq4[tx + 16u][w_col]; \
            ivec4 w2 = wq4[tx + 32u][w_col], w3 = wq4[tx + 48u][w_col]; \
            ivec4 x0 = xq_s4[ty + 0u * T_STEP][x_col0], x1 = xq_s4[ty + 1u * T_STEP][x_col1]; \
            s00 += DOT4_MOE(w0, x0); s01 += DOT4_MOE(w0, x1); \
            s10 += DOT4_MOE(w1, x0); s11 += DOT4_MOE(w1, x1); \
            s20 += DOT4_MOE(w2, x0); s21 += DOT4_MOE(w2, x1); \
            s30 += DOT4_MOE(w3, x0); s31 += DOT4_MOE(w3, x1); \
        } \
        float ws0 = ws[tx + 0u][s], ws1 = ws[tx + 16u][s], ws2 = ws[tx + 32u][s], ws3 = ws[tx + 48u][s]; \
        float xs0 = xs[ty + 0u * T_STEP][s], xs1 = xs[ty + 1u * T_STEP][s]; \
        A00 = fma(float(s00), ws0 * xs0, A00); A01 = fma(float(s01), ws0 * xs1, A01); \
        A10 = fma(float(s10), ws1 * xs0, A10); A11 = fma(float(s11), ws1 * xs1, A11); \
        A20 = fma(float(s20), ws2 * xs0, A20); A21 = fma(float(s21), ws2 * xs1, A21); \
        A30 = fma(float(s30), ws3 * xs0, A30); A31 = fma(float(s31), ws3 * xs1, A31); \
    }
#else
#define ACCUM_TILE(A00,A01,A02,A03,A10,A11,A12,A13,A20,A21,A22,A23,A30,A31,A32,A33) \
    for (uint s = 0u; s < 4u; ++s) { \
        int s00 = 0, s01 = 0, s02 = 0, s03 = 0; \
        int s10 = 0, s11 = 0, s12 = 0, s13 = 0; \
        int s20 = 0, s21 = 0, s22 = 0, s23 = 0; \
        int s30 = 0, s31 = 0, s32 = 0, s33 = 0; \
        for (uint k = 0u; k < 2u; ++k) { \
            uint g = s * 2u + k; \
            uint w_col = g ^ (tx & 7u); \
            uint x_col0 = g ^ (ty & 7u); \
            uint x_col1 = g ^ ((ty + T_STEP) & 7u); \
            ivec4 w0 = wq4[tx + 0u][w_col], w1 = wq4[tx + 16u][w_col]; \
            ivec4 w2 = wq4[tx + 32u][w_col], w3 = wq4[tx + 48u][w_col]; \
            ivec4 x0 = xq_s4[ty + 0u * T_STEP][x_col0], x1 = xq_s4[ty + 1u * T_STEP][x_col1]; \
            ivec4 x2 = xq_s4[ty + 2u * T_STEP][x_col0], x3 = xq_s4[ty + 3u * T_STEP][x_col1]; \
            s00 += DOT4_MOE(w0, x0); s01 += DOT4_MOE(w0, x1); s02 += DOT4_MOE(w0, x2); s03 += DOT4_MOE(w0, x3); \
            s10 += DOT4_MOE(w1, x0); s11 += DOT4_MOE(w1, x1); s12 += DOT4_MOE(w1, x2); s13 += DOT4_MOE(w1, x3); \
            s20 += DOT4_MOE(w2, x0); s21 += DOT4_MOE(w2, x1); s22 += DOT4_MOE(w2, x2); s23 += DOT4_MOE(w2, x3); \
            s30 += DOT4_MOE(w3, x0); s31 += DOT4_MOE(w3, x1); s32 += DOT4_MOE(w3, x2); s33 += DOT4_MOE(w3, x3); \
        } \
        float ws0 = ws[tx + 0u][s], ws1 = ws[tx + 16u][s], ws2 = ws[tx + 32u][s], ws3 = ws[tx + 48u][s]; \
        float xs0 = xs[ty + 0u * T_STEP][s], xs1 = xs[ty + 1u * T_STEP][s], xs2 = xs[ty + 2u * T_STEP][s], xs3 = xs[ty + 3u * T_STEP][s]; \
        A00 = fma(float(s00), ws0 * xs0, A00); A01 = fma(float(s01), ws0 * xs1, A01); A02 = fma(float(s02), ws0 * xs2, A02); A03 = fma(float(s03), ws0 * xs3, A03); \
        A10 = fma(float(s10), ws1 * xs0, A10); A11 = fma(float(s11), ws1 * xs1, A11); A12 = fma(float(s12), ws1 * xs2, A12); A13 = fma(float(s13), ws1 * xs3, A13); \
        A20 = fma(float(s20), ws2 * xs0, A20); A21 = fma(float(s21), ws2 * xs1, A21); A22 = fma(float(s22), ws2 * xs2, A22); A23 = fma(float(s23), ws2 * xs3, A23); \
        A30 = fma(float(s30), ws3 * xs0, A30); A31 = fma(float(s31), ws3 * xs1, A31); A32 = fma(float(s32), ws3 * xs2, A32); A33 = fma(float(s33), ws3 * xs3, A33); \
    }
#endif
#endif
#endif
