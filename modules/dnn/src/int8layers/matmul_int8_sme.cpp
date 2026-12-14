// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

// Built with the SME flags only when CMake found SME support. Everything here runs in streaming
// mode, so no NEON code and no library calls are allowed inside these functions.

#include "matmul_int8_sme.hpp"

#if defined(CV_DNN_HAVE_SME_INT8)
#include <opencv2/core/utility.hpp>
#include <arm_sme.h>

namespace cv { namespace dnn { namespace sme_int8 {

__arm_locally_streaming static int vectorLengthImpl()
{
    return (int)svcntw();
}

bool available()
{
    // checked on each call, so setUseOptimized() turns it off and on like CV_CPU_DISPATCH
    if (!checkHardwareSupport(CPU_SME))
        return false;
    static const bool vl16 = vectorLengthImpl() == 16;  // fixed by the hardware
    return vl16;
}

#define CV_SME_READ(i) svint32_t s##i = svread_hor_za32_s32_m(svundef_s32(), pt, T, r + i);
#define CV_SME_ZP(i) s##i = svadd_s32_x(pt, s##i, cz);
#define CV_SME_CORR(i) s##i = svmla_n_s32_x(pt, s##i, corr, rt[r + i]);
#define CV_SME_CVT(i) svfloat32_t f##i = svcvt_f32_s32_x(pt, s##i);
#define CV_SME_MUL(i) f##i = svmul_f32_x(pt, f##i, sc);
#define CV_SME_ADD(i) f##i = svadd_f32_x(pt, f##i, bi);
#define CV_SME_STF(i) svst1_f32(pv, (float*)o.Y + ro[r + i] + co, f##i);
#define CV_SME_STI(i) svst1_s32(pv, (int*)o.Y + ro[r + i] + co, s##i);
#define CV_SME_ROWS8(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)

// Writes up to 16 rows of ZA tile T, the sums for panel p from row row0, in the output format.
template<int T, bool FLOAT>
static inline void storeTile(const Output& o, int row0, int p) __arm_streaming __arm_in("za")
{
    const int n = p * 16, nrows = o.M - row0 < 16 ? o.M - row0 : 16;
    const svbool_t pt = svptrue_b32(), pv = svwhilelt_b32(0, o.N - n);
    const svint32_t cz = svmul_n_s32_x(pt, svld1_s32(pv, o.colsum + n), -o.zp);
    const svint32_t corr = o.corr ? svld1_s32(pv, o.corr + n) : svdup_n_s32(0);
    const svfloat32_t sc = FLOAT ? svld1_f32(pv, o.scale + n) : svdup_n_f32(0.f);
    const svfloat32_t bi = FLOAT ? svld1_f32(pv, o.bias + n) : svdup_n_f32(0.f);
    const int* rt = o.corr ? o.rowterm + row0 : nullptr;
    const size_t* ro = o.rowOfs + row0;
    const size_t co = o.colOfs[p];
    int r = 0;
    // 8 rows at a time, step by step: the streaming unit runs in order and stalls on one row's
    // chain
    for (; r + 8 <= nrows; r += 8)
    {
        CV_SME_ROWS8(CV_SME_READ)
        CV_SME_ROWS8(CV_SME_ZP)
        if (o.corr) { CV_SME_ROWS8(CV_SME_CORR) }
        if constexpr (FLOAT)
        {
            CV_SME_ROWS8(CV_SME_CVT)
            CV_SME_ROWS8(CV_SME_MUL)
            CV_SME_ROWS8(CV_SME_ADD)
            CV_SME_ROWS8(CV_SME_STF)
        }
        else
        {
            CV_SME_ROWS8(CV_SME_STI)
        }
    }
    for (; r < nrows; r++)
    {
        CV_SME_READ(0)
        CV_SME_ZP(0)
        if (o.corr) { CV_SME_CORR(0) }
        if constexpr (FLOAT)
        {
            CV_SME_CVT(0) CV_SME_MUL(0) CV_SME_ADD(0) CV_SME_STF(0)
        }
        else
        {
            CV_SME_STI(0)
        }
    }
}


#define CV_SC_READ(i) svint32_t s##i = svread_hor_za32_s32_m(svundef_s32(), pt, T, r + i);
#define CV_SC_BIAS(i) s##i = svadd_s32_x(pt, s##i, bias);
#define CV_SC_ST32(i) svst1_s32(plo, (int*)o.Y + ro[r + i] + c0, s##i); \
                      svst1_s32(phi, (int*)o.Y + (ro[r + i] + c1), s##i);
#define CV_SC_CVT(i) svfloat32_t f##i = svcvt_f32_s32_x(pt, s##i);
#define CV_SC_FMA(i) f##i = svmla_f32_x(pt, zf, f##i, sc);
#define CV_SC_RLD(i) svint32_t q##i = U8 \
    ? svorr_s32_x(pt, svld1ub_s32(plo, rb + ro[r + i] + c0), \
                      svld1ub_s32(phi, rb + (ro[r + i] + c1))) \
    : svorr_s32_x(pt, svld1sb_s32(plo, (const int8_t*)rb + ro[r + i] + c0), \
                      svld1sb_s32(phi, (const int8_t*)rb + (ro[r + i] + c1)));
#define CV_SC_RADD(i) f##i = svadd_f32_x(pt, f##i, svsub_f32_x(pt, svcvt_f32_s32_x(pt, q##i), zf));
#define CV_SC_RND(i) s##i = svcvt_s32_f32_x(pt, svrintn_f32_x(pt, f##i));
#define CV_SC_CLAMP(i) s##i = svmin_n_s32_x(pt, svmax_n_s32_x(pt, s##i, lo), hi);
// the table index is the low byte of each lane, and only that byte is stored; out of range gives 0
#define CV_SC_LUT(i) { \
    const svuint8_t x = svreinterpret_u8_s32(U8 ? s##i : svadd_n_s32_x(pt, s##i, 128)); \
    s##i = svreinterpret_s32_u8(svorr_u8_x(pb, svtbl2_u8(tlo, x), \
                                           svtbl2_u8(thi, svsub_n_u8_x(pb, x, 128)))); }
#define CV_SC_ST8(i) svst1b_s32(plo, (int8_t*)o.Y + ro[r + i] + c0, s##i); \
                     svst1b_s32(phi, (int8_t*)o.Y + (ro[r + i] + c1), s##i);

// Conv store of tile T: the 16 channels of panel p go to two 8-channel blocks, so each row is
// written with two predicated stores. Same float steps as the NEON kernel: fma, round to even.
template<int T, bool INT32, bool U8>
static inline void storeConv(const ConvOutput& o, int row0, int p) __arm_streaming __arm_in("za")
{
    const int n = p * 16, nrows = o.M - row0 < 16 ? o.M - row0 : 16;
    const svbool_t pt = svptrue_b32(), pv = svwhilelt_b32(0, o.N - n), p8 = svwhilelt_b32(0, 8);
    const svbool_t plo = svand_b_z(pt, pv, p8), phi = svbic_b_z(pt, pv, p8);
    const svint32_t bias = svld1_s32(pv, o.bias + n);
    const svfloat32_t sc = INT32 ? svdup_n_f32(0.f) : svld1_f32(pv, o.scale + n);
    const svfloat32_t zf = svdup_n_f32((float)o.zp);
    const int lo = U8 ? 0 : -128, hi = U8 ? 255 : 127;
    const uint8_t* rb = (const uint8_t*)o.R;
    const size_t* ro = o.rowOfs + row0;
    const svbool_t pb = svptrue_b8();
    const uint8_t* lut = (const uint8_t*)o.lut;
    const svuint8x2_t tlo = lut ? svcreate2_u8(svld1_u8(pb, lut), svld1_u8(pb, lut + 64))
                                : svundef2_u8();
    const svuint8x2_t thi = lut ? svcreate2_u8(svld1_u8(pb, lut + 128), svld1_u8(pb, lut + 192))
                                : svundef2_u8();
    // the high half starts at lane 8, so its base is moved back by 8
    const size_t c0 = o.colOfs[2 * p], c1 = o.colOfs[2 * p + 1] - 8;
    int r = 0;
    for (; r + 8 <= nrows; r += 8)
    {
        CV_SME_ROWS8(CV_SC_READ)
        CV_SME_ROWS8(CV_SC_BIAS)
        if constexpr (INT32)
        {
            CV_SME_ROWS8(CV_SC_ST32)
        }
        else
        {
            CV_SME_ROWS8(CV_SC_CVT)
            CV_SME_ROWS8(CV_SC_FMA)
            if (rb)
            {
                CV_SME_ROWS8(CV_SC_RLD)
                CV_SME_ROWS8(CV_SC_RADD)
            }
            CV_SME_ROWS8(CV_SC_RND)
            CV_SME_ROWS8(CV_SC_CLAMP)
            if (o.lut) { CV_SME_ROWS8(CV_SC_LUT) }
            CV_SME_ROWS8(CV_SC_ST8)
        }
    }
    for (; r < nrows; r++)
    {
        CV_SC_READ(0)
        CV_SC_BIAS(0)
        if constexpr (INT32)
        {
            CV_SC_ST32(0)
        }
        else
        {
            CV_SC_CVT(0) CV_SC_FMA(0)
            if (rb) { CV_SC_RLD(0) CV_SC_RADD(0) }
            CV_SC_RND(0) CV_SC_CLAMP(0)
            if (o.lut) { CV_SC_LUT(0) }
            CV_SC_ST8(0)
        }
    }
}

#undef CV_SC_READ
#undef CV_SC_BIAS
#undef CV_SC_ST32
#undef CV_SC_CVT
#undef CV_SC_FMA
#undef CV_SC_RLD
#undef CV_SC_RADD
#undef CV_SC_RND
#undef CV_SC_CLAMP
#undef CV_SC_LUT
#undef CV_SC_ST8

// MODE 0/1: MatMul int32/float output; 2: conv int32; 3/4: conv int8 with s8/u8 output.
template<int T, int MODE>
static inline void store(const Output& o, int row0, int p) __arm_streaming __arm_in("za")
{
    storeTile<T, MODE == 1>(o, row0, p);
}

template<int T, int MODE>
static inline void store(const ConvOutput& o, int row0, int p) __arm_streaming __arm_in("za")
{
    storeConv<T, MODE == 2, MODE == 4>(o, row0, p);
}

#undef CV_SME_READ
#undef CV_SME_ZP
#undef CV_SME_CORR
#undef CV_SME_CVT
#undef CV_SME_MUL
#undef CV_SME_ADD
#undef CV_SME_STF
#undef CV_SME_STI
#undef CV_SME_ROWS8

// One 32 x 32 block per step: 2 A vectors (32 rows) times 2 B panels (32 columns), all four ZA
// tiles.
template<bool AU8, int MODE, class Out>
__arm_new("za") __arm_locally_streaming
static void kernel(int r0, int mrows, int p0, int npanels, int K4, const uint8_t* A,
                   const int8_t* B, size_t panelSize, const Out& o)
{
    const svbool_t p8 = svptrue_b8();
    for (int jp = 0; jp < npanels; jp += 2)
    {
        const bool two = jp + 1 < npanels;
        const int8_t* b0p = B + (size_t)jp * panelSize;
        // no second panel: reuse the first, skip its store
        const int8_t* b1p = two ? b0p + panelSize : b0p;
        for (int i = 0; i < mrows && r0 + i < o.M; i += 32)
        {
            const uint8_t* ap = A + (size_t)i * K4 * 4;
            svzero_za();
            for (int p = 0; p < K4; p++, ap += 128)
            {
                const svint8_t b0 = svld1_s8(p8, b0p + p * 64), b1 = svld1_s8(p8, b1p + p * 64);
                if (AU8)
                {
                    const svuint8_t a0 = svld1_u8(p8, ap), a1 = svld1_u8(p8, ap + 64);
                    svusmopa_za32_u8_m(0, p8, p8, a0, b0);
                    svusmopa_za32_u8_m(1, p8, p8, a0, b1);
                    svusmopa_za32_u8_m(2, p8, p8, a1, b0);
                    svusmopa_za32_u8_m(3, p8, p8, a1, b1);
                }
                else
                {
                    const svint8_t a0 = svld1_s8(p8, (const int8_t*)ap);
                    const svint8_t a1 = svld1_s8(p8, (const int8_t*)ap + 64);
                    svmopa_za32_s8_m(0, p8, p8, a0, b0);
                    svmopa_za32_s8_m(1, p8, p8, a0, b1);
                    svmopa_za32_s8_m(2, p8, p8, a1, b0);
                    svmopa_za32_s8_m(3, p8, p8, a1, b1);
                }
            }
            const int row = r0 + i, p = p0 + jp;
            store<0, MODE>(o, row, p);
            if (row + 16 < o.M)
                store<2, MODE>(o, row + 16, p);
            if (two)
            {
                store<1, MODE>(o, row, p + 1);
                if (row + 16 < o.M)
                    store<3, MODE>(o, row + 16, p + 1);
            }
        }
    }
}

void gemm(int r0, int mrows, int p0, int npanels, int K4, const uint8_t* A, bool aIsU8,
          const int8_t* B, size_t panelSize, const Output& out)
{
    if (aIsU8)
        out.scale ? kernel<true, 1>(r0, mrows, p0, npanels, K4, A, B, panelSize, out)
                  : kernel<true, 0>(r0, mrows, p0, npanels, K4, A, B, panelSize, out);
    else
        out.scale ? kernel<false, 1>(r0, mrows, p0, npanels, K4, A, B, panelSize, out)
                  : kernel<false, 0>(r0, mrows, p0, npanels, K4, A, B, panelSize, out);
}

void conv(int r0, int mrows, int npanels, int K4, const int8_t* A, const int8_t* B,
          size_t panelSize, const ConvOutput& out)
{
    const uint8_t* a = (const uint8_t*)A;
    if (out.int32)
        kernel<false, 2>(r0, mrows, 0, npanels, K4, a, B, panelSize, out);
    else if (out.u8)
        kernel<false, 4>(r0, mrows, 0, npanels, K4, a, B, panelSize, out);
    else
        kernel<false, 3>(r0, mrows, 0, npanels, K4, a, B, panelSize, out);
}

}}} // cv::dnn::sme_int8

#endif // CV_DNN_HAVE_SME_INT8
