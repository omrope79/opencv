// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

// Built with the SME flags only when CMake found SME support. Everything here runs in streaming
// mode, so no NEON code and no library calls are allowed inside these functions.

#include "matmul_int8_sme.hpp"

#if defined(CV_DNN_HAVE_SME_INT8)
#include <arm_sme.h>

namespace cv { namespace dnn { namespace sme_int8 {

__arm_locally_streaming static int vectorLengthImpl()
{
    return (int)svcntw();
}

int vectorLength()
{
    return vectorLengthImpl();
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
    // 8 rows at a time, step by step: the streaming unit runs in order and stalls on one row's chain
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

#undef CV_SME_READ
#undef CV_SME_ZP
#undef CV_SME_CORR
#undef CV_SME_CVT
#undef CV_SME_MUL
#undef CV_SME_ADD
#undef CV_SME_STF
#undef CV_SME_STI
#undef CV_SME_ROWS8

// One 32 x 32 block per step: 2 A vectors (32 rows) times 2 B panels (32 columns), all four ZA tiles.
template<bool AU8, bool FLOAT>
__arm_new("za") __arm_locally_streaming
static void kernel(int r0, int mrows, int p0, int npanels, int K4, const uint8_t* A, const int8_t* B,
                   size_t panelSize, const Output& o)
{
    const svbool_t p8 = svptrue_b8();
    for (int jp = 0; jp < npanels; jp += 2)
    {
        const bool two = jp + 1 < npanels;
        const int8_t* b0p = B + (size_t)jp * panelSize;
        const int8_t* b1p = two ? b0p + panelSize : b0p;  // no second panel: reuse it, skip its store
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
                    const svint8_t a0 = svld1_s8(p8, (const int8_t*)ap), a1 = svld1_s8(p8, (const int8_t*)ap + 64);
                    svmopa_za32_s8_m(0, p8, p8, a0, b0);
                    svmopa_za32_s8_m(1, p8, p8, a0, b1);
                    svmopa_za32_s8_m(2, p8, p8, a1, b0);
                    svmopa_za32_s8_m(3, p8, p8, a1, b1);
                }
            }
            const int row = r0 + i, p = p0 + jp;
            storeTile<0, FLOAT>(o, row, p);
            if (row + 16 < o.M)
                storeTile<2, FLOAT>(o, row + 16, p);
            if (two)
            {
                storeTile<1, FLOAT>(o, row, p + 1);
                if (row + 16 < o.M)
                    storeTile<3, FLOAT>(o, row + 16, p + 1);
            }
        }
    }
}

void gemm(int r0, int mrows, int p0, int npanels, int K4, const uint8_t* A, bool aIsU8, const int8_t* B,
          size_t panelSize, const Output& out)
{
    if (aIsU8)
        out.scale ? kernel<true, true>(r0, mrows, p0, npanels, K4, A, B, panelSize, out)
                  : kernel<true, false>(r0, mrows, p0, npanels, K4, A, B, panelSize, out);
    else
        out.scale ? kernel<false, true>(r0, mrows, p0, npanels, K4, A, B, panelSize, out)
                  : kernel<false, false>(r0, mrows, p0, npanels, K4, A, B, panelSize, out);
}

}}} // cv::dnn::sme_int8

#endif // CV_DNN_HAVE_SME_INT8
