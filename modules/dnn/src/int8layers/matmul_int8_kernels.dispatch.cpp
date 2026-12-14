// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#include "../precomp.hpp"
#include "matmul_int8_kernels.hpp"

#include "matmul_int8_kernels.simd.hpp"
#include "int8layers/matmul_int8_kernels.simd_declarations.hpp"

#if defined(CV_DNN_HAVE_SME_INT8)
#include "matmul_int8_sme.hpp"
#include "opencv2/core/hal/intrin.hpp"
#include "opencv2/core/utils/configuration.private.hpp"
#endif

namespace cv
{
namespace dnn
{

int matMulInt8PackLayout()
{
    CV_CPU_DISPATCH(matMulInt8PackLayout, (), CV_CPU_DISPATCH_MODES_ALL);
}

void matMulInt8PackB(const uchar* B, int nb, int K, int N, int delta, int8_t* packedB, int* colsum)
{
    CV_CPU_DISPATCH(matMulInt8PackB, (B, nb, K, N, delta, packedB, colsum),
                    CV_CPU_DISPATCH_MODES_ALL);
}

#if defined(CV_DNN_HAVE_SME_INT8)
// The SME kernel reads the packed B panels as they are, so it needs them one streaming vector wide.
// OPENCV_DNN_MATMUL_INT8_SME=0 turns it off.
static bool smeInt8Enabled()
{
    return sme_int8::available() && matMulInt8PackLayout() == 0 &&
           utils::getConfigurationParameterBool("OPENCV_DNN_MATMUL_INT8_SME", true);
}

// A in panels of 32 rows, [Mpad / 32][K4][32][4], k past K zero; this packs panels [g0, g1).
// Rows past M repeat the last row, their sums are never stored.
static void packA32(const uchar* A, size_t lda, int M, int K, int g0, int g1, uchar* Ap)
{
    const int K4 = (K + 3) / 4, Kfull = K / 4;
    for (int r = g0 * 32; r < g1 * 32; r += 4) {
        const uchar* src[4];
        for (int i = 0; i < 4; i++)
            src[i] = A + (size_t)std::min(r + i, M - 1) * lda;
        uchar* dst = Ap + (size_t)(r / 32) * K4 * 128 + (r % 32) * 4;
        int p = 0;
#if CV_SIMD128
        for (; p + 4 <= Kfull; p += 4) {
            v_uint32x4 a0 = v_reinterpret_as_u32(v_load(src[0] + p * 4));
            v_uint32x4 a1 = v_reinterpret_as_u32(v_load(src[1] + p * 4));
            v_uint32x4 a2 = v_reinterpret_as_u32(v_load(src[2] + p * 4));
            v_uint32x4 a3 = v_reinterpret_as_u32(v_load(src[3] + p * 4));
            v_transpose4x4(a0, a1, a2, a3, a0, a1, a2, a3);
            v_store((unsigned*)(dst + p * 128), a0);
            v_store((unsigned*)(dst + (p + 1) * 128), a1);
            v_store((unsigned*)(dst + (p + 2) * 128), a2);
            v_store((unsigned*)(dst + (p + 3) * 128), a3);
        }
#endif
        for (; p < K4; p++)
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    dst[p * 128 + i * 4 + j] = p * 4 + j < K ? src[i][p * 4 + j] : 0;
    }
}

// A is packed by all threads; the GEMM runs on one, since the cores share the SME unit.
static void matMulInt8SME(const uchar* A, size_t lda, const int8_t* packedB, const int* colsum,
                          const int* corr, const int* rowterm, void* Y,
                          const MatMulInt8OutLayout& lay, int M, int N, int K, int a_zp, bool aIsU8,
                          const float* scale, const float* bias)
{
    constexpr int NR = MATMUL_INT8_NR, BLOCK_ROWS = 256;
    const int K4 = (K + 3) / 4, Mpad = (M + 31) / 32 * 32, npanels = (N + NR - 1) / NR;
    const size_t panelSize = (size_t)K4 * 4 * NR;

    // A is packed about 4 MB of rows at a time, so the scratch stays small
    const int rows4MB = (int)(((size_t)4 << 20) / ((size_t)K4 * 4)) / BLOCK_ROWS * BLOCK_ROWS;
    const int chunk = std::min(Mpad, std::max(BLOCK_ROWS, rows4MB));
    static thread_local std::vector<uchar> abuf;
    abuf.resize((size_t)chunk * K4 * 4 + 64);
    uchar* Ap = alignPtr(abuf.data(), 64);

    // the kernel writes Y itself, through these offsets
    static thread_local std::vector<size_t> rowOfs, colOfs;
    rowOfs.resize(M);
    colOfs.resize(npanels);
    for (int r = 0; r < M; r++)
        rowOfs[r] = lay.rowOfs(r);
    for (int p = 0; p < npanels; p++)
        colOfs[p] = lay.colOfs(p * NR);
    const sme_int8::Output out = {Y, rowOfs.data(), colOfs.data(), colsum, a_zp, corr, rowterm,
                                  scale, bias, M, N};

    for (int m0 = 0; m0 < Mpad; m0 += chunk) {
        const int rows = std::min(chunk, Mpad - m0);
        parallel_for_(Range(0, rows / 32), [&](const Range& g) {
            packA32(A + (size_t)m0 * lda, lda, M - m0, K, g.start, g.end, Ap);
        }, (double)rows * K4 * 4 / (1 << 16));
        // blocks of rows keep A in the cache while all of B streams past
        for (int r = 0; r < rows; r += BLOCK_ROWS)
            sme_int8::gemm(m0 + r, std::min(BLOCK_ROWS, rows - r), 0, npanels, K4,
                           Ap + (size_t)r * K4 * 4, aIsU8, packedB, panelSize, out);
    }
}
#endif

void matMulInt8Int32(const uchar* A, size_t lda, const int8_t* packedB, const int* colsum,
                     const int* corr, const int* rowterm, void* Y, const MatMulInt8OutLayout& lay,
                     int M, int N, int K, int a_zp, bool aIsU8,
                     const float* scale, const float* bias)
{
#if defined(CV_DNN_HAVE_SME_INT8)
    // a few rows (token-by-token decoding) stay on the NEON kernel
    // and so do heads that split a 16-column panel
    if (M >= 8 && lay.headD % MATMUL_INT8_NR == 0 && smeInt8Enabled()) {
        CV_Assert(!scale == !bias);
        matMulInt8SME(A, lda, packedB, colsum, corr, rowterm, Y, lay, M, N, K, a_zp, aIsU8,
                      scale, bias);
        return;
    }
#endif
    CV_CPU_DISPATCH(matMulInt8Int32, (A, lda, packedB, colsum, corr, rowterm, Y, lay,
                                      M, N, K, a_zp, aIsU8, scale, bias),
                    CV_CPU_DISPATCH_MODES_ALL);
}

}
}
