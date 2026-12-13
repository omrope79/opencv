// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#include "opencv2/core/hal/intrin.hpp"
#include <algorithm>

namespace cv { namespace dnn {
CV_CPU_OPTIMIZATION_NAMESPACE_BEGIN

void gemvPanels16Kernel(const float* h, const float* wp, int K, int nrows, float* dst);

CV_CPU_OPTIMIZATION_NAMESPACE_END
}}  // namespace cv::dnn

#ifndef CV_CPU_OPTIMIZATION_DECLARATIONS_ONLY

namespace cv { namespace dnn {
CV_CPU_OPTIMIZATION_NAMESPACE_BEGIN

// dst[r] += W[r] . h for r in [0, nrows), W given as 16-row panels laid out [k][16].
void gemvPanels16Kernel(const float* h, const float* wp, int K, int nrows, float* dst)
{
    for (int r = 0; r < nrows; r += 16, wp += (size_t)16 * K)
    {
        alignas(32) float out[16];
        const float* w = wp;
        int k = 0;
#if CV_SIMD256
        v_float32x8 a0 = v256_setzero_f32(), a1 = a0, b0 = a0, b1 = a0;
        for (; k + 2 <= K; k += 2, w += 32)
        {
            const v_float32x8 h0 = v256_setall_f32(h[k]), h1 = v256_setall_f32(h[k + 1]);
            a0 = v_fma(v256_load(w),      h0, a0); a1 = v_fma(v256_load(w + 8),  h0, a1);
            b0 = v_fma(v256_load(w + 16), h1, b0); b1 = v_fma(v256_load(w + 24), h1, b1);
        }
        if (k < K)
        {
            const v_float32x8 h0 = v256_setall_f32(h[k]);
            a0 = v_fma(v256_load(w), h0, a0); a1 = v_fma(v256_load(w + 8), h0, a1);
        }
        v_store(out, v_add(a0, b0)); v_store(out + 8, v_add(a1, b1));
#elif CV_SIMD128
        v_float32x4 a0 = v_setzero_f32(), a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0;
        for (; k + 2 <= K; k += 2, w += 32)
        {
            const v_float32x4 h0 = v_setall_f32(h[k]), h1 = v_setall_f32(h[k + 1]);
            a0 = v_fma(v_load(w),      h0, a0); a1 = v_fma(v_load(w + 4),  h0, a1);
            a2 = v_fma(v_load(w + 8),  h0, a2); a3 = v_fma(v_load(w + 12), h0, a3);
            b0 = v_fma(v_load(w + 16), h1, b0); b1 = v_fma(v_load(w + 20), h1, b1);
            b2 = v_fma(v_load(w + 24), h1, b2); b3 = v_fma(v_load(w + 28), h1, b3);
        }
        if (k < K)
        {
            const v_float32x4 h0 = v_setall_f32(h[k]);
            a0 = v_fma(v_load(w),      h0, a0); a1 = v_fma(v_load(w + 4),  h0, a1);
            a2 = v_fma(v_load(w + 8),  h0, a2); a3 = v_fma(v_load(w + 12), h0, a3);
        }
        v_store(out,      v_add(a0, b0)); v_store(out + 4,  v_add(a1, b1));
        v_store(out + 8,  v_add(a2, b2)); v_store(out + 12, v_add(a3, b3));
#else
        for (int i = 0; i < 16; i++)
            out[i] = 0.f;
        for (; k < K; k++, w += 16)
            for (int i = 0; i < 16; i++)
                out[i] += w[i] * h[k];
#endif
        const int n = std::min(16, nrows - r);
        for (int i = 0; i < n; i++)
            dst[r + i] += out[i];
    }
}

CV_CPU_OPTIMIZATION_NAMESPACE_END
}}  // namespace cv::dnn

#endif  // CV_CPU_OPTIMIZATION_DECLARATIONS_ONLY
