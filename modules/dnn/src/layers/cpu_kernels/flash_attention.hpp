// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_DNN_FLASH_ATTENTION_HPP
#define OPENCV_DNN_FLASH_ATTENTION_HPP

#include <cstddef>

namespace cv { namespace dnn {

// True when the layers should call flashAttention() instead of MLAS flash attention
// (AArch64 only, see OPENCV_DNN_GEMM_PATH).
bool flashAttentionEnabled();

// Element strides of Q, K and V over batch, head and row. Lets the kernel read heads in place from a
// [B*S, Q|K|V] projection, where a head is a column range and a row step is the full projection width.
struct FlashAttentionLayout
{
    size_t qB, qH, qS, kB, kH, kS, vB, vH, vS;
};

// out = softmax(scale * Q * K^T + mask) * V, computed tile by tile without the full score matrix.
// Q: [B*H, Sq, D], K: [B*H, Skv, D] (or [B*H, D, Skv] if k_transposed), V: [B*H, Skv, Dv], out: [B, Sq, H, Dv].
// mask is optional and additive; mask_steps are its element steps over (batch, head, query, key),
// 0 for a broadcast axis. layout overrides the Q/K/V layouts (AArch64 only, not with k_transposed).
// On AArch64 the call runs on the core GEMM engine.
void flashAttention(const float* Q, const float* K, const float* V, float* out,
                    int B, int H, int Sq, int Skv, int D, int Dv, float scale,
                    const float* mask = nullptr, const size_t* mask_steps = nullptr,
                    bool k_transposed = false, const FlashAttentionLayout* layout = nullptr);

}}  // namespace cv::dnn

#endif  // OPENCV_DNN_FLASH_ATTENTION_HPP
