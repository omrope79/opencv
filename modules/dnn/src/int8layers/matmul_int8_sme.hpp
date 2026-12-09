// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_DNN_INT8LAYERS_MATMUL_INT8_SME_HPP
#define OPENCV_DNN_INT8LAYERS_MATMUL_INT8_SME_HPP

#include <cstddef>
#include <cstdint>

namespace cv { namespace dnn { namespace sme_int8 {

// int32 lanes in a streaming vector; the kernel needs 16 to match the packed B panels
int vectorLength();

// Where and how the int32 sums are written: s = c - zp * colsum[n] (+ corr[n] * rowterm[r]),
// then Y = float(s) * scale[n] + bias[n] when scale is set, else Y = s.
// Y[r, n] is at rowOfs[r] + colOfs[n / 16] + n % 16; rows past M and columns past N are not written.
struct Output
{
    void* Y;
    const size_t* rowOfs;
    const size_t* colOfs;
    const int* colsum;
    int zp;
    const int* corr;
    const int* rowterm;
    const float* scale;
    const float* bias;
    int M, N;
};

// Rows [r0, r0 + mrows) (mrows a multiple of 32) by panels [p0, p0 + npanels) of 16 columns.
// A is packed as [mrows / 32][K4][32][4], B as the dnn int8 panels [panel][K4][16][4], panelSize bytes apart.
void gemm(int r0, int mrows, int p0, int npanels, int K4, const uint8_t* A, bool aIsU8, const int8_t* B,
          size_t panelSize, const Output& out);

}}} // cv::dnn::sme_int8

#endif
