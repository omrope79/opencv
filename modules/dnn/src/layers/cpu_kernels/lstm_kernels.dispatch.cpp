// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#include "../../precomp.hpp"
#include "lstm_kernels.hpp"

#include "lstm_kernels.simd.hpp"
#include "layers/cpu_kernels/lstm_kernels.simd_declarations.hpp"

namespace cv { namespace dnn {

void gemvPanels16(const float* h, const float* wp, int K, int nrows, float* dst)
{
    CV_CPU_DISPATCH(gemvPanels16Kernel, (h, wp, K, nrows, dst), CV_CPU_DISPATCH_MODES_ALL);
}

}}  // namespace cv::dnn
