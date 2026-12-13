// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#ifndef OPENCV_DNN_LSTM_KERNELS_HPP
#define OPENCV_DNN_LSTM_KERNELS_HPP

namespace cv { namespace dnn {

// dst[r] += W[r] . h for r in [0, nrows), W given as 16-row panels laid out [k][16].
void gemvPanels16(const float* h, const float* wp, int K, int nrows, float* dst);

}}  // namespace cv::dnn

#endif
