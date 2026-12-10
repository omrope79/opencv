// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#include "test_precomp.hpp"
#include "npy_blob.hpp"
#include <cstdlib>

namespace opencv_test { namespace {

// Sets an environment variable for the current scope and restores it afterwards.
class ScopedEnv
{
public:
    ScopedEnv(const char* name, const char* value) : name_(name)
    {
        const char* old = getenv(name);
        hadOld_ = old != nullptr;
        if (hadOld_)
            old_ = old;
        set(value);
    }
    ~ScopedEnv()
    {
        if (hadOld_)
            set(old_.c_str());
        else
            unset();
    }
private:
    void set(const char* value)
    {
#ifdef _WIN32
        _putenv_s(name_.c_str(), value);
#else
        setenv(name_.c_str(), value, 1);
#endif
    }
    void unset()
    {
#ifdef _WIN32
        _putenv_s(name_.c_str(), "");
#else
        unsetenv(name_.c_str());
#endif
    }
    std::string name_, old_;
    bool hadOld_;
};

static Mat runModel(const std::string& name, const char* var, const char* value)
{
    ScopedEnv env(var, value);
    Net net = readNetFromONNX(findDataFile("dnn/onnx/models/" + name + ".onnx"), ENGINE_OPENCV);
    CV_Assert(!net.empty());
    net.setInput(blobFromNPY(findDataFile("dnn/onnx/data/input_" + name + ".npy")));
    return net.forward().clone();
}

// An int8 kernel switched off by its variable leaves the layer to the generic code. Both runs work
// on the same integers, so they must agree bit for bit and match the reference. Where the kernel
// is not built, both runs take the generic code.
typedef testing::TestWithParam<tuple<std::string, std::string> > Test_Int8Kernels_OnOff;
TEST_P(Test_Int8Kernels_OnOff, Accuracy)
{
    const std::string var = get<0>(GetParam()), name = get<1>(GetParam());
    Mat ref = blobFromNPY(findDataFile("dnn/onnx/data/output_" + name + ".npy"));
    Mat on = runModel(name, var.c_str(), "1");
    Mat off = runModel(name, var.c_str(), "0");
    normAssert(ref, on, "kernel on");
    EXPECT_EQ(0., cvtest::norm(on, off, NORM_INF));
}

INSTANTIATE_TEST_CASE_P(DepthwiseDot, Test_Int8Kernels_OnOff, testing::Combine(
    testing::Values("OPENCV_DNN_INT8_DW_FAST"),
    testing::Values("quantized_dw_conv_k3s1", "quantized_dw_conv_k3s2", "quantized_dw_conv_k5s1",
                    "quantized_dw_conv_k5s2", "quantized_dw_conv_k3s1_nopad", "quantized_dw_conv_k3s1_s8")));

INSTANTIATE_TEST_CASE_P(ConvSME, Test_Int8Kernels_OnOff, testing::Combine(
    testing::Values("OPENCV_DNN_CONV_INT8_SME"),
    testing::Values("quantized_conv_long_k3_c16", "quantized_conv_long_k1_c128_s2",
                    "quantized_conv_long_k3_c24_s2", "convinteger_long_k3")));

INSTANTIATE_TEST_CASE_P(MatMulSME, Test_Int8Kernels_OnOff, testing::Combine(
    testing::Values("OPENCV_DNN_MATMUL_INT8_SME"),
    testing::Values("matmulinteger_dql_m8_k64_n48", "matmulinteger_dql_m37_k64_n48",
                    "matmulinteger_dql_m130_k96_n80", "matmulinteger_dql_m37_k72_n40")));

}}  // namespace
