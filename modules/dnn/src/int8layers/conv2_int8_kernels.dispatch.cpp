// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#include "../precomp.hpp"
#include "conv2_int8_kernels.hpp"

#include "conv2_int8_kernels.simd.hpp"
#include "int8layers/conv2_int8_kernels.simd_declarations.hpp" // defines CV_CPU_DISPATCH_MODES_ALL=AVX_VNNI,RVV,AVX2,BASELINE based on CMakeLists.txt content

#if defined(CV_DNN_HAVE_SME_INT8)
#include "matmul_int8_sme.hpp"
#include <opencv2/core/utils/configuration.private.hpp>
#include <arm_neon.h>
#endif

namespace cv
{
namespace dnn
{

void convInt8Block(const void* inp_, const void* residual_,
                   void* out_, const ConvState& cs,
                   const void* weights_,
                   const void* weightsVNNI_,
                   const int* bias, const int* biasVNNI_,
                   const float* multiplier,
                   int inp_zp, int out_zp,
                   const int8_t* activLUT,
                   bool inputIsU8, bool int32Out)
{
    CV_CPU_DISPATCH(convInt8Block, (inp_, residual_, out_, cs, weights_, weightsVNNI_,
                                    bias, biasVNNI_, multiplier, inp_zp, out_zp,
                                    activLUT, inputIsU8, int32Out),
                    CV_CPU_DISPATCH_MODES_ALL);
}

bool convInt8DepthwiseDot(const void* inp, const void* residual, void* out, const ConvState& cs,
                          const void* weights, Mat& dwWeights, const int* bias, const int* biasVNNI,
                          const float* multiplier, int inp_zp, int out_zp, const int8_t* activLUT,
                          bool inputIsU8, bool int32Out)
{
    CV_CPU_DISPATCH(convInt8DepthwiseDot, (inp, residual, out, cs, weights, dwWeights, bias, biasVNNI,
                                           multiplier, inp_zp, out_zp, activLUT, inputIsU8, int32Out),
                    CV_CPU_DISPATCH_MODES_ALL);
}

#if defined(CV_DNN_HAVE_SME_INT8)
// The 16 columns of SME panel j are the 8-channel weight blocks 2j and 2j+1. Both layouts run K as
// (tap, input channel block, half of the block), so each panel row is two 32-byte copies.
static void packConvWeightsSME(const int8_t* wv, int Kblk, int K4, Mat& dst)
{
    const int npanels = (Kblk + 1) / 2;
    const size_t panelSize = (size_t)K4 * 64, total = npanels * panelSize;
    CV_Assert(total <= (size_t)INT_MAX);
    dst.create(1, (int)total, CV_8S);
    int8_t* d = dst.ptr<int8_t>();
    parallel_for_(Range(0, npanels), [&](const Range& range) {
        for (int j = range.start; j < range.end; j++)
            for (int k4 = 0; k4 < K4; k4++)
                for (int h = 0; h < 2; h++) {
                    int8_t* o = d + j * panelSize + k4 * 64 + h * 32;
                    const int kblk = 2 * j + h;
                    if (kblk < Kblk)
                        memcpy(o, wv + ((size_t)kblk * K4 + k4) * 32, 32);
                    else
                        memset(o, 0, 32);
                }
    });
}

// im2col of 32 output pixels from row r0 into [K4][32][4]. u8 input is flipped to s8 as the NEON
// kernel does, padding reads the input zero point and rows past M repeat row M-1.
static void packConvA32(const ConvState& cs, const uchar* inp, int r0, int M, int C1,
                        uint64_t zpword, uint8_t flip, int8_t* dst)
{
    const MatShape &is = cs.inpshape, &os = cs.outshape;
    const int nd = os.dims;
    const int Ho = nd >= 5 ? os[nd - 3] : 1, Wo = os[nd - 2];
    const int Di = nd >= 6 ? is[nd - 4] : 1, Hi = nd >= 5 ? is[nd - 3] : 1, Wi = is[nd - 2];
    const int plane = (nd >= 6 ? os[nd - 4] : 1) * Ho * Wo;
    const size_t iplane = (size_t)Di * Hi * Wi * 8;
    const int ksize = cs.wshape[2];
    const int* ofs = cs.coordtab.data();
    const uint8x16_t vflip = vdupq_n_u8(flip);

    int pz[32], py[32], px[32];
    const uchar* base[32];
    for (int j = 0; j < 32; j++) {
        const int r = std::min(r0 + j, M - 1), n = r / plane, p = r - n * plane;
        const int z = p / (Ho * Wo), yx = p - z * Ho * Wo, y = yx / Wo, x = yx - y * Wo;
        pz[j] = z * cs.strides[0] - cs.pads[0];
        py[j] = y * cs.strides[1] - cs.pads[1];
        px[j] = x * cs.strides[2] - cs.pads[2];
        base[j] = inp + (size_t)n * C1 * iplane;
    }

    for (int i = 0; i < ksize; i++) {
        const uchar* src[32];
        size_t step[32];
        bool contiguous = true;
        for (int j = 0; j < 32; j++) {
            const int zi = pz[j] + ofs[i * 3], yi = py[j] + ofs[i * 3 + 1];
            const int xi = px[j] + ofs[i * 3 + 2];
            if ((unsigned)zi < (unsigned)Di && (unsigned)yi < (unsigned)Hi &&
                (unsigned)xi < (unsigned)Wi) {
                src[j] = base[j] + (((size_t)zi * Hi + yi) * Wi + xi) * 8;
                step[j] = iplane;
            } else {
                src[j] = (const uchar*)&zpword;
                step[j] = 0;
            }
            contiguous &= src[j] == src[0] + j * 8 && step[j] != 0;
        }
        for (int c1 = 0; c1 < C1; c1++) {
            uint32_t* d0 = (uint32_t*)(dst + (size_t)(i * C1 + c1) * 256);
            uint32_t* d1 = d0 + 32;
            if (contiguous) {
                const uint32_t* s = (const uint32_t*)(src[0] + c1 * iplane);
                for (int j = 0; j < 32; j += 4) {
                    uint32x4x2_t u = vld2q_u32(s + j * 2);
                    vst1q_u32(d0 + j, veorq_u32(u.val[0], vreinterpretq_u32_u8(vflip)));
                    vst1q_u32(d1 + j, veorq_u32(u.val[1], vreinterpretq_u32_u8(vflip)));
                }
                continue;
            }
            for (int j = 0; j < 32; j += 4) {
                uint32x4_t a = vreinterpretq_u32_u64(vcombine_u64(
                    vld1_u64((const uint64_t*)(src[j] + c1 * step[j])),
                    vld1_u64((const uint64_t*)(src[j + 1] + c1 * step[j + 1]))));
                uint32x4_t b = vreinterpretq_u32_u64(vcombine_u64(
                    vld1_u64((const uint64_t*)(src[j + 2] + c1 * step[j + 2])),
                    vld1_u64((const uint64_t*)(src[j + 3] + c1 * step[j + 3]))));
                // even words are channels 0-3 of each pixel, odd words channels 4-7
                vst1q_u32(d0 + j, veorq_u32(vuzp1q_u32(a, b), vreinterpretq_u32_u8(vflip)));
                vst1q_u32(d1 + j, veorq_u32(vuzp2q_u32(a, b), vreinterpretq_u32_u8(vflip)));
            }
        }
    }
}
#endif

bool convInt8SME(const void* inp, const void* residual, void* out, const ConvState& cs,
                 const void* weightsVNNI, Mat& smeWeights, const int* bias, const float* multiplier,
                 int inp_zp, int out_zp, const int8_t* activLUT, bool inputIsU8, bool int32Out)
{
#if defined(CV_DNN_HAVE_SME_INT8)
    static const bool available = sme_int8::available();
    const bool enabled = available &&
                         utils::getConfigurationParameterBool("OPENCV_DNN_CONV_INT8_SME", true);
    const MatShape &is = cs.inpshape, &os = cs.outshape;
    if (!enabled || cs.depthwise || cs.ngroups != 1 || !weightsVNNI || !bias ||
        is.layout != DATA_LAYOUT_BLOCK || os.layout != DATA_LAYOUT_BLOCK ||
        is.back() != 8 || os.back() != 8)
        return false;
    const int K = os.channels(), K1 = (K + 7) / 8, C1 = (is.channels() + 7) / 8;
    const int ksize = cs.wshape[2];
    // narrow outputs fill only part of a 16-column panel
    if (K < 16 || cs.wshape[1] != K1 || cs.wshape[3] != C1)
        return false;

    // short sums leave the one-thread output store as the cost, and NEON on all cores is faster
    const int K4 = ksize * C1 * 2;
    if (K4 < 24)
        return false;

    const int N = os[0], plane = (int)(os.total() / ((size_t)N * K1 * 8)), M = N * plane;
    const int npanels = (K1 + 1) / 2, Mpad = (M + 31) / 32 * 32;
    const size_t panelSize = (size_t)K4 * 64;
    if (smeWeights.empty())
        packConvWeightsSME((const int8_t*)weightsVNNI, K1, K4, smeWeights);

    // the kernel writes the output itself, through these offsets
    static thread_local std::vector<size_t> rowOfs, colOfs;
    rowOfs.resize(M);
    colOfs.assign(npanels * 2, 8);
    for (int k1 = 0; k1 < K1; k1++)
        colOfs[k1] = (size_t)k1 * plane * 8;
    for (int r = 0; r < M; r++) {
        const int n = r / plane;
        rowOfs[r] = ((size_t)n * K1 * plane + (r - n * plane)) * 8;
    }
    if (K % 8 != 0)
        memset(out, 0, os.total() * (int32Out ? sizeof(int) : 1));
    const sme_int8::ConvOutput o = {out, residual, rowOfs.data(), colOfs.data(), bias, multiplier,
                                    out_zp, activLUT, inputIsU8, int32Out, M, K};

    // the input is packed by all threads a few MB at a time, then the SME unit runs on one
    constexpr int BLOCK_ROWS = 256;
    const int rows4MB = (int)((4 << 20) / ((size_t)K4 * 4)) / BLOCK_ROWS * BLOCK_ROWS;
    const int chunk = std::min(Mpad, std::max(BLOCK_ROWS, rows4MB));
    static thread_local std::vector<int8_t> abuf;
    abuf.resize((size_t)chunk * K4 * 4 + 64);
    int8_t* Ap = alignPtr(abuf.data(), 64);
    uint64_t zpword = 0x0101010101010101ULL * (uint8_t)inp_zp;
    const uint8_t flip = inputIsU8 ? 0x80 : 0;
    const int8_t* B = smeWeights.ptr<int8_t>();
    for (int m0 = 0; m0 < Mpad; m0 += chunk) {
        const int rows = std::min(chunk, Mpad - m0);
        parallel_for_(Range(0, rows / 32), [&](const Range& range) {
            for (int g = range.start; g < range.end; g++)
                packConvA32(cs, (const uchar*)inp, m0 + g * 32, M, C1, zpword, flip,
                            Ap + (size_t)g * K4 * 128);
        });
        for (int r = 0; r < rows; r += BLOCK_ROWS)
            sme_int8::conv(m0 + r, std::min(BLOCK_ROWS, rows - r), npanels, K4,
                           Ap + (size_t)r * K4 * 4, B, panelSize, o);
    }
    return true;
#else
    CV_UNUSED(inp); CV_UNUSED(residual); CV_UNUSED(out); CV_UNUSED(cs); CV_UNUSED(weightsVNNI);
    CV_UNUSED(smeWeights); CV_UNUSED(bias); CV_UNUSED(multiplier);
    CV_UNUSED(inp_zp); CV_UNUSED(out_zp);
    CV_UNUSED(activLUT); CV_UNUSED(inputIsU8); CV_UNUSED(int32Out);
    return false;
#endif
}

void fastConvVNNI( const int8_t* weights, size_t wstep, const int* bias,
                   const uint8_t* rowbuf, int* output, const int* outShape,
                   int blockSize, int vecsize, int vecsize_aligned, int outZp,
                   const float* multiplier, bool initOutput, bool finalOutput )
{
    CV_CPU_CALL_AVX512_CLX(fastConvVNNI, (weights, wstep, bias, rowbuf, output, outShape,
                                          blockSize, vecsize, vecsize_aligned, outZp,
                                          multiplier, initOutput, finalOutput));
    CV_CPU_CALL_AVX_VNNI(fastConvVNNI, (weights, wstep, bias, rowbuf, output, outShape,
                                        blockSize, vecsize, vecsize_aligned, outZp,
                                        multiplier, initOutput, finalOutput));
    CV_Error(Error::StsNotImplemented, "DNN/INT8: VNNI convolution kernel is not available");
}

}
}
