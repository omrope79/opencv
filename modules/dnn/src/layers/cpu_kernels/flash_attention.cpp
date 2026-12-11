// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#include "../../precomp.hpp"
#include "flash_attention.hpp"
#include "fast_gemm.hpp"
#include "gemm_select.hpp"
#include "mlas_gemm.hpp"

#include "flash_attention.simd.hpp"
#include "layers/cpu_kernels/flash_attention.simd_declarations.hpp"

#include <opencv2/core/hal/hal.hpp>
#include <opencv2/core/private.hpp>
#include <opencv2/core/hal/intrin.hpp>

#include <cfloat>

namespace cv { namespace dnn {

bool flashAttentionEnabled()
{
#if CV_NEON && CV_NEON_AARCH64
    const GemmPath path = gemmPath();
    if (path != GEMM_PATH_AUTO)
        return path == GEMM_PATH_ENGINE;
    if (!mlasAvailable())
        return true;  // nothing else streams attention here
    // Measured on Apple M5: ahead of MLAS with SME, up to 20% behind it on NEON alone.
    static const bool sme = hal::gemm32fUsesSME();
    return sme;
#else
    return false;
#endif
}

static constexpr int FLASH_ATTN_MAX_Q_BLOCK = 128;  // a 128 x 256 score tile (128 KB) stays in L2
static constexpr int FLASH_ATTN_MIN_Q_BLOCK = 32;   // smallest query block when splitting for threads
static constexpr int FLASH_ATTN_KV_BLOCK = 256;     // the key block the MLAS path uses

static void flash_attn_softmax_block(float* S, int rows, int n, float* O, int Dv, float* m, float* l, bool first) {
    CV_CPU_DISPATCH(flashAttnSoftmaxBlock, (S, rows, n, O, Dv, m, l, first), CV_CPU_DISPATCH_MODES_ALL);
}

// Adds the mask tile for rows [q0, q0 + rows) and keys [k0, k0 + n) to the score tile S.
static void flash_attn_add_mask(float* S, int rows, int n, const float* mask, const size_t* steps, int q0, int k0) {
    const float* mq = mask + (size_t)q0 * steps[2] + (size_t)k0 * steps[3];
    for (int i = 0; i < rows; i++) {
        float* s = S + (size_t)i * n;
        const float* mr = mq + (size_t)i * steps[2];
        if (steps[3] == 1) {
            for (int j = 0; j < n; j++)
                s[j] += mr[j];
        } else {
            for (int j = 0; j < n; j++)
                s[j] += mr[(size_t)j * steps[3]];
        }
    }
}

#if CV_NEON && CV_NEON_AARCH64
static constexpr int64_t FLASH_ATTN_SME_MACS = 1 << 18;  // products from this size run on SME (core engine)

// dst = max(dst, src) for n values.
static void maxInto(float* dst, const float* src, int n)
{
    int j = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int nl = VTraits<v_float32>::vlanes();
    for (; j <= n - nl; j += nl)
        vx_store(dst + j, v_max(vx_load(dst + j), vx_load(src + j)));
#endif
    for (; j < n; j++)
        dst[j] = std::max(dst[j], src[j]);
}

// p = exp(p - mx) and sum += p, elementwise for n values.
static void expSubAdd(float* p, const float* mx, float* sum, int n)
{
    int j = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int nl = VTraits<v_float32>::vlanes();
    for (; j <= n - nl; j += nl)
    {
        const v_float32 e = v_exp(v_sub(vx_load(p + j), vx_load(mx + j)));
        vx_store(p + j, e);
        vx_store(sum + j, v_add(vx_load(sum + j), e));
    }
#endif
    for (; j < n; j++)
    {
        p[j] = std::exp(p[j] - mx[j]);
        sum[j] += p[j];
    }
}

// dst = src * a for n values.
static void scaleRow(const float* src, float* dst, int n, float a)
{
    int j = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int nl = VTraits<v_float32>::vlanes();
    const v_float32 va = vx_setall_f32(a);
    for (; j <= n - nl; j += nl)
        vx_store(dst + j, v_mul(vx_load(src + j), va));
#endif
    for (; j < n; j++)
        dst[j] = src[j] * a;
}

// dst += a for n values.
static void addScalar(float* dst, int n, float a)
{
    int j = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int nl = VTraits<v_float32>::vlanes();
    const v_float32 va = vx_setall_f32(a);
    for (; j <= n - nl; j += nl)
        vx_store(dst + j, v_add(vx_load(dst + j), va));
#endif
    for (; j < n; j++)
        dst[j] += a;
}

// Adds the mask to the score tile St (kn x qn, St[j*qn + i] is query q0+i against key j0+j).
// steps are the mask's element steps over (batch, head, query, key); mbh is already at (b, h).
static void addMaskTile(float* St, const float* mbh, const size_t* steps, int q0, int qn, int j0, int kn)
{
    const size_t sQ = steps[2], sK = steps[3];
    if (sQ == 0)
    {
        // One value per key for all queries ([B, 1, 1, S] and the like): one add per tile row.
        for (int j = 0; j < kn; j++)
            addScalar(St + (size_t)j * qn, qn, mbh[(size_t)(j0 + j) * sK]);
        return;
    }
    for (int j = 0; j < kn; j++)
    {
        float* s = St + (size_t)j * qn;
        const float* m = mbh + (size_t)(j0 + j) * sK + (size_t)q0 * sQ;
        for (int i = 0; i < qn; i++)
            s[i] += m[(size_t)i * sQ];
    }
}

// p = softmax(p) for n values.
static void softmaxRow(float* p, int n)
{
    float mx = -FLT_MAX;
    int j = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const int nl = VTraits<v_float32>::vlanes();
    v_float32 vmx = vx_setall_f32(-FLT_MAX);
    for (; j <= n - nl; j += nl)
        vmx = v_max(vmx, vx_load(p + j));
    mx = v_reduce_max(vmx);
#endif
    for (; j < n; j++)
        mx = std::max(mx, p[j]);
    float sum = 0.f;
    j = 0;
#if (CV_SIMD || CV_SIMD_SCALABLE)
    const v_float32 vm = vx_setall_f32(mx);
    v_float32 vs = vx_setzero_f32();
    for (; j <= n - nl; j += nl)
    {
        const v_float32 e = v_exp(v_sub(vx_load(p + j), vm));
        vx_store(p + j, e);
        vs = v_add(vs, e);
    }
    sum = v_reduce_sum(vs);
#endif
    for (; j < n; j++)
    {
        p[j] = std::exp(p[j] - mx);
        sum += p[j];
    }
    scaleRow(p, p, n, 1.f / sum);
}

// All keys in one block: K^T and V are packed once per head and shared by its query blocks,
// and each block takes a plain softmax. False (nothing done) when the packed heads would be too big.
static bool flashAttentionShortKV(const float* Q, const float* K, const float* V, float* out,
                                  int B, int H, int Sq, int Skv, int D, int Dv, float scale, bool kTransposed,
                                  const float* mask, const size_t* mask_steps, const FlashAttentionLayout& L, int QB)
{
    const int kFlags = kTransposed ? 0 : CV_HAL_GEMM_2_T;
    const size_t kPack = alignSize(hal::gemm32fPackBSize(Skv, D, kFlags), 64);
    const size_t vPack = alignSize(hal::gemm32fPackBSize(Dv, Skv, 0), 64);
    const size_t heads = (size_t)B * H, perHead = kPack + vPack;
    if (heads * perHead > ((size_t)64 << 20))
        return false;
    AutoBuffer<uchar> packed(heads * perHead);
    uchar* pk = packed.data();
    const size_t fsz = sizeof(float);
    parallel_for_(Range(0, (int)heads * 2), [&](const Range& r) {
        for (int t = r.start; t < r.end; t++)
        {
            const int bh = t / 2, b = bh / H, h = bh % H;
            uchar* dst = pk + bh * perHead;
            if (t % 2 == 0)
                hal::gemm32fPackB(K + b * L.kB + h * L.kH, (kTransposed ? Skv : L.kS) * fsz, Skv, D,
                                  kFlags | CV_HAL_GEMM_SINGLE_THREAD, dst);
            else
                hal::gemm32fPackB(V + b * L.vB + h * L.vH, L.vS * fsz, Dv, Skv,
                                  CV_HAL_GEMM_SINGLE_THREAD, dst + kPack);
        }
    }, (double)heads * 2);

    const int qBlocks = (Sq + QB - 1) / QB, tasks = B * H * qBlocks;
    parallel_for_(Range(0, tasks), [&](const Range& r) {
        AutoBuffer<float> sbuf((size_t)QB * Skv);
        float* S = sbuf.data();
        for (int t = r.start; t < r.end; t++)
        {
            const int bh = t / qBlocks, q0 = t % qBlocks * QB, qn = std::min(QB, Sq - q0);
            const int b = bh / H, h = bh % H;
            const uchar* kp = pk + bh * perHead;
            // S = scale * Q_blk * K^T (qn x Skv), [+ mask], softmax per row
            hal::gemm32fPacked(Q + b * L.qB + h * L.qH + (size_t)q0 * L.qS, L.qS * fsz, kp, S, Skv * fsz,
                               qn, Skv, D, scale, 0.f, CV_HAL_GEMM_SINGLE_THREAD);
            if (mask)
                flash_attn_add_mask(S, qn, Skv, mask + b * mask_steps[0] + h * mask_steps[1], mask_steps, q0, 0);
            for (int i = 0; i < qn; i++)
                softmaxRow(S + (size_t)i * Skv, Skv);
            // out[b, q0 + i, h, :] = S * V
            hal::gemm32fPacked(S, Skv * fsz, kp + kPack, out + (((size_t)b * Sq + q0) * H + h) * Dv, (size_t)H * Dv * fsz,
                               qn, Dv, Skv, 1.f, 0.f, CV_HAL_GEMM_SINGLE_THREAD);
        }
    }, tasks);
    return true;
}

// S^T = K * Q^T on the core GEMM engine, with the Q block packed once for all K/V blocks.
// Takes an optional additive mask and strided Q/K/V heads (layout).
static void flashAttentionEngine(const float* Q, const float* K, const float* V, float* out,
                                 int B, int H, int Sq, int Skv, int D, int Dv, float scale, bool kTransposed,
                                 const float* mask, const size_t* mask_steps, const FlashAttentionLayout* layout)
{
    // Element strides of Q, K, V over (batch, head, row); the defaults are the packed [B, H, S, D] layouts.
    const FlashAttentionLayout L = layout ? *layout : FlashAttentionLayout{
        (size_t)H * Sq * D,   (size_t)Sq * D,  (size_t)D,
        (size_t)H * Skv * D,  (size_t)Skv * D, (size_t)D,
        (size_t)H * Skv * Dv, (size_t)Skv * Dv, (size_t)Dv };
    // Q rows per task and K/V rows per step as in the MLAS kernel; the Q block is halved
    // until there are four tasks per thread, since every GEMM here is single-threaded.
    const int nthreads = std::max(1, getNumThreads());
    int QB = std::min(Sq, 256);
    while (QB > FLASH_ATTN_MIN_Q_BLOCK && (int64_t)B * H * ((Sq + QB - 1) / QB) < 4 * (int64_t)nthreads)
        QB /= 2;
    if (Skv <= FLASH_ATTN_KV_BLOCK)
    {
        // Parallel single-thread SME calls queue on the shared SME unit: split a block only while
        // its products stay below the engine's SME size, where they run on NEON cores.
        static const bool sme = hal::gemm32fUsesSME();
        int qb = std::min(Sq, (int)FLASH_ATTN_KV_BLOCK);
        while (qb > FLASH_ATTN_MIN_Q_BLOCK && (int64_t)B * H * ((Sq + qb - 1) / qb) < 4 * (int64_t)nthreads &&
               !(sme && (int64_t)qb * Skv * D >= FLASH_ATTN_SME_MACS))
            qb /= 2;
        if (flashAttentionShortKV(Q, K, V, out, B, H, Sq, Skv, D, Dv, scale, kTransposed, mask, mask_steps, L, qb))
            return;
    }
    const int KB = std::min(Skv, 256);
    const int qBlocks = (Sq + QB - 1) / QB, tasks = B * H * qBlocks;
    const size_t fsz = sizeof(float);
    const size_t qPackBytes = alignSize(hal::gemm32fPackBSize(QB, D, CV_HAL_GEMM_2_T), 64);

    parallel_for_(Range(0, tasks), [&](const Range& r) {
        // Per task: packed Q block, scores S^T (KB x QB), output O (QB x Dv), and per-row max, sum, new max, step sum.
        AutoBuffer<uchar> qbuf(qPackBytes);
        AutoBuffer<float> buf((size_t)KB * QB + (size_t)QB * Dv + 4 * (size_t)QB);
        float* St = buf.data();
        float* O = St + (size_t)KB * QB;
        float* m = O + (size_t)QB * Dv;
        float* l = m + QB;
        float* mNew = l + QB;
        float* lStep = mNew + QB;
        const size_t zero = 0;
        for (int t = r.start; t < r.end; t++)
        {
            const int bh = t / qBlocks, q0 = t % qBlocks * QB, qn = std::min(QB, Sq - q0);
            const int b = bh / H, h = bh % H;
            const float* k = K + b * L.kB + h * L.kH;
            const float* v = V + b * L.vB + h * L.vH;
            const float* mbh = mask ? mask + b * mask_steps[0] + h * mask_steps[1] : nullptr;
            // Q block is the B operand of S^T = K_blk * Q_blk^T, packed once for all K/V steps.
            hal::gemm32fPackB(Q + b * L.qB + h * L.qH + (size_t)q0 * L.qS, L.qS * fsz, qn, D,
                              CV_HAL_GEMM_2_T | CV_HAL_GEMM_SINGLE_THREAD, qbuf.data());
            for (int i = 0; i < qn; i++)
            {
                m[i] = -FLT_MAX;
                l[i] = 0.f;
            }
            for (int j0 = 0; j0 < Skv; j0 += KB)
            {
                const int kn = std::min(KB, Skv - j0);
                // S^T = scale * K_blk * Q_blk^T (kn x qn)
                if (kTransposed)
                    hal::gemm32fPacked(k + j0, Skv * fsz, qbuf.data(), St, qn * fsz, kn, qn, D, scale, 0.f,
                                       CV_HAL_GEMM_1_T | CV_HAL_GEMM_SINGLE_THREAD);
                else
                    hal::gemm32fPacked(k + (size_t)j0 * L.kS, L.kS * fsz, qbuf.data(), St, qn * fsz, kn, qn, D, scale, 0.f,
                                       CV_HAL_GEMM_SINGLE_THREAD);
                if (mbh)
                    addMaskTile(St, mbh, mask_steps, q0, qn, j0, kn);
                // Online softmax over each column of S^T: new max, exp, column sums.
                std::copy(m, m + qn, mNew);
                for (int j = 0; j < kn; j++)
                    maxInto(mNew, St + (size_t)j * qn, qn);
                std::fill(lStep, lStep + qn, 0.f);
                for (int j = 0; j < kn; j++)
                    expSubAdd(St + (size_t)j * qn, mNew, lStep, qn);
                for (int i = 0; i < qn; i++)
                {
                    const float corr = std::exp(m[i] - mNew[i]);
                    l[i] = l[i] * corr + lStep[i];
                    m[i] = mNew[i];
                    if (j0 > 0)
                        scaleRow(O + (size_t)i * Dv, O + (size_t)i * Dv, Dv, corr);
                }
                // O += P * V_blk with P = (S^T)^T; the first block writes O.
                hal::gemm32fBatch(1, St, &zero, qn * fsz, v + (size_t)j0 * L.vS, &zero, L.vS * fsz, O, &zero, Dv * fsz,
                                  qn, Dv, kn, 1.f, j0 == 0 ? 0.f : 1.f, CV_HAL_GEMM_1_T | CV_HAL_GEMM_SINGLE_THREAD);
            }
            // out[b, q0 + i, h, :] = O[i] / l[i]
            float* dst = out + (((size_t)b * Sq + q0) * H + h) * Dv;
            for (int i = 0; i < qn; i++)
                scaleRow(O + (size_t)i * Dv, dst + (size_t)i * H * Dv, Dv, 1.f / l[i]);
        }
    }, tasks);
}
#endif

void flashAttention(const float* Q, const float* K, const float* V, float* out,
                    int B, int H, int Sq, int Skv, int D, int Dv, float scale,
                    const float* mask, const size_t* mask_steps, bool k_transposed,
                    const FlashAttentionLayout* layout) {
    if (B == 0 || H == 0 || Sq == 0 || Dv == 0)
        return;  // the output is empty, nothing to compute
    CV_Assert(B > 0 && H > 0 && Sq > 0 && Skv > 0 && D > 0 && Dv > 0);
    CV_Assert(!mask || mask_steps);
    CV_Assert(!(layout && k_transposed));
#if CV_NEON && CV_NEON_AARCH64
    flashAttentionEngine(Q, K, V, out, B, H, Sq, Skv, D, Dv, scale, k_transposed, mask, mask_steps, layout);
    return;
#endif
    CV_Assert(!layout);  // strided heads are read only by the engine kernel
    const int nthreads = std::max(1, getNumThreads());
    int qb = std::min(FLASH_ATTN_MAX_Q_BLOCK, Sq);
    while (qb > FLASH_ATTN_MIN_Q_BLOCK &&
           (int64_t)B * H * ((Sq + qb - 1) / qb) < 4 * (int64_t)nthreads)
        qb /= 2;
    const int kb = std::min(FLASH_ATTN_KV_BLOCK, Skv);
    const int q_tiles = (Sq + qb - 1) / qb;
    const int tasks = B * H * q_tiles;

    FastGemmOpt opt;
    opt.init();
    opt.multi_thread = false;

    parallel_for_(Range(0, tasks), [&](const Range& r) {
        FastGemmOpt lopt = opt;
        AutoBuffer<float> buf((size_t)qb * kb + (size_t)qb * Dv + 2 * (size_t)qb);
        float* S = buf.data();
        float* O = S + (size_t)qb * kb;
        float* m = O + (size_t)qb * Dv;
        float* l = m + qb;

        for (int t = r.start; t < r.end; t++) {
            const int bh = t / q_tiles;
            const int b = bh / H, h = bh % H;
            const int q0 = (t % q_tiles) * qb;
            const int mq = std::min(qb, Sq - q0);
            const float* q = Q + ((size_t)bh * Sq + q0) * D;
            const float* k = K + (size_t)bh * Skv * D;
            const float* v = V + (size_t)bh * Skv * Dv;
            const float* mask_bh = mask ? mask + b * mask_steps[0] + h * mask_steps[1] : nullptr;

            for (int i = 0; i < mq; i++) {
                m[i] = -FLT_MAX;
                l[i] = 0.f;
            }
            for (int k0 = 0; k0 < Skv; k0 += kb) {
                const int nk = std::min(kb, Skv - k0);
                if (k_transposed)
                    fastGemm(false, false, mq, D, D, nk, scale, q, D, 1,
                             k + k0, Skv, 1, 0.f, S, nk, lopt);
                else
                    fastGemm(false, true, mq, D, nk, D, scale, q, D, 1,
                             k + (size_t)k0 * D, D, 1, 0.f, S, nk, lopt);
                if (mask_bh)
                    flash_attn_add_mask(S, mq, nk, mask_bh, mask_steps, q0, k0);
                flash_attn_softmax_block(S, mq, nk, O, Dv, m, l, k0 == 0);
                fastGemm(false, false, mq, nk, nk, Dv, 1.f, S, nk, 1,
                         v + (size_t)k0 * Dv, Dv, 1, k0 > 0 ? 1.f : 0.f, O, Dv, lopt);
            }

            for (int i = 0; i < mq; i++) {
                float* dst = out + (((size_t)b * Sq + q0 + i) * H + h) * Dv;
                const float* src = O + (size_t)i * Dv;
                const float inv = 1.f / l[i];
                for (int j = 0; j < Dv; j++)
                    dst[j] = src[j] * inv;
            }
        }
    });
}

}}  // namespace cv::dnn
