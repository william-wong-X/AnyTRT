// Kernel & pipeline smoke tests: synthetic data + CPU reference comparison.
// No TensorRT engine required. Run: ./anytrt_kernel_smoke
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include <opencv2/core/cuda.hpp>
#include <opencv2/core/cuda_stream_accessor.hpp>

#include "anytrt/pipeline_config.h"
#include "anytrt/stage.h"
#include "anytrt/stage_registry.h"
#include "kernels/cuda_kernels.h"
#include "preprocess/stages/letterbox.h"
#include "preprocess/stages/prepare.h"

static int g_failures = 0;

#define CHECK(cond, msg)                                                       \
    do                                                                         \
    {                                                                          \
        if (!(cond))                                                           \
        {                                                                      \
            std::printf("FAIL: %s (line %d)\n", msg, __LINE__);                \
            ++g_failures;                                                      \
        }                                                                      \
    }                                                                          \
    while (0)

namespace
{

float randFloat(std::mt19937& rng)
{
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    return dist(rng);
}

// ---- prepare kernel ---------------------------------------------------------

void testPrepareKernel()
{
    const int B = 2, H = 4, W = 5, C = 3;
    std::mt19937 rng(42);

    // Synthetic uint8 BGR images.
    std::vector<cv::Mat> host(B);
    for (int b = 0; b < B; ++b)
    {
        host[b].create(H, W, CV_8UC3);
        std::uniform_int_distribution<int> dist(0, 255);
        for (int h = 0; h < H; ++h)
            for (int w = 0; w < W; ++w)
                for (int c = 0; c < C; ++c)
                    host[b].at<cv::Vec3b>(h, w)[c] = static_cast<unsigned char>(dist(rng));
    }

    float scale = 1.0f / 255.0f;
    float mean[3] = {0.485f, 0.456f, 0.406f};
    float stdv[3] = {0.229f, 0.224f, 0.225f};
    bool swap_rb = true;

    // CPU reference: CHW out, RGB channels.
    std::vector<float> reference(B * C * H * W);
    for (int b = 0; b < B; ++b)
        for (int c = 0; c < C; ++c)
            for (int h = 0; h < H; ++h)
                for (int w = 0; w < W; ++w)
                {
                    int src_c = (swap_rb && C == 3) ? (c == 0 ? 2 : (c == 2 ? 0 : 1)) : c;
                    float v = host[b].at<cv::Vec3b>(h, w)[src_c];
                    reference[((size_t)b * C + c) * H * W + (size_t)h * W + w] =
                        (v * scale - mean[c]) / stdv[c];
                }

    // Run the stage.
    anytrt::PrepareStage stage;
    nlohmann::json params;
    params["swap_rb"] = swap_rb;
    params["factor"] = scale;
    params["mean"] = std::vector<float>{mean[0], mean[1], mean[2]};
    params["std"] = std::vector<float>{stdv[0], stdv[1], stdv[2]};
    stage.configureParams(params);

    anytrt::PreContext ctx;
    ctx.batch_size = B;
    ctx.target_h = H;
    ctx.target_w = W;
    ctx.channels = C;
    ctx.stream = 0;
    ctx.cv_stream = cv::cuda::StreamAccessor::wrapStream(0);
    cudaError_t e = cudaMalloc(&ctx.device_output,
        (size_t)B * C * H * W * sizeof(float));
    if (e != cudaSuccess)
    {
        std::printf("FAIL: cudaMalloc\n");
        ++g_failures;
        return;
    }

    ctx.gpu_images.resize(B);
    for (int b = 0; b < B; ++b)
        ctx.gpu_images[b].upload(host[b], ctx.cv_stream);

    stage.process(ctx);
    cudaDeviceSynchronize();

    std::vector<float> out(B * C * H * W);
    cudaMemcpy(out.data(), ctx.device_output, out.size() * sizeof(float),
        cudaMemcpyDeviceToHost);

    for (size_t i = 0; i < out.size(); ++i)
    {
        if (std::fabs(out[i] - reference[i]) > 1e-5f)
        {
            std::printf("FAIL: prepare mismatch at %zu: %f vs %f\n",
                i, out[i], reference[i]);
            ++g_failures;
            break;
        }
    }
    std::printf("prepare kernel: %s\n", g_failures == 0 ? "PASS" : "FAIL");
    cudaFree(ctx.device_output);
}

// ---- argmax -----------------------------------------------------------------

void testArgmax()
{
    const int B = 2, C = 7, HW = 24;
    std::mt19937 rng(7);
    std::vector<float> src(B * C * HW);
    for (auto& v : src) v = randFloat(rng);

    float* d_src;
    int* d_dst;
    cudaMalloc(&d_src, src.size() * sizeof(float));
    cudaMalloc(&d_dst, (size_t)B * HW * sizeof(int));
    cudaMemcpy(d_src, src.data(), src.size() * sizeof(float), cudaMemcpyHostToDevice);

    anytrt::kernels::launchArgmax(d_src, d_dst, B, C, HW, 0);
    cudaDeviceSynchronize();

    std::vector<int> got(B * HW);
    cudaMemcpy(got.data(), d_dst, got.size() * sizeof(int), cudaMemcpyDeviceToHost);

    for (int b = 0; b < B; ++b)
        for (int i = 0; i < HW; ++i)
        {
            float best = src[(size_t)b * C * HW + i];
            int best_c = 0;
            for (int c = 1; c < C; ++c)
            {
                float v = src[((size_t)b * C + c) * HW + i];
                if (v > best) { best = v; best_c = c; }
            }
            if (got[b * HW + i] != best_c)
            {
                std::printf("FAIL: argmax at b=%d i=%d: %d vs %d\n",
                    b, i, got[b * HW + i], best_c);
                ++g_failures;
                b = B;
                break;
            }
        }
    std::printf("argmax kernel: %s\n", g_failures == 0 ? "PASS" : "FAIL");
    cudaFree(d_src);
    cudaFree(d_dst);
}

// ---- heatmap argmax ----------------------------------------------------------

void testHeatmapArgmax()
{
    const int B = 2, K = 5, H = 8, W = 6;
    std::mt19937 rng(13);
    std::vector<float> src(B * K * 3 * H * W);
    for (auto& v : src) v = randFloat(rng);

    float* d_src;
    float* d_dst;
    cudaMalloc(&d_src, src.size() * sizeof(float));
    cudaMalloc(&d_dst, (size_t)B * K * 3 * sizeof(float));
    cudaMemcpy(d_src, src.data(), src.size() * sizeof(float), cudaMemcpyHostToDevice);

    anytrt::kernels::launchHeatmapArgmax(d_src, d_dst, B, K, H, W, 0);
    cudaDeviceSynchronize();

    std::vector<float> got(B * K * 3);
    cudaMemcpy(got.data(), d_dst, got.size() * sizeof(float), cudaMemcpyDeviceToHost);

    for (int b = 0; b < B; ++b)
        for (int k = 0; k < K; ++k)
        {
            const float* conf = src.data() +
                ((size_t)(b * K + k) * 3 + 2) * H * W;
            float best = conf[0];
            int best_i = 0;
            for (int i = 1; i < H * W; ++i)
                if (conf[i] > best) { best = conf[i]; best_i = i; }
            float exp_x = (float)(best_i % W) / W;
            float exp_y = (float)(best_i / W) / H;
            const float* g = got.data() + (size_t)(b * K + k) * 3;
            if (std::fabs(g[0] - exp_x) > 1e-5f ||
                std::fabs(g[1] - exp_y) > 1e-5f ||
                std::fabs(g[2] - best) > 1e-5f)
            {
                std::printf("FAIL: heatmap at b=%d k=%d\n", b, k);
                ++g_failures;
                b = B;
                break;
            }
        }
    std::printf("heatmap argmax kernel: %s\n", g_failures == 0 ? "PASS" : "FAIL");
    cudaFree(d_src);
    cudaFree(d_dst);
}

// ---- ctc argmax ---------------------------------------------------------------

void testCtcArgmax()
{
    const int B = 2, T = 9, C = 11;
    std::mt19937 rng(21);
    std::vector<float> src(B * T * C);
    for (auto& v : src) v = randFloat(rng);

    float* d_src;
    int* d_dst;
    cudaMalloc(&d_src, src.size() * sizeof(float));
    cudaMalloc(&d_dst, (size_t)B * T * sizeof(int));
    cudaMemcpy(d_src, src.data(), src.size() * sizeof(float), cudaMemcpyHostToDevice);

    anytrt::kernels::launchCtcArgmax(d_src, d_dst, B, T, C, 0);
    cudaDeviceSynchronize();

    std::vector<int> got(B * T);
    cudaMemcpy(got.data(), d_dst, got.size() * sizeof(int), cudaMemcpyDeviceToHost);

    for (int i = 0; i < B * T; ++i)
    {
        const float* logits = src.data() + (size_t)i * C;
        int best = 0;
        for (int c = 1; c < C; ++c)
            if (logits[c] > logits[best]) best = c;
        if (got[i] != best)
        {
            std::printf("FAIL: ctc argmax at %d\n", i);
            ++g_failures;
            break;
        }
    }
    std::printf("ctc argmax kernel: %s\n", g_failures == 0 ? "PASS" : "FAIL");
    cudaFree(d_src);
    cudaFree(d_dst);
}

// ---- letterbox stage ------------------------------------------------------------

void testLetterboxStage()
{
    const int B = 1;
    const int SRC_H = 4, SRC_W = 4;
    const int T_H = 6, T_W = 8;  // scale = 1.5 -> 6x6, pad_left 1, pad_top 0
    const int FILL = 114;

    cv::Mat src(SRC_H, SRC_W, CV_8UC3, cv::Scalar(30, 60, 90));

    anytrt::LetterboxStage stage;
    nlohmann::json params;
    params["fill"] = FILL;
    stage.configureParams(params);

    anytrt::PreContext ctx;
    ctx.batch_size = B;
    ctx.target_h = T_H;
    ctx.target_w = T_W;
    ctx.channels = 3;
    ctx.stream = 0;
    ctx.cv_stream = cv::cuda::StreamAccessor::wrapStream(0);

    ctx.gpu_images.resize(B);
    ctx.gpu_images[0].upload(src, ctx.cv_stream);

    stage.process(ctx);
    cudaDeviceSynchronize();

    cv::Mat got;
    ctx.gpu_images[0].download(got);
    bool ok = got.rows == T_H && got.cols == T_W;
    // Padded columns/rows must equal the fill value.
    for (int h = 0; h < T_H && ok; ++h)
    {
        if (got.at<cv::Vec3b>(h, 0)[0] != FILL) ok = false;
        if (got.at<cv::Vec3b>(h, T_W - 1)[0] != FILL) ok = false;
    }
    // Interior (scaled region) must differ from the fill value.
    ok = ok && got.at<cv::Vec3b>(0, 2)[0] != FILL;
    CHECK(ok, "letterbox stage output");
    std::printf("letterbox stage: %s\n", ok ? "PASS" : "FAIL");
}

// ---- fusion transform ------------------------------------------------------------

void testFuseCanonicalChain()
{
    auto makeStage = [](const std::string& name,
                        nlohmann::json params = nlohmann::json())
    {
        anytrt::StageConfig sc;
        sc.name = name;
        sc.params = params;
        return sc;
    };

    {
        // bgr2rgb separated from the run by letterbox stays standalone.
        anytrt::PipelineSpec spec;
        spec.stages = {
            makeStage("upload"),
            makeStage("bgr2rgb"),
            makeStage("letterbox", nlohmann::json{{"fill", 114}}),
            makeStage("scale", nlohmann::json{{"factor", 0.0039}}),
            makeStage("normalize"),
            makeStage("hwc2chw"),
        };
        anytrt::fuseCanonicalPrepareChain(spec);
        bool ok = spec.stages.size() == 4 &&
                  spec.stages[1].name == "bgr2rgb" &&
                  spec.stages[3].name == "prepare" &&
                  !spec.stages[3].params["swap_rb"].get<bool>() &&
                  std::fabs(spec.stages[3].params["factor"].get<double>() - 0.0039) < 1e-9;
        CHECK(ok, "fusion with separated bgr2rgb");
        std::printf("fusion separated bgr2rgb: %s\n", ok ? "PASS" : "FAIL");
    }
    {
        // Contiguous bgr2rgb run is absorbed (swap inside the kernel).
        anytrt::PipelineSpec spec;
        spec.stages = {
            makeStage("upload"),
            makeStage("bgr2rgb"),
            makeStage("scale"),
            makeStage("normalize"),
            makeStage("hwc2chw"),
        };
        anytrt::fuseCanonicalPrepareChain(spec);
        bool ok = spec.stages.size() == 2 &&
                  spec.stages[1].name == "prepare" &&
                  spec.stages[1].params["swap_rb"].get<bool>() &&
                  std::fabs(spec.stages[1].params["factor"].get<double>() - 1.0 / 255.0) < 1e-9;
        CHECK(ok, "fusion absorbing contiguous bgr2rgb");
        std::printf("fusion contiguous bgr2rgb: %s\n", ok ? "PASS" : "FAIL");
    }
    {
        // No scale/normalize stages: raw copy with factor 1.
        anytrt::PipelineSpec spec;
        spec.stages = {
            makeStage("upload"),
            makeStage("letterbox"),
            makeStage("hwc2chw"),
        };
        anytrt::fuseCanonicalPrepareChain(spec);
        bool ok = spec.stages.size() == 3 &&
                  spec.stages[2].name == "prepare" &&
                  std::fabs(spec.stages[2].params["factor"].get<double>() - 1.0) < 1e-9;
        CHECK(ok, "fusion without scale/normalize");
        std::printf("fusion raw copy: %s\n", ok ? "PASS" : "FAIL");
    }
    {
        // Non-fusable: normalize interrupted by resize.
        anytrt::PipelineSpec spec;
        spec.stages = {
            makeStage("upload"),
            makeStage("normalize"),
            makeStage("resize"),
            makeStage("hwc2chw"),
        };
        anytrt::fuseCanonicalPrepareChain(spec);
        bool ok = spec.stages.size() == 4;
        CHECK(ok, "non-fusable chain unchanged");
        std::printf("fusion non-canonical chain: %s\n", ok ? "PASS" : "FAIL");
    }
}

// ---- registry -------------------------------------------------------------------

void testRegistry()
{
    auto& pre = anytrt::PreStageRegistry::instance();
    auto& post = anytrt::PostStageRegistry::instance();

    bool ok = pre.create("prepare", anytrt::Device::kGPU) != nullptr;
    ok = ok && pre.create("upload", anytrt::Device::kGPU) != nullptr;
    ok = ok && pre.create("upload", anytrt::Device::kCPU) != nullptr;
    ok = ok && pre.create("resize", anytrt::Device::kCPU) != nullptr;
    ok = ok && post.create("argmax", anytrt::Device::kGPU) != nullptr;
    ok = ok && post.create("argmax", anytrt::Device::kCPU) != nullptr;
    ok = ok && post.create("download", anytrt::Device::kGPU) != nullptr;
    ok = ok && post.create("nms", anytrt::Device::kCPU) != nullptr;
    CHECK(ok, "registry dual-impl resolution");
    std::printf("registry dual impl: %s\n", ok ? "PASS" : "FAIL");
}

// ---- pipeline form-chain validation ---------------------------------------------

void testValidateRejectsMidChainFallback()
{
    // GPU upload (CpuMat -> GpuMat) followed by CPU resize (CpuMat -> CpuMat)
    // is a mid-chain device switch and must be rejected at load time.
    bool rejected = false;
    try
    {
        anytrt::Pipeline<anytrt::IPreStage, anytrt::PreContext> pipeline;
        pipeline.addStage(anytrt::PreStageRegistry::instance().create("upload", anytrt::Device::kGPU));
        pipeline.addStage(anytrt::PreStageRegistry::instance().create("resize", anytrt::Device::kCPU));
        pipeline.validate();
    }
    catch (const std::runtime_error&)
    {
        rejected = true;
    }
    CHECK(rejected, "mid-chain device fallback rejected");

    // A consistent all-GPU chain validates cleanly.
    bool accepted = false;
    try
    {
        anytrt::Pipeline<anytrt::IPreStage, anytrt::PreContext> pipeline;
        pipeline.addStage(anytrt::PreStageRegistry::instance().create("upload", anytrt::Device::kGPU));
        pipeline.addStage(anytrt::PreStageRegistry::instance().create("bgr2rgb", anytrt::Device::kGPU));
        pipeline.addStage(anytrt::PreStageRegistry::instance().create("prepare", anytrt::Device::kGPU));
        pipeline.validate();
        accepted = true;
    }
    catch (const std::runtime_error&)
    {
        accepted = false;
    }
    CHECK(accepted, "consistent GPU chain accepted");
    std::printf("pipeline validation: %s\n",
        rejected && accepted ? "PASS" : "FAIL");
}

} // anonymous namespace

int main()
{
    anytrt::registerAllStages();

    testPrepareKernel();
    testArgmax();
    testHeatmapArgmax();
    testCtcArgmax();
    testLetterboxStage();
    testFuseCanonicalChain();
    testRegistry();
    testValidateRejectsMidChainFallback();

    if (g_failures == 0)
    {
        std::printf("ALL SMOKE TESTS PASSED\n");
        return 0;
    }
    std::printf("%d SMOKE TEST FAILURES\n", g_failures);
    return 1;
}
