#include "prepare.h"

#include <string>
#include <vector>

#include "../../kernels/cuda_kernels.h"

namespace anytrt
{

PrepareStage::~PrepareStage()
{
    if (d_mean_) cudaFree(d_mean_);
    if (d_std_) cudaFree(d_std_);
}

void PrepareStage::configureParams(const nlohmann::json& params)
{
    if (params.contains("swap_rb"))
        swap_rb_ = params["swap_rb"].get<bool>();
    if (params.contains("factor"))
        scale_ = params["factor"].get<float>();
    if (params.contains("mean"))
    {
        auto m = params["mean"].get<std::vector<float>>();
        for (int i = 0; i < 3; ++i)
            mean_[i] = i < static_cast<int>(m.size()) ? m[i] : (m.empty() ? 0.0f : m.back());
    }
    if (params.contains("std"))
    {
        auto s = params["std"].get<std::vector<float>>();
        for (int i = 0; i < 3; ++i)
            std_[i] = i < static_cast<int>(s.size()) ? s[i] : (s.empty() ? 1.0f : s.back());
    }
}

void PrepareStage::ensureDeviceParams()
{
    if (d_mean_ && d_std_) return;
    CUDA_CHECK(cudaMalloc(&d_mean_, 3 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_std_, 3 * sizeof(float)));
}

void PrepareStage::process(PreContext& ctx)
{
    ensureDeviceParams();
    if (!params_uploaded_)
    {
        CUDA_CHECK(cudaMemcpyAsync(d_mean_, mean_, 3 * sizeof(float),
            cudaMemcpyHostToDevice, ctx.stream));
        CUDA_CHECK(cudaMemcpyAsync(d_std_, std_, 3 * sizeof(float),
            cudaMemcpyHostToDevice, ctx.stream));
        params_uploaded_ = true;
    }

    size_t plane = static_cast<size_t>(ctx.channels) * ctx.target_h * ctx.target_w;

    for (int b = 0; b < ctx.batch_size; ++b)
    {
        const cv::cuda::GpuMat& img = ctx.gpu_images[b];
        if (img.rows != ctx.target_h || img.cols != ctx.target_w)
        {
            throw std::runtime_error(
                "prepare stage requires " + std::to_string(ctx.target_w) + "x" +
                std::to_string(ctx.target_h) + " inputs; add resize or "
                "letterbox before it (got " + std::to_string(img.cols) + "x" +
                std::to_string(img.rows) + ")");
        }
        if (img.type() != CV_8UC3)
        {
            throw std::runtime_error(
                "prepare stage expects uint8 BGR/RGB input (CV_8UC3); got "
                "type " + std::to_string(img.type()) +
                ". scale/normalize run inside this kernel — remove them "
                "from the chain before prepare.");
        }
        float* dst = reinterpret_cast<float*>(
            static_cast<char*>(ctx.device_output) + b * plane * sizeof(float));

        kernels::launchPrepareHWC2CHW(
            img.data, img.step, dst,
            ctx.channels, ctx.target_h, ctx.target_w,
            swap_rb_ ? 1 : 0, scale_, d_mean_, d_std_, ctx.stream);
    }
}

} // namespace anytrt
