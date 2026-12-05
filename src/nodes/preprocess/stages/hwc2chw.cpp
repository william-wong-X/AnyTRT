#include "hwc2chw.h"

#include "../../kernels/cuda_kernels.h"

namespace anytrt
{

void Hwc2ChwStage::process(PreContext& ctx)
{
    for (int b = 0; b < ctx.batch_size; ++b)
    {
        const cv::cuda::GpuMat& img = ctx.gpu_images[b];
        float* dst = reinterpret_cast<float*>(
            static_cast<char*>(ctx.device_output) +
            (size_t)b * ctx.channels * ctx.target_h * ctx.target_w * sizeof(float));

        kernels::launchHWC2CHW(
            reinterpret_cast<const float*>(img.data), img.step, dst,
            ctx.channels, ctx.target_h, ctx.target_w, ctx.stream);
    }
}

void Hwc2ChwCpuStage::process(PreContext& ctx)
{
    int C = ctx.channels;
    int H = ctx.target_h;
    int W = ctx.target_w;
    ctx.host_blob.resize(static_cast<size_t>(ctx.batch_size) * C * H * W);

    for (int b = 0; b < ctx.batch_size; ++b)
    {
        const cv::Mat& m = ctx.cpu_images[b];
        float* plane = ctx.host_blob.data() + (size_t)b * C * H * W;
        for (int h = 0; h < H; ++h)
        {
            const float* row = m.ptr<float>(h);
            for (int w = 0; w < W; ++w)
            {
                for (int c = 0; c < C; ++c)
                    plane[(size_t)c * H * W + (size_t)h * W + w] =
                        row[(size_t)w * C + c];
            }
        }
    }
}

} // namespace anytrt
