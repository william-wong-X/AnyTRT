#include "letterbox.h"
#include <opencv2/cudawarping.hpp>

namespace anytrt
{

void LetterboxStage::configureParams(const nlohmann::json& params)
{
    if (params.contains("fill"))
        fill_ = params["fill"].get<int>();
}

void LetterboxStage::process(PreContext& ctx)
{
    for (size_t i = 0; i < ctx.gpu_images.size(); ++i)
    {
        float scale = std::min(
            static_cast<float>(ctx.target_w) / ctx.gpu_images[i].cols,
            static_cast<float>(ctx.target_h) / ctx.gpu_images[i].rows);
        int new_w = static_cast<int>(ctx.gpu_images[i].cols * scale);
        int new_h = static_cast<int>(ctx.gpu_images[i].rows * scale);

        cv::cuda::GpuMat resized;
        cv::cuda::resize(ctx.gpu_images[i], resized, cv::Size(new_w, new_h));

        cv::Mat padded_cpu = cv::Mat(ctx.target_h, ctx.target_w, CV_8UC3,
            cv::Scalar(fill_, fill_, fill_));
        cv::cuda::GpuMat padded;
        padded.upload(padded_cpu);

        int pad_top = (ctx.target_h - new_h) / 2;
        int pad_left = (ctx.target_w - new_w) / 2;

        cv::cuda::GpuMat roi(padded,
            cv::Rect(pad_left, pad_top, new_w, new_h));
        resized.copyTo(roi);
        ctx.gpu_images[i] = padded;
    }
}

} // namespace anytrt
