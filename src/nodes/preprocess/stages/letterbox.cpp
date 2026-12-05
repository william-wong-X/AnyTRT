#include "letterbox.h"

#include <algorithm>
#include <cmath>

#include <opencv2/cudawarping.hpp>
#include <opencv2/imgproc.hpp>

namespace anytrt
{

void LetterboxStage::configureParams(const nlohmann::json& params)
{
    if (params.contains("fill"))
        fill_ = params["fill"].get<int>();
}

void LetterboxStage::process(PreContext& ctx)
{
    ensureBatchU8Workspace(ctx);
    ensureScratchU8(ctx);
    const cv::Scalar fill(fill_, fill_, fill_);

    for (int i = 0; i < ctx.batch_size; ++i)
    {
        const cv::cuda::GpuMat& src = ctx.gpu_images[i];
        cv::cuda::GpuMat& view = ctx.batch_views[i];

        float scale = std::min(
            static_cast<float>(ctx.target_w) / src.cols,
            static_cast<float>(ctx.target_h) / src.rows);
        int new_w = std::max(1, static_cast<int>(src.cols * scale));
        int new_h = std::max(1, static_cast<int>(src.rows * scale));
        int pad_left = (ctx.target_w - new_w) / 2;
        int pad_top = (ctx.target_h - new_h) / 2;

        // Resize into the scratch ROI (reused across frames), then blit into
        // the padded view. Never read and write the same view in one op.
        cv::cuda::GpuMat resized_roi(
            ctx.scratch_u8, cv::Rect(0, 0, new_w, new_h));
        cv::cuda::resize(src, resized_roi, cv::Size(new_w, new_h),
            0, 0, cv::INTER_LINEAR, ctx.cv_stream);

        view.setTo(fill, ctx.cv_stream);
        resized_roi.copyTo(
            cv::cuda::GpuMat(view, cv::Rect(pad_left, pad_top, new_w, new_h)),
            ctx.cv_stream);
        ctx.gpu_images[i] = view;
    }
}

void LetterboxCpuStage::configureParams(const nlohmann::json& params)
{
    if (params.contains("fill"))
        fill_ = params["fill"].get<int>();
}

void LetterboxCpuStage::process(PreContext& ctx)
{
    const cv::Scalar fill(fill_, fill_, fill_);
    ctx.cpu_work.resize(ctx.batch_size);

    for (int i = 0; i < ctx.batch_size; ++i)
    {
        const cv::Mat& src = ctx.cpu_images[i];
        float scale = std::min(
            static_cast<float>(ctx.target_w) / src.cols,
            static_cast<float>(ctx.target_h) / src.rows);
        int new_w = std::max(1, static_cast<int>(src.cols * scale));
        int new_h = std::max(1, static_cast<int>(src.rows * scale));
        int pad_left = (ctx.target_w - new_w) / 2;
        int pad_top = (ctx.target_h - new_h) / 2;

        cv::Mat tmp;
        cv::resize(src, tmp, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);

        // Reusable per-image buffer (Mat::create keeps storage when size is
        // stable across frames).
        cv::Mat& out = ctx.cpu_work[i];
        out.create(ctx.target_h, ctx.target_w, CV_8UC3);
        out.setTo(fill);
        tmp.copyTo(out(cv::Rect(pad_left, pad_top, new_w, new_h)));
        ctx.cpu_images[i] = out;
    }
}

} // namespace anytrt
