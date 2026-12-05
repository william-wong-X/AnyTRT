#include "resize.h"

#include <opencv2/cudawarping.hpp>
#include <opencv2/imgproc.hpp>

namespace anytrt
{

void ResizeStage::process(PreContext& ctx)
{
    ensureBatchU8Workspace(ctx);
    for (int i = 0; i < ctx.batch_size; ++i)
    {
        const cv::cuda::GpuMat& src = ctx.gpu_images[i];
        cv::cuda::GpuMat& dst_view = ctx.batch_views[i];
        cv::Size dst_size(ctx.target_w, ctx.target_h);

        if (src.data == dst_view.data)
        {
            // Already a workspace view (repeated resize in the chain): stage
            // through the scratch buffer to avoid reading and writing the
            // same memory.
            ensureScratchU8(ctx);
            cv::cuda::resize(src, ctx.scratch_u8, dst_size, 0, 0,
                cv::INTER_LINEAR, ctx.cv_stream);
            ctx.scratch_u8.copyTo(dst_view, ctx.cv_stream);
        }
        else
        {
            cv::cuda::resize(src, dst_view, dst_size, 0, 0,
                cv::INTER_LINEAR, ctx.cv_stream);
        }
        ctx.gpu_images[i] = dst_view;
    }
}

void ResizeCpuStage::process(PreContext& ctx)
{
    for (auto& img : ctx.cpu_images)
    {
        cv::Mat resized;
        cv::resize(img, resized, cv::Size(ctx.target_w, ctx.target_h),
            0, 0, cv::INTER_LINEAR);
        img = resized;
    }
}

} // namespace anytrt
