#include "resize.h"
#include <opencv2/cudawarping.hpp>

namespace anytrt
{

void ResizeStage::process(PreContext& ctx)
{
    for (auto& img : ctx.gpu_images)
    {
        cv::cuda::resize(img, img, cv::Size(ctx.target_w, ctx.target_h));
    }
}

} // namespace anytrt
