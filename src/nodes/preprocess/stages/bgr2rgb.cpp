#include "bgr2rgb.h"

#include <opencv2/core/cuda.hpp>
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/imgproc.hpp>

namespace anytrt
{

void Bgr2RgbStage::process(PreContext& ctx)
{
    const int order[4] = {2, 1, 0, 0};
    for (auto& img : ctx.gpu_images)
        cv::cuda::swapChannels(img, order, ctx.cv_stream);
}

void Bgr2RgbCpuStage::process(PreContext& ctx)
{
    for (auto& img : ctx.cpu_images)
        cv::cvtColor(img, img, cv::COLOR_BGR2RGB);
}

} // namespace anytrt
