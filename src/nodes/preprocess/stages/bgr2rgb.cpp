#include "bgr2rgb.h"
#include <opencv2/imgproc.hpp>

namespace anytrt
{

void Bgr2RgbStage::process(PreContext& ctx)
{
    for (auto& img : ctx.gpu_images)
    {
        cv::Mat cpu;
        img.download(cpu);
        cv::cvtColor(cpu, cpu, cv::COLOR_BGR2RGB);
        img.upload(cpu);
    }
}

} // namespace anytrt
