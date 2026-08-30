#include "scale.h"
#include <opencv2/cudaarithm.hpp>

namespace anytrt
{

void ScaleStage::configureParams(const nlohmann::json& params)
{
    if (params.contains("factor"))
        factor_ = params["factor"].get<double>();
}

void ScaleStage::process(PreContext& ctx)
{
    for (auto& img : ctx.gpu_images)
    {
        img.convertTo(img, CV_32FC3, factor_);
    }
}

} // namespace anytrt
