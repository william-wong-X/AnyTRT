#include "yolo_decode.h"
#include <cmath>

namespace anytrt
{

void YoloDecodeStage::configureParams(const nlohmann::json& params)
{
    if (params.contains("layout"))
        layout_ = params["layout"].get<std::string>();
    if (params.contains("apply_sigmoid"))
        apply_sigmoid_ = params["apply_sigmoid"].get<bool>();
}

void YoloDecodeStage::process(PostContext& ctx)
{
    if (ctx.shape.size() < 3) return;

    int batch = ctx.shape[0];
    int num_boxes = ctx.shape[1];
    int attrs = ctx.shape[2];
    int num_classes = attrs - 4;

    if (apply_sigmoid_)
    {
        for (float& v : ctx.host_data)
            v = 1.0f / (1.0f + std::exp(-v));
    }

    ctx.shape = {batch, num_boxes, attrs};
}

} // namespace anytrt
