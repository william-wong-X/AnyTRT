#include "nms.h"
#include <algorithm>
#include "anytrt/types.h"

namespace anytrt
{

void NmsStage::configureParams(const nlohmann::json& params)
{
    if (params.contains("iou_threshold"))
        iou_threshold_ = params["iou_threshold"].get<float>();
}

void NmsStage::process(PostContext& ctx)
{
    for (auto& dets : ctx.detections)
    {
        std::sort(dets.begin(), dets.end(),
            [](const DetectResult& a, const DetectResult& b)
            { return a.confidence > b.confidence; });

        std::vector<bool> suppressed(dets.size(), false);
        for (size_t i = 0; i < dets.size(); ++i)
        {
            if (suppressed[i]) continue;
            const auto& a = dets[i].bbox;
            float area_a = a.width * a.height;

            for (size_t j = i + 1; j < dets.size(); ++j)
            {
                if (suppressed[j]) continue;
                const auto& b = dets[j].bbox;
                float ix = std::max(a.x, b.x);
                float iy = std::max(a.y, b.y);
                float iw = std::min(a.x + a.width, b.x + b.width) - ix;
                float ih = std::min(a.y + a.height, b.y + b.height) - iy;
                if (iw > 0 && ih > 0)
                {
                    float inter = iw * ih;
                    float union_area = area_a + b.width * b.height - inter;
                    if (inter / union_area > iou_threshold_)
                        suppressed[j] = true;
                }
            }
        }

        std::vector<DetectResult> kept;
        for (size_t i = 0; i < dets.size(); ++i)
            if (!suppressed[i]) kept.push_back(dets[i]);
        dets = std::move(kept);
    }
}

} // namespace anytrt
