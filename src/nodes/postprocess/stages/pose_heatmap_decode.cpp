#include "pose_heatmap_decode.h"
#include <algorithm>
#include "anytrt/types.h"

namespace anytrt
{

void PoseHeatmapDecodeStage::configureParams(const nlohmann::json& params)
{
    if (params.contains("conf_thresh"))
        conf_thresh_ = params["conf_thresh"].get<float>();
    if (params.contains("num_keypoints"))
        num_keypoints_ = params["num_keypoints"].get<int>();
}

void PoseHeatmapDecodeStage::process(PostContext& ctx)
{
    if (ctx.shape.size() < 4) return;

    int batch = ctx.shape[0];
    int k = ctx.shape[1];
    int h = ctx.shape[2];
    int w = ctx.shape[3];

    for (int b = 0; b < batch; ++b)
    {
        PoseResult pose;
        for (int ki = 0; ki < k; ++ki)
        {
            const float* kx = ctx.host_data.data() + b * k * 3 * h * w + (ki * 3 + 0) * h * w;
            const float* ky = ctx.host_data.data() + b * k * 3 * h * w + (ki * 3 + 1) * h * w;
            const float* kc = ctx.host_data.data() + b * k * 3 * h * w + (ki * 3 + 2) * h * w;

            float max_conf = -1.0f;
            int best_x = 0, best_y = 0;
            for (int i = 0; i < h * w; ++i)
            {
                if (kc[i] > max_conf)
                {
                    max_conf = kc[i];
                    best_x = i % w;
                    best_y = i / w;
                }
            }

            if (max_conf > conf_thresh_)
                pose.keypoints.emplace_back(
                    best_x / static_cast<float>(w),
                    best_y / static_cast<float>(h),
                    max_conf);
            else
                pose.keypoints.emplace_back(-1.0f, -1.0f, 0.0f);
        }

        for (auto& kp : pose.keypoints)
        {
            ctx.host_data.push_back(kp.x);
            ctx.host_data.push_back(kp.y);
            ctx.host_data.push_back(kp.confidence);
        }
    }
}

} // namespace anytrt
