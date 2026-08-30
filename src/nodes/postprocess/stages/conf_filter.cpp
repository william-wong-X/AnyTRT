#include "conf_filter.h"
#include "anytrt/types.h"

namespace anytrt
{

void ConfFilterStage::configureParams(const nlohmann::json& params)
{
    if (params.contains("threshold"))
        threshold_ = params["threshold"].get<float>();
}

void ConfFilterStage::process(PostContext& ctx)
{
    int batch_size = ctx.batch_size;
    int num_boxes = ctx.shape.size() >= 3 ? ctx.shape[1] : 0;
    int attrs = ctx.shape.size() >= 3 ? ctx.shape[2] : 0;
    int num_classes = attrs - 4;
    if (num_classes <= 0) return;

    ctx.detections.resize(batch_size);

    for (int b = 0; b < batch_size; ++b)
    {
        const float* data = ctx.host_data.data() + b * num_boxes * attrs;
        std::vector<DetectResult> dets;

        for (int i = 0; i < num_boxes; ++i)
        {
            const float* row = data + i * attrs;
            float cx = row[0], cy = row[1], w = row[2], h = row[3];

            float max_conf = 0.0f;
            int max_class = 0;
            for (int c = 0; c < num_classes; ++c)
            {
                if (row[4 + c] > max_conf)
                {
                    max_conf = row[4 + c];
                    max_class = c;
                }
            }

            if (max_conf < threshold_) continue;

            DetectResult det;
            det.bbox.x = cx - w / 2.0f;
            det.bbox.y = cy - h / 2.0f;
            det.bbox.width = w;
            det.bbox.height = h;
            det.class_id = max_class;
            det.confidence = max_conf;
            dets.push_back(det);
        }

        ctx.detections[b] = std::move(dets);
    }
}

} // namespace anytrt
