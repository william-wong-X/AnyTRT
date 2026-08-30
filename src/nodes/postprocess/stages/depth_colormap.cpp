#include "depth_colormap.h"
#include <algorithm>
#include <opencv2/imgproc.hpp>

namespace anytrt
{

void DepthColormapStage::process(PostContext& ctx)
{
    if (ctx.shape.size() < 4) return;

    int batch = ctx.shape[0];
    int h = ctx.shape[2];
    int w = ctx.shape[3];
    int spatial = h * w;

    ctx.images.resize(batch);

    for (int b = 0; b < batch; ++b)
    {
        const float* depth = ctx.host_data.data() + b * spatial;
        float min_d = *std::min_element(depth, depth + spatial);
        float max_d = *std::max_element(depth, depth + spatial);
        float range = max_d - min_d;
        if (range < 1e-6f) range = 1.0f;

        cv::Mat depth_f(h, w, CV_32FC1);
        float* out = depth_f.ptr<float>();
        for (int i = 0; i < spatial; ++i)
            out[i] = (depth[i] - min_d) / range * 255.0f;

        cv::Mat depth_u8;
        depth_f.convertTo(depth_u8, CV_8UC1);
        cv::applyColorMap(depth_u8, ctx.images[b], cv::COLORMAP_JET);
    }

    ctx.shape = {batch, h, w, 3};
}

} // namespace anytrt
