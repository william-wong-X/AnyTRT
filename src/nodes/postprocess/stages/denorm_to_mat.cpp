#include "denorm_to_mat.h"
#include <algorithm>

namespace anytrt
{

void DenormToMatStage::process(PostContext& ctx)
{
    if (ctx.shape.size() < 4) return;

    int batch = ctx.shape[0];
    int c = ctx.shape[1];
    int h = ctx.shape[2];
    int w = ctx.shape[3];

    ctx.images.resize(batch);

    for (int b = 0; b < batch; ++b)
    {
        const float* data = ctx.host_data.data() + b * c * h * w;
        cv::Mat sr(h, w, CV_32FC3);

        for (int hi = 0; hi < h; ++hi)
        {
            for (int wi = 0; wi < w; ++wi)
            {
                for (int ci = 0; ci < c; ++ci)
                {
                    float val = data[ci * h * w + hi * w + wi];
                    val = std::max(0.0f, std::min(1.0f, val));
                    sr.at<cv::Vec3f>(hi, wi)[ci] = val;
                }
            }
        }

        cv::Mat sr_u8;
        sr.convertTo(sr_u8, CV_8UC3, 255.0);
        ctx.images[b] = sr_u8;
    }

    ctx.shape = {batch, h, w, 3};
}

} // namespace anytrt
