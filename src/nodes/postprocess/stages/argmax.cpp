#include "argmax.h"

namespace anytrt
{

void ArgmaxStage::process(PostContext& ctx)
{
    if (ctx.shape.size() < 4) return;

    int batch = ctx.shape[0];
    int channels = ctx.shape[1];
    int h = ctx.shape[2];
    int w = ctx.shape[3];
    int spatial = h * w;

    std::vector<int32_t> argmax_result(batch * spatial);

    for (int b = 0; b < batch; ++b)
    {
        for (int i = 0; i < spatial; ++i)
        {
            float max_val = ctx.host_data[b * channels * spatial + i];
            int max_idx = 0;
            for (int c = 1; c < channels; ++c)
            {
                float val = ctx.host_data[b * channels * spatial + c * spatial + i];
                if (val > max_val)
                {
                    max_val = val;
                    max_idx = c;
                }
            }
            argmax_result[b * spatial + i] = max_idx;
        }
    }

    ctx.host_data.resize(batch * spatial);
    for (int i = 0; i < batch * spatial; ++i)
        ctx.host_data[i] = static_cast<float>(argmax_result[i]);

    ctx.shape = {batch, 1, h, w};
}

} // namespace anytrt
