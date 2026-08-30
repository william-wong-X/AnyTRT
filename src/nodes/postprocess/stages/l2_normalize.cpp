#include "l2_normalize.h"
#include <cmath>

namespace anytrt
{

void L2NormalizeStage::process(PostContext& ctx)
{
    if (ctx.shape.size() < 2) return;

    int batch = ctx.shape[0];
    int dim = ctx.shape[1];

    ctx.features.resize(batch);

    for (int b = 0; b < batch; ++b)
    {
        const float* feat = ctx.host_data.data() + b * dim;
        std::vector<float> out(feat, feat + dim);

        float norm = 0.0f;
        for (int i = 0; i < dim; ++i)
            norm += out[i] * out[i];
        norm = std::sqrt(norm) + 1e-6f;
        for (int i = 0; i < dim; ++i)
            out[i] /= norm;

        ctx.features[b] = std::move(out);
    }
}

} // namespace anytrt
