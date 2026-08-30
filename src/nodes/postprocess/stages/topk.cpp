#include "topk.h"
#include <algorithm>
#include "anytrt/types.h"

namespace anytrt
{

void TopkStage::configureParams(const nlohmann::json& params)
{
    if (params.contains("k"))
        top_k_ = params["k"].get<int>();
}

void TopkStage::process(PostContext& ctx)
{
    int batch_size = ctx.batch_size;
    int num_classes = ctx.shape.size() >= 2 ? ctx.shape[ctx.shape.size() - 1] : 0;
    if (num_classes <= 0) return;

    ctx.classifications.resize(batch_size);

    for (int b = 0; b < batch_size; ++b)
    {
        const float* scores = ctx.host_data.data() + b * num_classes;

        std::vector<int> indices(num_classes);
        for (int i = 0; i < num_classes; ++i)
            indices[i] = i;

        int k = std::min(top_k_, num_classes);
        std::partial_sort(indices.begin(), indices.begin() + k, indices.end(),
            [&scores](int a, int b) { return scores[a] > scores[b]; });

        ClassifyResult result;
        result.class_id = indices[0];
        result.confidence = scores[indices[0]];
        for (int i = 0; i < k; ++i)
            result.top_k.emplace_back(indices[i], scores[indices[i]]);

        ctx.classifications[b] = std::move(result);
    }
}

} // namespace anytrt
