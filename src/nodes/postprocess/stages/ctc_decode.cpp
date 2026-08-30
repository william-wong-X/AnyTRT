#include "ctc_decode.h"

namespace anytrt
{

void CtcDecodeStage::configureParams(const nlohmann::json& params)
{
    if (params.contains("char_set"))
        char_set_ = params["char_set"].get<std::vector<std::string>>();
}

void CtcDecodeStage::process(PostContext& ctx)
{
    if (ctx.shape.size() < 3) return;

    int batch = ctx.shape[0];
    int seq_len = ctx.shape[1];
    int num_classes = ctx.shape[2];

    ctx.texts.resize(batch);

    for (int b = 0; b < batch; ++b)
    {
        std::vector<std::string> seq;
        int prev = -1;

        for (int t = 0; t < seq_len; ++t)
        {
            const float* logits = ctx.host_data.data()
                + b * seq_len * num_classes + t * num_classes;

            int best = 0;
            for (int c = 1; c < num_classes; ++c)
            {
                if (logits[c] > logits[best])
                    best = c;
            }

            if (best != 0 && best != prev)
            {
                if (best >= 0 && best < static_cast<int>(char_set_.size()))
                    seq.push_back(char_set_[best]);
            }
            prev = best;
        }

        ctx.texts[b] = std::move(seq);
    }
}

} // namespace anytrt
