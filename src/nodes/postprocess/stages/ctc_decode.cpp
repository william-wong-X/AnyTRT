#include "ctc_decode.h"

#include <cstring>

#include "../../kernels/cuda_kernels.h"

namespace anytrt
{

void CtcDecodeStage::configureParams(const nlohmann::json& params)
{
    if (params.contains("char_set"))
        char_set_ = params["char_set"].get<std::vector<std::string>>();
}

void CtcDecodeStage::assemble(
    const std::vector<int>& ids, int batch, int seq_len, PostContext& ctx)
{
    ctx.texts.resize(batch);
    for (int b = 0; b < batch; ++b)
    {
        std::vector<std::string> seq;
        int prev = -1;
        for (int t = 0; t < seq_len; ++t)
        {
            int best = ids[b * seq_len + t];
            if (best != 0 && best != prev)
            {
                if (best > 0 && best < static_cast<int>(char_set_.size()))
                    seq.push_back(char_set_[best]);
            }
            prev = best;
        }
        ctx.texts[b] = std::move(seq);
    }
}

void CtcDecodeStage::process(PostContext& ctx)
{
    if (ctx.shape.size() < 3) return;

    int batch = ctx.shape[0];
    int seq_len = ctx.shape[1];
    int num_classes = ctx.shape[2];

    std::vector<int> ids(batch * seq_len);
    for (int i = 0; i < batch * seq_len; ++i)
    {
        const float* logits = ctx.host_data.data() + (size_t)i * num_classes;
        int best = 0;
        for (int c = 1; c < num_classes; ++c)
        {
            if (logits[c] > logits[best])
                best = c;
        }
        ids[i] = best;
    }

    assemble(ids, batch, seq_len, ctx);
    ctx.shape = {batch, seq_len};
}

CtcDecodeGpuStage::~CtcDecodeGpuStage()
{
    if (pinned_)
    {
        cudaFreeHost(pinned_);
        pinned_ = nullptr;
        pinned_bytes_ = 0;
    }
}

void CtcDecodeGpuStage::process(PostContext& ctx)
{
    if (ctx.shape.size() < 3) return;

    int batch = ctx.shape[0];
    int seq_len = ctx.shape[1];
    int num_classes = ctx.shape[2];
    size_t id_bytes = static_cast<size_t>(batch) * seq_len * sizeof(int);

    if (pinned_bytes_ < id_bytes)
    {
        if (pinned_) cudaFreeHost(pinned_);
        CUDA_CHECK(cudaMallocHost(&pinned_, id_bytes));
        pinned_bytes_ = id_bytes;
    }

    void* ws = ensureDeviceBuffer(&ctx.device_ws, &ctx.device_ws_bytes, id_bytes);
    kernels::launchCtcArgmax(
        reinterpret_cast<const float*>(ctx.device_data),
        reinterpret_cast<int*>(ws),
        batch, seq_len, num_classes, ctx.stream);

    ctx.device_data = ws;
    ctx.device_dtype = PostDType::kI32;
    ctx.shape = {batch, seq_len};

    // The id matrix is tiny ([B, T] ints): stage it through pinned memory.
    CUDA_CHECK(cudaMemcpyAsync(pinned_, ctx.device_data, id_bytes,
        cudaMemcpyDeviceToHost, ctx.stream));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream));

    std::vector<int> ids(batch * seq_len);
    std::memcpy(ids.data(), pinned_, id_bytes);

    assemble(ids, batch, seq_len, ctx);
}

} // namespace anytrt
