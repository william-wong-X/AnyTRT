#include "download.h"

#include <cstring>

namespace anytrt
{

DownloadStage::~DownloadStage()
{
    if (pinned_)
    {
        cudaFreeHost(pinned_);
        pinned_ = nullptr;
        pinned_bytes_ = 0;
    }
}

void DownloadStage::process(PostContext& ctx)
{
    size_t elems = 1;
    for (int d : ctx.shape) elems *= static_cast<size_t>(d);
    size_t bytes = elems * 4;

    if (pinned_bytes_ < bytes)
    {
        if (pinned_) cudaFreeHost(pinned_);
        CUDA_CHECK(cudaMallocHost(&pinned_, bytes));
        pinned_bytes_ = bytes;
    }

    CUDA_CHECK(cudaMemcpyAsync(pinned_, ctx.device_data, bytes,
        cudaMemcpyDeviceToHost, ctx.stream));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream));

    ctx.host_data.resize(elems);
    if (ctx.device_dtype == PostDType::kI32)
    {
        const int* src = reinterpret_cast<const int*>(pinned_);
        for (size_t i = 0; i < elems; ++i)
            ctx.host_data[i] = static_cast<float>(src[i]);
        ctx.device_dtype = PostDType::kF32;
    }
    else
    {
        std::memcpy(ctx.host_data.data(), pinned_, bytes);
    }
}

} // namespace anytrt
