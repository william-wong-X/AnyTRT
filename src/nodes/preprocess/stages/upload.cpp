#include "upload.h"

#include <opencv2/core/cuda.hpp>

namespace anytrt
{

UploadStage::~UploadStage() = default;

void UploadStage::process(PreContext& ctx)
{
    ctx.gpu_images.resize(ctx.batch_size);
    if (pinned_pool_.size() < static_cast<size_t>(ctx.batch_size))
        pinned_pool_.resize(ctx.batch_size);

    for (int i = 0; i < ctx.batch_size; ++i)
    {
        const cv::Mat& src = ctx.cpu_images[i];
        cv::cuda::HostMem& pin = pinned_pool_[i];
        if (pin.rows != src.rows || pin.cols != src.cols || pin.type() != src.type())
            pin = cv::cuda::HostMem(src.rows, src.cols, src.type(),
                cv::cuda::HostMem::AllocType::PAGE_LOCKED);

        src.copyTo(pin.createMatHeader());
        ctx.gpu_images[i].upload(pin.createMatHeader(), ctx.cv_stream);
    }
}

void UploadHostStage::process(PreContext& ctx)
{
    size_t bytes = ctx.host_blob.size() * sizeof(float);
    CUDA_CHECK(cudaMemcpyAsync(
        ctx.device_output, ctx.host_blob.data(), bytes,
        cudaMemcpyHostToDevice, ctx.stream));
}

} // namespace anytrt
