#include "hwc2chw.h"
#include "../../kernels/cuda_kernels.h"

namespace anytrt
{

void Hwc2ChwStage::process(PreContext& ctx)
{
    for (int b = 0; b < ctx.batch_size; ++b)
    {
        float* src_ptr = reinterpret_cast<float*>(ctx.gpu_images[b].data);
        float* dst_ptr = reinterpret_cast<float*>(
            static_cast<char*>(ctx.device_output) +
            b * ctx.channels * ctx.target_h * ctx.target_w * sizeof(float));

        kernels::launchHWC2CHW(
            src_ptr, dst_ptr, 1, ctx.channels, ctx.target_h, ctx.target_w,
            ctx.stream);
    }
}

} // namespace anytrt
