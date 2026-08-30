#include "upload.h"

namespace anytrt
{

void UploadStage::process(PreContext& ctx)
{
    ctx.gpu_images.resize(ctx.batch_size);
    for (int i = 0; i < ctx.batch_size; ++i)
    {
        ctx.gpu_images[i].upload(ctx.cpu_images[i]);
    }
}

} // namespace anytrt
