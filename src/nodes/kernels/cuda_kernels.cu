#include "cuda_kernels.h"

namespace anytrt
{
namespace kernels
{

__global__ void hwc2chwKernel(
    const float* src,
    float* dst,
    int channels,
    int height,
    int width)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = channels * height * width;
    if (idx >= total) return;

    int c = idx / (height * width);
    int hw = idx % (height * width);
    int h = hw / width;
    int w = hw % width;

    int src_idx = h * width * channels + w * channels + c;
    dst[idx] = src[src_idx];
}

__global__ void normalizeHWC2CHWKernel(
    const float* src,
    float* dst,
    int channels,
    int height,
    int width,
    const float* mean,
    const float* std_val)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = channels * height * width;
    if (idx >= total) return;

    int c = idx / (height * width);
    int hw = idx % (height * width);
    int h = hw / width;
    int w = hw % width;

    int src_idx = h * width * channels + w * channels + c;
    float val = src[src_idx];
    dst[idx] = (val - mean[c]) / std_val[c];
}

__global__ void argmaxKernel(
    const float* src,
    int* dst,
    int channels,
    int spatial_size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= spatial_size) return;

    float max_val = src[idx];
    int max_idx = 0;
    for (int c = 1; c < channels; ++c)
    {
        float val = src[c * spatial_size + idx];
        if (val > max_val)
        {
            max_val = val;
            max_idx = c;
        }
    }
    dst[idx] = max_idx;
}

__global__ void softmaxKernel(
    const float* src,
    float* dst,
    int num_classes)
{
    int batch_idx = blockIdx.x;
    const float* in = src + batch_idx * num_classes;
    float* out = dst + batch_idx * num_classes;

    extern __shared__ float shared_data[];

    float max_val = in[0];
    for (int i = 1; i < num_classes; ++i)
    {
        max_val = fmaxf(max_val, in[i]);
    }

    float sum = 0.0f;
    for (int i = 0; i < num_classes; ++i)
    {
        out[i] = expf(in[i] - max_val);
        sum += out[i];
    }
    for (int i = 0; i < num_classes; ++i)
    {
        out[i] /= sum;
    }
}

void launchHWC2CHW(
    const float* src,
    float* dst,
    int batch,
    int channels,
    int height,
    int width,
    cudaStream_t stream)
{
    int total = batch * channels * height * width;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    hwc2chwKernel<<<blocks, threads, 0, stream>>>(
        src, dst, channels, height, width);
}

void launchNormalizeHWC2CHW(
    const float* src,
    float* dst,
    int batch,
    int channels,
    int height,
    int width,
    const float* mean,
    const float* std_val,
    cudaStream_t stream)
{
    int total = batch * channels * height * width;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    normalizeHWC2CHWKernel<<<blocks, threads, 0, stream>>>(
        src, dst, channels, height, width, mean, std_val);
}

void launchArgmax(
    const float* src,
    int* dst,
    int batch,
    int channels,
    int spatial_size,
    cudaStream_t stream)
{
    int threads = 256;
    int blocks = (spatial_size + threads - 1) / threads;
    for (int b = 0; b < batch; ++b)
    {
        argmaxKernel<<<blocks, threads, 0, stream>>>(
            src + b * channels * spatial_size,
            dst + b * spatial_size,
            channels,
            spatial_size);
    }
}

void launchSoftmax(
    const float* src,
    float* dst,
    int batch,
    int num_classes,
    cudaStream_t stream)
{
    int threads = 256;
    softmaxKernel<<<batch, threads, 0, stream>>>(
        src, dst, num_classes);
}

} // namespace kernels
} // namespace anytrt
