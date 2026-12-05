#include "cuda_kernels.h"

namespace anytrt
{
namespace kernels
{

// ---------------------------------------------------------------------------
// Preprocess kernels
// ---------------------------------------------------------------------------

__global__ void hwc2chwKernel(
    const float* __restrict__ src,
    size_t src_step,
    float* __restrict__ dst,
    int channels,
    int height,
    int width)
{
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)channels * height * width;
    if (idx >= total) return;

    long tmp = idx;
    int w = (int)(tmp % width); tmp /= width;
    int h = (int)(tmp % height); tmp /= height;
    int c = (int)tmp;

    const float* row = src + (size_t)h * (src_step / sizeof(float));
    dst[idx] = row[(size_t)w * channels + c];
}

__global__ void prepareHWC2CHWKernel(
    const unsigned char* __restrict__ src,
    size_t src_step,
    float* __restrict__ dst,
    int channels,
    int height,
    int width,
    int swap_rb,
    float scale,
    const float* __restrict__ mean,
    const float* __restrict__ std_val)
{
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)channels * height * width;
    if (idx >= total) return;

    long tmp = idx;
    int w = (int)(tmp % width); tmp /= width;
    int h = (int)(tmp % height); tmp /= height;
    int c = (int)tmp;

    int src_c = c;
    if (swap_rb && channels == 3)
        src_c = (c == 0) ? 2 : (c == 2 ? 0 : 1);

    const unsigned char* row = src + (size_t)h * src_step;
    float v = static_cast<float>(row[(size_t)w * channels + src_c]);
    dst[idx] = (v * scale - mean[c]) / std_val[c];
}

// ---------------------------------------------------------------------------
// Postprocess kernels
// ---------------------------------------------------------------------------

__global__ void argmaxKernel(
    const float* __restrict__ src,
    int* __restrict__ dst,
    int channels,
    int spatial_size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= spatial_size) return;

    float max_val = src[idx];
    int max_idx = 0;
    for (int c = 1; c < channels; ++c)
    {
        float val = src[(size_t)c * spatial_size + idx];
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

__global__ void ctcArgmaxKernel(
    const float* __restrict__ src,
    int* __restrict__ dst,
    int batch,
    int seq_len,
    int num_classes)
{
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)batch * seq_len;
    if (idx >= total) return;

    const float* logits = src + idx * num_classes;
    float best_val = logits[0];
    int best_idx = 0;
    for (int c = 1; c < num_classes; ++c)
    {
        if (logits[c] > best_val)
        {
            best_val = logits[c];
            best_idx = c;
        }
    }
    dst[idx] = best_idx;
}

__global__ void heatmapArgmaxKernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int batch,
    int num_keypoints,
    int height,
    int width)
{
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)batch * num_keypoints;
    if (idx >= total) return;

    int spatial = height * width;
    // Memory layout [B, K, 3, H, W]: confidence channel is offset +2*spatial.
    const float* conf = src + (size_t)idx * 3 * spatial + 2 * spatial;

    float best_val = conf[0];
    int best_i = 0;
    for (int i = 1; i < spatial; ++i)
    {
        if (conf[i] > best_val)
        {
            best_val = conf[i];
            best_i = i;
        }
    }

    float* out = dst + idx * 3;
    out[0] = static_cast<float>(best_i % width) / static_cast<float>(width);
    out[1] = static_cast<float>(best_i / width) / static_cast<float>(height);
    out[2] = best_val;
}

// ---------------------------------------------------------------------------
// Launchers
// ---------------------------------------------------------------------------

void launchHWC2CHW(
    const float* src,
    size_t src_step,
    float* dst,
    int channels,
    int height,
    int width,
    cudaStream_t stream)
{
    long total = (long)channels * height * width;
    int threads = 256;
    long blocks = (total + threads - 1) / threads;
    hwc2chwKernel<<<(unsigned)blocks, threads, 0, stream>>>(
        src, src_step, dst, channels, height, width);
}

void launchPrepareHWC2CHW(
    const unsigned char* src,
    size_t src_step,
    float* dst,
    int channels,
    int height,
    int width,
    int swap_rb,
    float scale,
    const float* mean_dev,
    const float* std_dev,
    cudaStream_t stream)
{
    long total = (long)channels * height * width;
    int threads = 256;
    long blocks = (total + threads - 1) / threads;
    prepareHWC2CHWKernel<<<(unsigned)blocks, threads, 0, stream>>>(
        src, src_step, dst, channels, height, width,
        swap_rb, scale, mean_dev, std_dev);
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
    long blocks = ((long)spatial_size + threads - 1) / threads;
    for (int b = 0; b < batch; ++b)
    {
        argmaxKernel<<<(unsigned)blocks, threads, 0, stream>>>(
            src + (size_t)b * channels * spatial_size,
            dst + (size_t)b * spatial_size,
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

void launchCtcArgmax(
    const float* src,
    int* dst,
    int batch,
    int seq_len,
    int num_classes,
    cudaStream_t stream)
{
    long total = (long)batch * seq_len;
    int threads = 256;
    long blocks = (total + threads - 1) / threads;
    ctcArgmaxKernel<<<(unsigned)blocks, threads, 0, stream>>>(
        src, dst, batch, seq_len, num_classes);
}

void launchHeatmapArgmax(
    const float* src,
    float* dst,
    int batch,
    int num_keypoints,
    int height,
    int width,
    cudaStream_t stream)
{
    long total = (long)batch * num_keypoints;
    int threads = 64;
    long blocks = (total + threads - 1) / threads;
    heatmapArgmaxKernel<<<(unsigned)blocks, threads, 0, stream>>>(
        src, dst, batch, num_keypoints, height, width);
}

} // namespace kernels
} // namespace anytrt
