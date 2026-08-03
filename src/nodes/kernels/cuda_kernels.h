#pragma once

#include <cuda_runtime.h>

namespace anytrt
{
namespace kernels
{

void launchHWC2CHW(
    const float* src,
    float* dst,
    int batch,
    int channels,
    int height,
    int width,
    cudaStream_t stream);

void launchNormalizeHWC2CHW(
    const float* src,
    float* dst,
    int batch,
    int channels,
    int height,
    int width,
    const float* mean,
    const float* std,
    cudaStream_t stream);

void launchArgmax(
    const float* src,
    int* dst,
    int batch,
    int channels,
    int spatial_size,
    cudaStream_t stream);

void launchSoftmax(
    const float* src,
    float* dst,
    int batch,
    int num_classes,
    cudaStream_t stream);

} // namespace kernels
} // namespace anytrt
