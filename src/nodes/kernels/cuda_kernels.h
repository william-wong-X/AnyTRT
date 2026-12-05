#pragma once

#include <cuda_runtime.h>
#include <stddef.h>

namespace anytrt
{
namespace kernels
{

// Per-image HWC(float, any row pitch) -> CHW(float, dense). dst points at the
// b-th plane of a dense NCHW buffer.
void launchHWC2CHW(
    const float* src,
    size_t src_step,
    float* dst,
    int channels,
    int height,
    int width,
    cudaStream_t stream);

// Fused preprocess: uint8 HWC (BGR or RGB) -> float32 CHW with optional
// channel swap, scale and per-channel (x - mean) / std normalization.
// One pass replaces the scale + normalize + hwc2chw stage sequence.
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
    cudaStream_t stream);

// Argmax over channels for dense [N, C, H, W] float input.
// dst: int32 [N, H, W].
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

// CTC front half: per-timestep argmax over classes for dense [B, T, C] float.
// dst: int32 [B, T]. Blank id is expected to be 0 (assembly runs on CPU).
void launchCtcArgmax(
    const float* src,
    int* dst,
    int batch,
    int seq_len,
    int num_classes,
    cudaStream_t stream);

// Pose heatmap front half: for dense [B, K*3, H, W] (or [B, K, 3, H, W],
// identical memory layout), find per-keypoint max of the confidence channel.
// dst: float [B, K, 3] = (x_norm, y_norm, max_conf).
void launchHeatmapArgmax(
    const float* src,
    float* dst,
    int batch,
    int num_keypoints,
    int height,
    int width,
    cudaStream_t stream);

} // namespace kernels
} // namespace anytrt
