#include "pose_heatmap_decode.h"

#include <cstring>

#include "../../kernels/cuda_kernels.h"

namespace anytrt
{

void PoseHeatmapDecodeStage::configureParams(const nlohmann::json& params)
{
    if (params.contains("conf_thresh"))
        conf_thresh_ = params["conf_thresh"].get<float>();
    // Keypoint count is derived from the output shape; the legacy
    // 'num_keypoints' param is accepted but no longer required.
}

void PoseHeatmapDecodeStage::assemble(
    const float* kps_host, int batch, int num_keypoints, PostContext& ctx)
{
    ctx.poses.resize(batch);
    for (int b = 0; b < batch; ++b)
    {
        PoseResult& pose = ctx.poses[b];
        pose.keypoints.clear();
        pose.keypoints.reserve(num_keypoints);
        for (int k = 0; k < num_keypoints; ++k)
        {
            const float* kp = kps_host + (size_t)(b * num_keypoints + k) * 3;
            if (kp[2] > conf_thresh_)
                pose.keypoints.emplace_back(kp[0], kp[1], kp[2]);
            else
                pose.keypoints.emplace_back(-1.0f, -1.0f, 0.0f);
        }
    }
}

void PoseHeatmapDecodeStage::process(PostContext& ctx)
{
    int batch, kps, h, w;
    if (ctx.shape.size() >= 5)
    {
        batch = ctx.shape[0];
        kps = ctx.shape[1];
        h = ctx.shape[3];
        w = ctx.shape[4];
    }
    else if (ctx.shape.size() == 4 && ctx.shape[1] % 3 == 0)
    {
        batch = ctx.shape[0];
        kps = ctx.shape[1] / 3;
        h = ctx.shape[2];
        w = ctx.shape[3];
    }
    else
    {
        return;
    }

    // CPU argmax per keypoint over the confidence channel.
    std::vector<float> kps_result(static_cast<size_t>(batch) * kps * 3);
    int spatial = h * w;
    for (int b = 0; b < batch; ++b)
    {
        for (int k = 0; k < kps; ++k)
        {
            const float* conf = ctx.host_data.data() +
                (size_t)(b * kps + k) * 3 * spatial + 2 * spatial;
            float max_conf = conf[0];
            int best_i = 0;
            for (int i = 1; i < spatial; ++i)
            {
                if (conf[i] > max_conf)
                {
                    max_conf = conf[i];
                    best_i = i;
                }
            }
            kps_result[(size_t)(b * kps + k) * 3 + 0] =
                static_cast<float>(best_i % w) / static_cast<float>(w);
            kps_result[(size_t)(b * kps + k) * 3 + 1] =
                static_cast<float>(best_i / w) / static_cast<float>(h);
            kps_result[(size_t)(b * kps + k) * 3 + 2] = max_conf;
        }
    }

    assemble(kps_result.data(), batch, kps, ctx);
}

PoseHeatmapDecodeGpuStage::~PoseHeatmapDecodeGpuStage()
{
    if (pinned_)
    {
        cudaFreeHost(pinned_);
        pinned_ = nullptr;
        pinned_bytes_ = 0;
    }
}

void PoseHeatmapDecodeGpuStage::process(PostContext& ctx)
{
    int batch, kps, h, w;
    if (ctx.shape.size() >= 5)
    {
        batch = ctx.shape[0];
        kps = ctx.shape[1];
        h = ctx.shape[3];
        w = ctx.shape[4];
    }
    else if (ctx.shape.size() == 4 && ctx.shape[1] % 3 == 0)
    {
        batch = ctx.shape[0];
        kps = ctx.shape[1] / 3;
        h = ctx.shape[2];
        w = ctx.shape[3];
    }
    else
    {
        return;
    }

    size_t out_bytes = static_cast<size_t>(batch) * kps * 3 * sizeof(float);
    if (pinned_bytes_ < out_bytes)
    {
        if (pinned_) cudaFreeHost(pinned_);
        CUDA_CHECK(cudaMallocHost(&pinned_, out_bytes));
        pinned_bytes_ = out_bytes;
    }

    void* ws = ensureDeviceBuffer(&ctx.device_ws, &ctx.device_ws_bytes, out_bytes);
    kernels::launchHeatmapArgmax(
        reinterpret_cast<const float*>(ctx.device_data),
        reinterpret_cast<float*>(ws),
        batch, kps, h, w, ctx.stream);

    ctx.device_data = ws;
    ctx.device_dtype = PostDType::kF32;
    ctx.shape = {batch, kps, 3};

    CUDA_CHECK(cudaMemcpyAsync(pinned_, ctx.device_data, out_bytes,
        cudaMemcpyDeviceToHost, ctx.stream));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream));

    assemble(reinterpret_cast<const float*>(pinned_), batch, kps, ctx);
}

} // namespace anytrt
