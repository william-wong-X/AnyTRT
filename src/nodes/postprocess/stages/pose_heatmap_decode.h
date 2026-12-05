#pragma once

#include "anytrt/stage.h"
#include "anytrt/stage_registry.h"

namespace anytrt
{

// CPU impl: per-keypoint argmax over the confidence heatmap channel.
// Input shapes: [B, K, 3, H, W] or [B, K*3, H, W] (identical layout).
class PoseHeatmapDecodeStage : public IPostStage
{
public:
    void configureParams(const nlohmann::json& params) override;
    DataForm inputForm() const override { return DataForm::kTensorHost; }
    DataForm outputForm() const override { return DataForm::kTensorHost; }
    void process(PostContext& ctx) override;

protected:
    void assemble(const float* kps_host, int batch, int num_keypoints,
        PostContext& ctx);

    float conf_thresh_ = 0.3f;
};

// GPU impl: heatmap argmax runs on device ([B, K*3, H, W] float -> [B, K, 3]
// float); only the tiny keypoint block crosses to the host for assembly.
class PoseHeatmapDecodeGpuStage : public PoseHeatmapDecodeStage
{
public:
    DataForm inputForm() const override { return DataForm::kDeviceBlob; }
    DataForm outputForm() const override { return DataForm::kTensorHost; }
    void process(PostContext& ctx) override;
    ~PoseHeatmapDecodeGpuStage() override;

private:
    void* pinned_ = nullptr;
    size_t pinned_bytes_ = 0;
};

} // namespace anytrt
