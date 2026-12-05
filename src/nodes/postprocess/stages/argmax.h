#pragma once

#include "anytrt/stage.h"
#include "anytrt/stage_registry.h"

namespace anytrt
{

// CPU impl: argmax over channels on the host float buffer.
class ArgmaxStage : public IPostStage
{
public:
    DataForm inputForm() const override { return DataForm::kTensorHost; }
    DataForm outputForm() const override { return DataForm::kTensorHost; }
    void process(PostContext& ctx) override;
};

// GPU impl: runs before download, shrinking [B, C, H, W] float to
// [B, 1, H, W] int32 in device memory (D2H traffic drops by ~C*x).
class ArgmaxGpuStage : public IPostStage
{
public:
    DataForm inputForm() const override { return DataForm::kDeviceBlob; }
    DataForm outputForm() const override { return DataForm::kDeviceBlob; }
    void process(PostContext& ctx) override;
};

} // namespace anytrt
