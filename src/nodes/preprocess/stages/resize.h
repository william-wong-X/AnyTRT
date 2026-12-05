#pragma once

#include "anytrt/stage.h"
#include "anytrt/stage_registry.h"

namespace anytrt
{

// GPU chain: resize into the stacked uint8 workspace (reused across frames).
class ResizeStage : public IPreStage
{
public:
    DataForm inputForm() const override { return DataForm::kGpuMatBatch; }
    DataForm outputForm() const override { return DataForm::kGpuMatBatch; }
    void process(PreContext& ctx) override;
};

// CPU chain: resize into reusable CPU buffers.
class ResizeCpuStage : public IPreStage
{
public:
    DataForm inputForm() const override { return DataForm::kCpuMatBatch; }
    DataForm outputForm() const override { return DataForm::kCpuMatBatch; }
    void process(PreContext& ctx) override;
};

} // namespace anytrt
