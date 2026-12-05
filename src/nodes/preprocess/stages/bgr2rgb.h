#pragma once

#include "anytrt/stage.h"
#include "anytrt/stage_registry.h"

namespace anytrt
{

// GPU chain: in-place BGR->RGB channel swap, pure device operation.
class Bgr2RgbStage : public IPreStage
{
public:
    DataForm inputForm() const override { return DataForm::kGpuMatBatch; }
    DataForm outputForm() const override { return DataForm::kGpuMatBatch; }
    void process(PreContext& ctx) override;
};

// CPU chain: in-place cvtColor on the CPU image batch.
class Bgr2RgbCpuStage : public IPreStage
{
public:
    DataForm inputForm() const override { return DataForm::kCpuMatBatch; }
    DataForm outputForm() const override { return DataForm::kCpuMatBatch; }
    void process(PreContext& ctx) override;
};

} // namespace anytrt
