#pragma once

#include "anytrt/stage.h"
#include "anytrt/stage_registry.h"

namespace anytrt
{

// GPU chain: scale into the reusable per-image float pool.
class ScaleStage : public IPreStage
{
public:
    void configureParams(const nlohmann::json& params) override;
    DataForm inputForm() const override { return DataForm::kGpuMatBatch; }
    DataForm outputForm() const override { return DataForm::kGpuMatBatch; }
    void process(PreContext& ctx) override;

private:
    double factor_ = 1.0 / 255.0;
};

// CPU chain: scale into reusable CPU float buffers.
class ScaleCpuStage : public IPreStage
{
public:
    void configureParams(const nlohmann::json& params) override;
    DataForm inputForm() const override { return DataForm::kCpuMatBatch; }
    DataForm outputForm() const override { return DataForm::kCpuMatBatch; }
    void process(PreContext& ctx) override;

private:
    double factor_ = 1.0 / 255.0;
};

} // namespace anytrt
