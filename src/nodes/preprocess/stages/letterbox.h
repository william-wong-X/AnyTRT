#pragma once

#include "anytrt/stage.h"
#include "anytrt/stage_registry.h"

namespace anytrt
{

// GPU chain: letterbox into the stacked uint8 workspace. The pad fill is done
// with GpuMat::setTo on device (no CPU Mat round trip).
class LetterboxStage : public IPreStage
{
public:
    void configureParams(const nlohmann::json& params) override;
    DataForm inputForm() const override { return DataForm::kGpuMatBatch; }
    DataForm outputForm() const override { return DataForm::kGpuMatBatch; }
    void process(PreContext& ctx) override;

private:
    int fill_ = 114;
};

// CPU chain: letterbox into reusable CPU buffers.
class LetterboxCpuStage : public IPreStage
{
public:
    void configureParams(const nlohmann::json& params) override;
    DataForm inputForm() const override { return DataForm::kCpuMatBatch; }
    DataForm outputForm() const override { return DataForm::kCpuMatBatch; }
    void process(PreContext& ctx) override;

private:
    int fill_ = 114;
};

} // namespace anytrt
