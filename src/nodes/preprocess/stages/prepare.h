#pragma once

#include "anytrt/stage.h"
#include "anytrt/stage_registry.h"

namespace anytrt
{

// GPU chain, canonical fusion endpoint: single-kernel preprocess pass.
// uint8 HWC (optionally BGR) -> float32 CHW with optional scale and
// per-channel (x - mean) / std, written directly into the engine input
// buffer. Replaces the contiguous [bgr2rgb] scale normalize hwc2chw run;
// loadFromConfig fuses such runs automatically (see
// fuseCanonicalPrepareChain in pipeline_config.h).
//
// Requires equal-size continuous inputs (resize/letterbox output).
class PrepareStage : public IPreStage
{
public:
    ~PrepareStage() override;
    void configureParams(const nlohmann::json& params) override;
    DataForm inputForm() const override { return DataForm::kGpuMatBatch; }
    DataForm outputForm() const override { return DataForm::kDeviceBlob; }
    void process(PreContext& ctx) override;

private:
    void ensureDeviceParams();

    bool swap_rb_ = false;
    float scale_ = 1.0f;
    float mean_[3] = {0.0f, 0.0f, 0.0f};
    float std_[3] = {1.0f, 1.0f, 1.0f};

    float* d_mean_ = nullptr;
    float* d_std_ = nullptr;
    bool params_uploaded_ = false;
};

} // namespace anytrt
