#pragma once

#include <vector>

#include "anytrt/stage.h"
#include "anytrt/stage_registry.h"

namespace anytrt
{

// GPU chain: convert to float32 then per-channel (x - mean) / std.
// mean/std live in 24 bytes of device memory uploaded once (never wrap host
// pointers into GpuMat headers).
class NormalizeStage : public IPreStage
{
public:
    ~NormalizeStage() override;
    void configureParams(const nlohmann::json& params) override;
    DataForm inputForm() const override { return DataForm::kGpuMatBatch; }
    DataForm outputForm() const override { return DataForm::kGpuMatBatch; }
    void process(PreContext& ctx) override;

private:
    void ensureDeviceParams();

    std::vector<float> mean_{0.0f, 0.0f, 0.0f};
    std::vector<float> std_{1.0f, 1.0f, 1.0f};

    float* d_mean_ = nullptr;
    float* d_std_ = nullptr;
    bool params_uploaded_ = false;
};

// CPU chain: per-channel (x - mean) / std on float32 Mats.
class NormalizeCpuStage : public IPreStage
{
public:
    void configureParams(const nlohmann::json& params) override;
    DataForm inputForm() const override { return DataForm::kCpuMatBatch; }
    DataForm outputForm() const override { return DataForm::kCpuMatBatch; }
    void process(PreContext& ctx) override;

private:
    std::vector<float> mean_{0.0f, 0.0f, 0.0f};
    std::vector<float> std_{1.0f, 1.0f, 1.0f};
};

} // namespace anytrt
