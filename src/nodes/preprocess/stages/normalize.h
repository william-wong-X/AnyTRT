#pragma once

#include <vector>
#include "anytrt/stage.h"

namespace anytrt
{

class NormalizeStage : public IPreStage
{
public:
    void configureParams(const nlohmann::json& params) override;
    DataForm inputForm() const override { return DataForm::kGpuMatBatch; }
    DataForm outputForm() const override { return DataForm::kGpuMatBatch; }
    void process(PreContext& ctx) override;

private:
    std::vector<float> mean_{0.0f, 0.0f, 0.0f};
    std::vector<float> std_{1.0f, 1.0f, 1.0f};
};

} // namespace anytrt
