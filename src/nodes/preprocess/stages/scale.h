#pragma once

#include "anytrt/stage.h"

namespace anytrt
{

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

} // namespace anytrt
