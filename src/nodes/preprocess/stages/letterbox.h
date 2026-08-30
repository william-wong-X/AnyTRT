#pragma once

#include "anytrt/stage.h"

namespace anytrt
{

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

} // namespace anytrt
