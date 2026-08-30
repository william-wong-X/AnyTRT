#pragma once

#include "anytrt/stage.h"

namespace anytrt
{

class ConfFilterStage : public IPostStage
{
public:
    void configureParams(const nlohmann::json& params) override;
    DataForm inputForm() const override { return DataForm::kTensorHost; }
    DataForm outputForm() const override { return DataForm::kBoxes; }
    void process(PostContext& ctx) override;

private:
    float threshold_ = 0.25f;
};

} // namespace anytrt
