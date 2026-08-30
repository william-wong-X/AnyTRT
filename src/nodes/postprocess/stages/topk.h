#pragma once

#include "anytrt/stage.h"

namespace anytrt
{

class TopkStage : public IPostStage
{
public:
    void configureParams(const nlohmann::json& params) override;
    DataForm inputForm() const override { return DataForm::kTensorHost; }
    DataForm outputForm() const override { return DataForm::kClasses; }
    void process(PostContext& ctx) override;

private:
    int top_k_ = 5;
};

} // namespace anytrt
