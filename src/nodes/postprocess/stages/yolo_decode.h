#pragma once

#include "anytrt/stage.h"

namespace anytrt
{

class YoloDecodeStage : public IPostStage
{
public:
    void configureParams(const nlohmann::json& params) override;
    DataForm inputForm() const override { return DataForm::kTensorHost; }
    DataForm outputForm() const override { return DataForm::kTensorHost; }
    void process(PostContext& ctx) override;

private:
    std::string layout_ = "cxcywh";
    bool apply_sigmoid_ = false;
};

} // namespace anytrt
