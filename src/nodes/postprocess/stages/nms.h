#pragma once

#include "anytrt/stage.h"

namespace anytrt
{

class NmsStage : public IPostStage
{
public:
    void configureParams(const nlohmann::json& params) override;
    DataForm inputForm() const override { return DataForm::kBoxes; }
    DataForm outputForm() const override { return DataForm::kBoxes; }
    void process(PostContext& ctx) override;

private:
    float iou_threshold_ = 0.45f;
};

} // namespace anytrt
