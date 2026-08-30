#pragma once

#include "anytrt/stage.h"

namespace anytrt
{

class PoseHeatmapDecodeStage : public IPostStage
{
public:
    void configureParams(const nlohmann::json& params) override;
    DataForm inputForm() const override { return DataForm::kTensorHost; }
    DataForm outputForm() const override { return DataForm::kTensorHost; }
    void process(PostContext& ctx) override;

private:
    float conf_thresh_ = 0.3f;
    int num_keypoints_ = 17;
};

} // namespace anytrt
