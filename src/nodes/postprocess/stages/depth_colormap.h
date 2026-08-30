#pragma once

#include "anytrt/stage.h"

namespace anytrt
{

class DepthColormapStage : public IPostStage
{
public:
    DataForm inputForm() const override { return DataForm::kTensorHost; }
    DataForm outputForm() const override { return DataForm::kImages; }
    void process(PostContext& ctx) override;
};

} // namespace anytrt
