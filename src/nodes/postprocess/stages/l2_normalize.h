#pragma once

#include "anytrt/stage.h"

namespace anytrt
{

class L2NormalizeStage : public IPostStage
{
public:
    DataForm inputForm() const override { return DataForm::kTensorHost; }
    DataForm outputForm() const override { return DataForm::kFeatures; }
    void process(PostContext& ctx) override;
};

} // namespace anytrt
