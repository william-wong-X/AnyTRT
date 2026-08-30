#pragma once

#include "anytrt/stage.h"

namespace anytrt
{

class Bgr2RgbStage : public IPreStage
{
public:
    DataForm inputForm() const override { return DataForm::kGpuMatBatch; }
    DataForm outputForm() const override { return DataForm::kGpuMatBatch; }
    void process(PreContext& ctx) override;
};

} // namespace anytrt
