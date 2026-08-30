#pragma once

#include "anytrt/stage.h"

namespace anytrt
{

class Hwc2ChwStage : public IPreStage
{
public:
    DataForm inputForm() const override { return DataForm::kGpuMatBatch; }
    DataForm outputForm() const override { return DataForm::kDeviceBlob; }
    void process(PreContext& ctx) override;
};

} // namespace anytrt
