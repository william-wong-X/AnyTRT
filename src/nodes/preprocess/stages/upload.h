#pragma once

#include "anytrt/stage.h"
#include "anytrt/stage_registry.h"

namespace anytrt
{

class UploadStage : public IPreStage
{
public:
    DataForm inputForm() const override { return DataForm::kCpuMatBatch; }
    DataForm outputForm() const override { return DataForm::kGpuMatBatch; }
    void process(PreContext& ctx) override;
};

} // namespace anytrt
