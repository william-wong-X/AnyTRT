#pragma once

#include <vector>
#include <string>
#include "anytrt/stage.h"

namespace anytrt
{

class CtcDecodeStage : public IPostStage
{
public:
    void configureParams(const nlohmann::json& params) override;
    DataForm inputForm() const override { return DataForm::kTensorHost; }
    DataForm outputForm() const override { return DataForm::kTexts; }
    void process(PostContext& ctx) override;

private:
    std::vector<std::string> char_set_;
};

} // namespace anytrt
