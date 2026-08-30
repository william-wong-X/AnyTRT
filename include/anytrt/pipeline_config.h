#pragma once

#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "anytrt/types.h"

namespace anytrt
{

struct StageConfig
{
    std::string name;
    nlohmann::json params;
};

struct PipelineSpec
{
    std::string preset_name;
    std::vector<StageConfig> stages;
    bool isPreset() const { return !preset_name.empty(); }
};

struct PipelineConfig
{
    EngineConfig engine;

    PipelineSpec preprocess;
    PipelineSpec postprocess;
};

PipelineConfig parsePipelineConfig(const std::string& json_path);
PipelineConfig parsePipelineConfigFromString(const std::string& json_str);

} // namespace anytrt
