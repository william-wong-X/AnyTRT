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
    std::string impl;   // "auto" | "gpu" | "cpu"; empty means auto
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

// Rewrites the canonical uint8 preprocess run [bgr2rgb]? [scale]? [normalize]?
// hwc2chw into a single "prepare" stage whose CUDA kernel does the whole pass
// (swap + scale + normalize + HWC2CHW) in one launch, writing directly into
// the engine input buffer. Only applies when the run is preceded by
// uint8-producing stages (upload/resize/letterbox/bgr2rgb or chain start).
void fuseCanonicalPrepareChain(PipelineSpec& spec);

} // namespace anytrt
