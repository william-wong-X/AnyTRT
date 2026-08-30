#include "anytrt/pipeline_config.h"

#include <fstream>
#include <sstream>

namespace anytrt
{

namespace
{

EngineConfig parseEngineConfig(const nlohmann::json& j)
{
    EngineConfig cfg;
    if (j.contains("model_path"))
        cfg.model_path = j["model_path"].get<std::string>();
    if (j.contains("device_id"))
        cfg.device_id = j["device_id"].get<int>();
    if (j.contains("precision"))
    {
        std::string p = j["precision"].get<std::string>();
        if (p == "fp16" || p == "FP16")
            cfg.precision = Precision::kFP16;
        else if (p == "int8" || p == "INT8")
            cfg.precision = Precision::kINT8;
        else
            cfg.precision = Precision::kFP32;
    }

    if (j.contains("dynamic_batch"))
    {
        auto& db = j["dynamic_batch"];
        cfg.enable_dynamic_batch = db.value("enabled", false);
        cfg.opt_batch_size = db.value("opt", 1);
        cfg.max_batch_size = db.value("max", 1);
    }

    if (j.contains("calibration"))
    {
        auto& cal = j["calibration"];
        cfg.calib_data_dir = cal.value("data_dir", "");
        cfg.calib_cache_file = cal.value("cache_file", "calibration.cache");
        cfg.calib_batch_size = cal.value("batch_size", 1);
        cfg.calib_num_batches = cal.value("num_batches", 100);
    }

    return cfg;
}

PipelineSpec parsePipelineSpec(const nlohmann::json& j)
{
    PipelineSpec spec;

    if (j.contains("name") && !j.contains("pipeline"))
    {
        spec.preset_name = j["name"].get<std::string>();
        return spec;
    }

    if (j.contains("pipeline"))
    {
        for (auto& item : j["pipeline"])
        {
            StageConfig stage;
            stage.name = item["stage"].get<std::string>();
            if (item.contains("params"))
                stage.params = item["params"];
            spec.stages.push_back(std::move(stage));
        }
    }

    return spec;
}

} // anonymous namespace

PipelineConfig parsePipelineConfig(const std::string& json_path)
{
    std::ifstream file(json_path);
    if (!file.is_open())
    {
        throw std::runtime_error("Failed to open config file: " + json_path);
    }

    nlohmann::json j;
    file >> j;
    return parsePipelineConfigFromString(j.dump());
}

PipelineConfig parsePipelineConfigFromString(const std::string& json_str)
{
    auto j = nlohmann::json::parse(json_str);

    PipelineConfig config;

    if (j.contains("engine"))
    {
        config.engine = parseEngineConfig(j["engine"]);
    }

    if (j.contains("preprocess"))
    {
        config.preprocess = parsePipelineSpec(j["preprocess"]);
    }

    if (j.contains("postprocess"))
    {
        config.postprocess = parsePipelineSpec(j["postprocess"]);
    }

    return config;
}

} // namespace anytrt
