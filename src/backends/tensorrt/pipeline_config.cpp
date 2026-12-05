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
            if (item.contains("impl"))
                stage.impl = item["impl"].get<std::string>();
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

void fuseCanonicalPrepareChain(PipelineSpec& spec)
{
    auto& stages = spec.stages;
    size_t i = 0;

    while (i < stages.size())
    {
        if (stages[i].name == "prepare")
        {
            ++i;
            continue;
        }

        // Match the maximal contiguous run:
        //   [bgr2rgb]? [scale]? [normalize]? hwc2chw
        size_t j = i;
        bool swap_rb = false;
        bool has_scale = false;
        bool has_normalize = false;
        double factor = 1.0;
        std::vector<float> mean{0.0f, 0.0f, 0.0f};
        std::vector<float> stdv{1.0f, 1.0f, 1.0f};

        if (j < stages.size() && stages[j].name == "bgr2rgb")
        {
            swap_rb = true;
            ++j;
        }
        if (j < stages.size() && stages[j].name == "scale")
        {
            has_scale = true;
            factor = 1.0 / 255.0;
            if (stages[j].params.is_object() && stages[j].params.contains("factor"))
                factor = stages[j].params["factor"].get<double>();
            ++j;
        }
        if (j < stages.size() && stages[j].name == "normalize")
        {
            has_normalize = true;
            if (stages[j].params.is_object())
            {
                if (stages[j].params.contains("mean"))
                    mean = stages[j].params["mean"].get<std::vector<float>>();
                if (stages[j].params.contains("std"))
                    stdv = stages[j].params["std"].get<std::vector<float>>();
            }
            ++j;
        }
        if (j < stages.size() && stages[j].name == "hwc2chw")
        {
            // The run must sit right after uint8-producing stages, otherwise
            // the source dtype is unknown and the kernel would misread it.
            bool uint8_source = (i == 0);
            if (i > 0)
            {
                const std::string& prev = stages[i - 1].name;
                uint8_source = prev == "upload" || prev == "resize" ||
                               prev == "letterbox" || prev == "bgr2rgb";
            }

            if (uint8_source)
            {
                nlohmann::json p;
                p["swap_rb"] = swap_rb;
                p["factor"] = has_scale ? factor : 1.0;
                p["mean"] = mean;
                p["std"] = stdv;

                StageConfig prepare;
                prepare.name = "prepare";
                prepare.params = p;

                stages[i] = std::move(prepare);
                stages.erase(stages.begin() + i + 1, stages.begin() + j + 1);
                ++i;
                continue;
            }
        }

        ++i;
    }
}

} // namespace anytrt
