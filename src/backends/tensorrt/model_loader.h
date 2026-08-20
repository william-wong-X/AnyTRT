#pragma once

#include <string>
#include <vector>

#include <NvInfer.h>

#include "anytrt/types.h"

namespace anytrt
{

class ModelLoader
{
public:
    static std::vector<char> loadEngineFile(const std::string& engine_path);

    static std::vector<char> buildFromOnnx(
        const std::string& onnx_path,
        nvinfer1::ILogger& logger,
        const EngineConfig& config);

    static void saveEngineFile(
        const std::vector<char>& engine_data,
        const std::string& engine_path);

private:
    static std::string getEngineCachePath(
        const std::string& onnx_path,
        const EngineConfig& config);
    static bool isCacheValid(
        const std::string& onnx_path,
        const std::string& engine_path);
};

} // namespace anytrt
