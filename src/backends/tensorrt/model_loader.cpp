#include "model_loader.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>

#include <NvInfer.h>
#include <NvOnnxParser.h>

#include "int8_calibrator.h"

namespace anytrt
{

namespace fs = std::filesystem;

std::vector<char> ModelLoader::loadEngineFile(const std::string& engine_path)
{
    std::ifstream file(engine_path, std::ios::binary | std::ios::ate);
    if (!file.is_open())
    {
        throw std::runtime_error("Failed to open engine file: " + engine_path);
    }

    size_t size = file.tellg();
    file.seekg(0, std::ios::beg);

    std::vector<char> engine_data(size);
    file.read(engine_data.data(), size);
    return engine_data;
}

std::string ModelLoader::getEngineCachePath(
    const std::string& onnx_path,
    const EngineConfig& config)
{
    fs::path onnx_file(onnx_path);
    std::string stem = onnx_file.stem().string();

    std::ostringstream oss;
    oss << stem << "_"
        << static_cast<int>(config.precision) << "_"
        << "b" << config.max_batch_size << "_"
        << "o" << config.opt_batch_size;

    return (onnx_file.parent_path() / (oss.str() + ".engine")).string();
}

bool ModelLoader::isCacheValid(
    const std::string& onnx_path,
    const std::string& engine_path)
{
    if (!fs::exists(engine_path))
    {
        return false;
    }

    auto onnx_time = fs::last_write_time(onnx_path);
    auto engine_time = fs::last_write_time(engine_path);
    return engine_time >= onnx_time;
}

std::vector<char> ModelLoader::buildFromOnnx(
    const std::string& onnx_path,
    nvinfer1::ILogger& logger,
    const EngineConfig& config)
{
    std::string engine_path = getEngineCachePath(onnx_path, config);

    if (isCacheValid(onnx_path, engine_path))
    {
        return loadEngineFile(engine_path);
    }

    auto builder = std::unique_ptr<nvinfer1::IBuilder>(
        nvinfer1::createInferBuilder(logger));
    if (!builder)
    {
        throw std::runtime_error("Failed to create TensorRT builder");
    }

    auto network = std::unique_ptr<nvinfer1::INetworkDefinition>(
        builder->createNetworkV2(0));
    if (!network)
    {
        throw std::runtime_error("Failed to create TensorRT network");
    }

    auto parser = std::unique_ptr<nvonnxparser::IParser>(
        nvonnxparser::createParser(*network, logger));
    if (!parser)
    {
        throw std::runtime_error("Failed to create ONNX parser");
    }

    if (!parser->parseFromFile(onnx_path.c_str(),
            static_cast<int>(nvinfer1::ILogger::Severity::kWARNING)))
    {
        throw std::runtime_error("Failed to parse ONNX file: " + onnx_path);
    }

    auto config_ptr = std::unique_ptr<nvinfer1::IBuilderConfig>(
        builder->createBuilderConfig());
    if (!config_ptr)
    {
        throw std::runtime_error("Failed to create builder config");
    }

    config_ptr->setMemoryPoolLimit(
        nvinfer1::MemoryPoolType::kWORKSPACE, 1ULL << 30);

    // Create a single optimization profile that covers all dynamic inputs.
    // Only batch (dimension 0) is supported as dynamic; any other dynamic
    // dimension in the ONNX model is rejected with a clear error.
    nvinfer1::IOptimizationProfile* profile =
        builder->createOptimizationProfile();
    bool has_dynamic = false;
    bool needs_profile = config.enable_dynamic_batch;

    for (int i = 0; i < network->getNbInputs(); ++i)
    {
        auto* input = network->getInput(i);
        nvinfer1::Dims dims = input->getDimensions();
        std::string name = input->getName();

        for (int d = 0; d < dims.nbDims; ++d)
        {
            if (dims.d[d] == -1)
            {
                if (d == 0)
                {
                    has_dynamic = true;
                    if (!needs_profile)
                    {
                        throw std::runtime_error(
                            "Model has dynamic batch dimension but "
                            "enable_dynamic_batch is false");
                    }
                }
                else
                {
                    throw std::runtime_error(
                        "Unsupported dynamic dimension: input '" + name +
                        "' has dynamic dimension at index " + std::to_string(d) +
                        ". Only the batch dimension (index 0) is supported.");
                }
            }
        }
    }

    if (has_dynamic && needs_profile)
    {
        if (!profile)
        {
            throw std::runtime_error("Failed to create optimization profile");
        }

        for (int i = 0; i < network->getNbInputs(); ++i)
        {
            auto* input = network->getInput(i);
            nvinfer1::Dims dims = input->getDimensions();

            nvinfer1::Dims min_shape = dims;
            nvinfer1::Dims opt_shape = dims;
            nvinfer1::Dims max_shape = dims;
            if (dims.d[0] == -1)
            {
                min_shape.d[0] = 1;
                opt_shape.d[0] = config.opt_batch_size;
                max_shape.d[0] = config.max_batch_size;
            }

            const char* name = input->getName();
            profile->setDimensions(name,
                nvinfer1::OptProfileSelector::kMIN, min_shape);
            profile->setDimensions(name,
                nvinfer1::OptProfileSelector::kOPT, opt_shape);
            profile->setDimensions(name,
                nvinfer1::OptProfileSelector::kMAX, max_shape);
        }

        config_ptr->addOptimizationProfile(profile);
    }

    uint32_t flags = 0;
    std::unique_ptr<Int8Calibrator> calibrator;
    if (config.precision == Precision::kFP16)
    {
        flags |= 1U << static_cast<uint32_t>(nvinfer1::BuilderFlag::kFP16);
    }
    else if (config.precision == Precision::kINT8)
    {
        flags |= 1U << static_cast<uint32_t>(nvinfer1::BuilderFlag::kINT8);
        calibrator = std::make_unique<Int8Calibrator>(
            config.calib_data_dir,
            config.calib_batch_size,
            config.calib_num_batches,
            config.calib_cache_file);
        config_ptr->setInt8Calibrator(calibrator.get());
    }
    config_ptr->setFlags(flags);

    auto serialized = std::unique_ptr<nvinfer1::IHostMemory>(
        builder->buildSerializedNetwork(*network, *config_ptr));
    if (!serialized)
    {
        throw std::runtime_error("Failed to build engine");
    }

    std::vector<char> engine_data(
        static_cast<const char*>(serialized->data()),
        static_cast<const char*>(serialized->data()) + serialized->size());

    saveEngineFile(engine_data, engine_path);
    return engine_data;
}

void ModelLoader::saveEngineFile(
    const std::vector<char>& engine_data,
    const std::string& engine_path)
{
    fs::path dir = fs::path(engine_path).parent_path();
    if (!dir.empty() && !fs::exists(dir))
    {
        fs::create_directories(dir);
    }

    std::ofstream file(engine_path, std::ios::binary);
    if (!file.is_open())
    {
        throw std::runtime_error("Failed to save engine file: " + engine_path);
    }
    file.write(engine_data.data(), engine_data.size());
}

} // namespace anytrt
