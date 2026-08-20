#include "anytrt/tensorrt_engine.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <numeric>

#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_runtime.h>

#include "model_loader.h"
#include "anytrt/processor_registry.h"

namespace anytrt
{

namespace fs = std::filesystem;

namespace
{

size_t getDataTypeSize(nvinfer1::DataType type)
{
    switch (type)
    {
    case nvinfer1::DataType::kFLOAT:
        return 4;
    case nvinfer1::DataType::kHALF:
        return 2;
    case nvinfer1::DataType::kINT8:
        return 1;
    case nvinfer1::DataType::kINT32:
        return 4;
    case nvinfer1::DataType::kBOOL:
        return 1;
    case nvinfer1::DataType::kUINT8:
        return 1;
    case nvinfer1::DataType::kBF16:
        return 2;
    case nvinfer1::DataType::kINT64:
        return 8;
    case nvinfer1::DataType::kFP8:
        return 1;
    default:
        return 4;
    }
}

size_t getVolume(const nvinfer1::Dims& dims)
{
    size_t vol = 1;
    for (int i = 0; i < dims.nbDims; ++i)
    {
        vol *= static_cast<size_t>(dims.d[i]);
    }
    return vol;
}

} // anonymous namespace

TensorRTEngine::TensorRTEngine(const EngineConfig& config)
    : config_(config)
{
}

TensorRTEngine::~TensorRTEngine()
{
    for (void* buf : device_buffers_)
    {
        if (buf)
        {
            cudaFree(buf);
        }
    }
}

void TensorRTEngine::initGPU()
{
    CUDA_CHECK(cudaSetDevice(config_.device_id));
    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (config_.device_id >= device_count)
    {
        throw std::runtime_error(
            "Invalid GPU device ID: " + std::to_string(config_.device_id));
    }

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, config_.device_id));
}

void TensorRTEngine::load(const std::string& model_path)
{
    initGPU();

    initLibNvInferPlugins(static_cast<void*>(&logger_), "");

    std::string ext = fs::path(model_path).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);

    if (ext == ".onnx")
    {
        buildEngine(model_path);
    }
    else if (ext == ".engine" || ext == ".plan")
    {
        auto data = ModelLoader::loadEngineFile(model_path);
        loadEngine(data);
    }
    else
    {
        throw std::runtime_error("Unsupported model format: " + ext);
    }

    setupContext();
    allocateBuffers();
}

void TensorRTEngine::buildEngine(const std::string& onnx_path)
{
    auto engine_data = ModelLoader::buildFromOnnx(onnx_path, logger_, config_);
    loadEngine(engine_data);
}

void TensorRTEngine::loadEngine(const std::vector<char>& engine_data)
{
    runtime_.reset(nvinfer1::createInferRuntime(logger_));
    if (!runtime_)
    {
        throw std::runtime_error("Failed to create TensorRT runtime");
    }

    engine_.reset(runtime_->deserializeCudaEngine(
        engine_data.data(), engine_data.size()));
    if (!engine_)
    {
        throw std::runtime_error("Failed to deserialize engine");
    }
}

void TensorRTEngine::setupContext()
{
    context_.reset(engine_->createExecutionContext());
    if (!context_)
    {
        throw std::runtime_error("Failed to create execution context");
    }
}

void TensorRTEngine::allocateBuffers()
{
    int32_t nb_tensors = engine_->getNbIOTensors();
    device_buffers_.resize(nb_tensors);
    buffer_sizes_.resize(nb_tensors);

    for (int32_t i = 0; i < nb_tensors; ++i)
    {
        const char* name = engine_->getIOTensorName(i);
        nvinfer1::Dims dims = engine_->getTensorShape(name);
        nvinfer1::DataType dtype = engine_->getTensorDataType(name);

        size_t byte_size = getVolume(dims) * getDataTypeSize(dtype);
        buffer_sizes_[i] = byte_size;

        CUDA_CHECK(cudaMalloc(&device_buffers_[i], byte_size));
    }
}

std::vector<TensorInfo> TensorRTEngine::getInputTensors() const
{
    std::vector<TensorInfo> inputs;
    int32_t nb_tensors = engine_->getNbIOTensors();

    for (int32_t i = 0; i < nb_tensors; ++i)
    {
        const char* name = engine_->getIOTensorName(i);
        if (engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT)
        {
            nvinfer1::Dims dims = engine_->getTensorShape(name);
            TensorInfo info;
            info.name = name;
            info.dims.assign(dims.d, dims.d + dims.nbDims);
            info.byte_size = buffer_sizes_[i];
            inputs.push_back(info);
        }
    }
    return inputs;
}

std::vector<TensorInfo> TensorRTEngine::getOutputTensors() const
{
    std::vector<TensorInfo> outputs;
    int32_t nb_tensors = engine_->getNbIOTensors();

    for (int32_t i = 0; i < nb_tensors; ++i)
    {
        const char* name = engine_->getIOTensorName(i);
        if (engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kOUTPUT)
        {
            nvinfer1::Dims dims = engine_->getTensorShape(name);
            TensorInfo info;
            info.name = name;
            info.dims.assign(dims.d, dims.d + dims.nbDims);
            info.byte_size = buffer_sizes_[i];
            outputs.push_back(info);
        }
    }
    return outputs;
}

void TensorRTEngine::infer(
    const std::vector<void*>& inputs,
    const std::vector<void*>& outputs,
    int batch_size)
{
    int32_t nb_tensors = engine_->getNbIOTensors();
    int input_idx = 0;
    int output_idx = 0;
    int nb_inputs = 0;
    int nb_outputs = 0;

    for (int32_t i = 0; i < nb_tensors; ++i)
    {
        const char* name = engine_->getIOTensorName(i);
        if (engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT)
            ++nb_inputs;
        else
            ++nb_outputs;
    }

    if (inputs.size() < static_cast<size_t>(nb_inputs))
    {
        throw std::runtime_error(
            "Too few input buffers: got " + std::to_string(inputs.size()) +
            ", expected " + std::to_string(nb_inputs));
    }
    if (outputs.size() < static_cast<size_t>(nb_outputs))
    {
        throw std::runtime_error(
            "Too few output buffers: got " + std::to_string(outputs.size()) +
            ", expected " + std::to_string(nb_outputs));
    }

    for (int32_t i = 0; i < nb_tensors; ++i)
    {
        const char* name = engine_->getIOTensorName(i);

        if (engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT)
        {
            nvinfer1::Dims shape = engine_->getTensorShape(name);
            if (config_.enable_dynamic_batch)
            {
                shape.d[0] = batch_size;
                context_->setInputShape(name, shape);
            }
            else if (shape.d[0] == -1)
            {
                throw std::runtime_error(
                    "Dynamic input '" + std::string(name) +
                    "' requires enable_dynamic_batch = true");
            }

            nvinfer1::Dims bound = context_->getTensorShape(name);
            size_t bytes = getVolume(bound) * getDataTypeSize(
                engine_->getTensorDataType(name));

            CUDA_CHECK(cudaMemcpyAsync(
                device_buffers_[i],
                inputs[input_idx],
                bytes,
                cudaMemcpyHostToDevice,
                stream_));
            context_->setTensorAddress(name, device_buffers_[i]);
            ++input_idx;
        }
        else
        {
            context_->setTensorAddress(name, device_buffers_[i]);
            ++output_idx;
        }
    }

    if (!context_->enqueueV3(stream_))
    {
        throw std::runtime_error("TensorRT inference failed");
    }

    output_idx = 0;
    for (int32_t i = 0; i < nb_tensors; ++i)
    {
        const char* name = engine_->getIOTensorName(i);
        if (engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kOUTPUT)
        {
            nvinfer1::Dims shape = context_->getTensorShape(name);
            size_t bytes = getVolume(shape) * getDataTypeSize(
                engine_->getTensorDataType(name));

            CUDA_CHECK(cudaMemcpyAsync(
                outputs[output_idx],
                device_buffers_[i],
                bytes,
                cudaMemcpyDeviceToHost,
                stream_));
            ++output_idx;
        }
    }

    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

std::vector<std::vector<int>> TensorRTEngine::getActualOutputShapes() const
{
    std::vector<std::vector<int>> shapes;
    int32_t nb_tensors = engine_->getNbIOTensors();

    for (int32_t i = 0; i < nb_tensors; ++i)
    {
        const char* name = engine_->getIOTensorName(i);
        if (engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kOUTPUT)
        {
            nvinfer1::Dims dims = context_->getTensorShape(name);
            shapes.emplace_back(dims.d, dims.d + dims.nbDims);
        }
    }
    return shapes;
}

void TensorRTEngine::setPreprocessor(std::unique_ptr<IPreprocessor> preprocessor)
{
    preprocessor_ = std::move(preprocessor);
    if (preprocessor_ && engine_)
    {
        preprocessor_->configure(engine_.get());
    }
}

void TensorRTEngine::setPostprocessor(std::unique_ptr<IPostprocessor> postprocessor)
{
    postprocessor_ = std::move(postprocessor);
    if (postprocessor_ && engine_)
    {
        postprocessor_->configure(engine_.get());
    }
}

void TensorRTEngine::setPreprocessor(const std::string& name)
{
    auto pre = ProcessorRegistry::instance().createPreprocessor(engine_.get(), name);
    if (!pre)
    {
        throw std::runtime_error("Unknown preprocessor: " + name);
    }
    setPreprocessor(std::move(pre));
}

void TensorRTEngine::setPostprocessor(const std::string& name)
{
    auto post = ProcessorRegistry::instance().createPostprocessor(engine_.get(), name);
    if (!post)
    {
        throw std::runtime_error("Unknown postprocessor: " + name);
    }
    setPostprocessor(std::move(post));
}

} // namespace anytrt
