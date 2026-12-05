#include "anytrt/tensorrt_engine.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <numeric>

#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_runtime.h>

#include <opencv2/core/cuda.hpp>
#include <opencv2/core/cuda_stream_accessor.hpp>

#include "model_loader.h"

namespace anytrt
{

namespace fs = std::filesystem;

namespace
{

size_t getDataTypeSize(nvinfer1::DataType type)
{
    switch (type)
    {
    case nvinfer1::DataType::kFLOAT: return 4;
    case nvinfer1::DataType::kHALF:  return 2;
    case nvinfer1::DataType::kINT8:  return 1;
    case nvinfer1::DataType::kINT32: return 4;
    case nvinfer1::DataType::kBOOL:  return 1;
    case nvinfer1::DataType::kUINT8: return 1;
    case nvinfer1::DataType::kBF16:  return 2;
    case nvinfer1::DataType::kINT64: return 8;
    case nvinfer1::DataType::kFP8:   return 1;
    default: return 4;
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
        if (buf) cudaFree(buf);
    }
    freeDeviceBuffer(&post_ctx_.device_ws, &post_ctx_.device_ws_bytes);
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
}

void TensorRTEngine::load(const std::string& model_path)
{
    initGPU();
    registerAllStages();
    initLibNvInferPlugins(static_cast<void*>(&logger_), "");

    std::string ext = fs::path(model_path).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);

    if (ext == ".onnx")
        buildEngine(model_path);
    else if (ext == ".engine" || ext == ".plan")
        loadEngine(ModelLoader::loadEngineFile(model_path));
    else
        throw std::runtime_error("Unsupported model format: " + ext);

    setupContext();
    allocateBuffers();
}

void TensorRTEngine::loadFromConfig(const std::string& config_path)
{
    auto config = parsePipelineConfig(config_path);
    config_ = config.engine;
    load(config_.model_path);

    // Canonical fusion at config level (GPU only: prepare is a CUDA kernel).
    if (gpuAvailable())
        fuseCanonicalPrepareChain(config.preprocess);

    auto& pre_reg = PreStageRegistry::instance();
    auto& post_reg = PostStageRegistry::instance();

    auto resolveDevice = [](const std::string& impl) -> Device
    {
        if (impl == "cpu") return Device::kCPU;
        if (impl == "gpu") return Device::kGPU;
        return gpuAvailable() ? Device::kGPU : Device::kCPU;
    };

    if (config.preprocess.isPreset())
    {
        throw std::runtime_error(
            "Preprocess preset '" + config.preprocess.preset_name +
            "' not implemented yet. Use pipeline instead.");
    }
    else if (!config.preprocess.stages.empty())
    {
        Pipeline<IPreStage, PreContext> pipeline;
        for (auto& sc : config.preprocess.stages)
        {
            Device device = resolveDevice(sc.impl);
            auto stage = pre_reg.create(sc.name, device);
            if (!stage)
            {
                throw std::runtime_error(
                    "Unknown preprocess stage (or missing " +
                    std::string(device == Device::kGPU ? "GPU" : "CPU") +
                    " implementation): " + sc.name);
            }
            if (!sc.params.is_null())
                stage->configureParams(sc.params);
            pipeline.addStage(std::move(stage));
        }
        pre_pipeline_ = std::move(pipeline);
        pre_pipeline_.validate();
    }

    if (config.postprocess.isPreset())
    {
        throw std::runtime_error(
            "Postprocess preset '" + config.postprocess.preset_name +
            "' not implemented yet. Use pipeline instead.");
    }
    else if (!config.postprocess.stages.empty())
    {
        Pipeline<IPostStage, PostContext> pipeline;
        for (auto& sc : config.postprocess.stages)
        {
            Device device = resolveDevice(sc.impl);
            auto stage = post_reg.create(sc.name, device);
            if (!stage)
            {
                throw std::runtime_error(
                    "Unknown postprocess stage (or missing " +
                    std::string(device == Device::kGPU ? "GPU" : "CPU") +
                    " implementation): " + sc.name);
            }
            if (!sc.params.is_null())
                stage->configureParams(sc.params);
            pipeline.addStage(std::move(stage));
        }
        post_pipeline_ = std::move(pipeline);
        post_pipeline_.validate();
    }
}

void TensorRTEngine::buildEngine(const std::string& onnx_path)
{
    loadEngine(ModelLoader::buildFromOnnx(onnx_path, logger_, config_));
}

void TensorRTEngine::loadEngine(const std::vector<char>& engine_data)
{
    runtime_.reset(nvinfer1::createInferRuntime(logger_));
    if (!runtime_)
        throw std::runtime_error("Failed to create TensorRT runtime");

    engine_.reset(runtime_->deserializeCudaEngine(engine_data.data(), engine_data.size()));
    if (!engine_)
        throw std::runtime_error("Failed to deserialize engine");
}

void TensorRTEngine::setupContext()
{
    context_.reset(engine_->createExecutionContext());
    if (!context_)
        throw std::runtime_error("Failed to create execution context");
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
            nvinfer1::Dims bound = context_->getTensorShape(name);
            size_t bytes = getVolume(bound) * getDataTypeSize(engine_->getTensorDataType(name));
            CUDA_CHECK(cudaMemcpyAsync(device_buffers_[i], inputs[input_idx], bytes,
                cudaMemcpyHostToDevice, stream_));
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
        throw std::runtime_error("TensorRT inference failed");

    output_idx = 0;
    for (int32_t i = 0; i < nb_tensors; ++i)
    {
        const char* name = engine_->getIOTensorName(i);
        if (engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kOUTPUT)
        {
            nvinfer1::Dims shape = context_->getTensorShape(name);
            size_t bytes = getVolume(shape) * getDataTypeSize(engine_->getTensorDataType(name));
            CUDA_CHECK(cudaMemcpyAsync(outputs[output_idx], device_buffers_[i], bytes,
                cudaMemcpyDeviceToHost, stream_));
            ++output_idx;
        }
    }

    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void TensorRTEngine::infer(const cv::Mat* images, int batch_size)
{
    if (!pre_pipeline_.empty())
    {
        pre_ctx_.batch_size = batch_size;
        pre_ctx_.cpu_images.assign(images, images + batch_size);
        pre_ctx_.stream = stream_;
        pre_ctx_.cv_stream = cv::cuda::StreamAccessor::wrapStream(stream_);

        auto input_tensors = getInputTensors();
        if (!input_tensors.empty())
        {
            nvinfer1::Dims dims = engine_->getTensorShape(input_tensors[0].name.c_str());
            if (dims.nbDims == 4)
            {
                pre_ctx_.target_h = dims.d[2];
                pre_ctx_.target_w = dims.d[3];
            }
        }

        pre_ctx_.device_output = device_buffers_[0];
        pre_pipeline_.run(pre_ctx_);
    }

    int32_t nb_tensors = engine_->getNbIOTensors();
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
            context_->setTensorAddress(name, device_buffers_[i]);
        }
        else
        {
            context_->setTensorAddress(name, device_buffers_[i]);
        }
    }

    if (!context_->enqueueV3(stream_))
        throw std::runtime_error("TensorRT inference failed");

    runPostPipeline(batch_size);
}

void TensorRTEngine::runPostPipeline(int batch_size)
{
    post_ctx_.batch_size = batch_size;
    post_ctx_.stream = stream_;

    // Locate the primary (first) output tensor.
    int32_t nb_tensors = engine_->getNbIOTensors();
    int first_output = -1;
    nvinfer1::Dims out_shape;
    for (int32_t i = 0; i < nb_tensors; ++i)
    {
        const char* name = engine_->getIOTensorName(i);
        if (engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kOUTPUT)
        {
            first_output = i;
            out_shape = context_->getTensorShape(name);
            break;
        }
    }
    if (first_output < 0) return;

    // GPU-first pipeline: dense reductions run on device and the chain itself
    // decides when to cross to host (via the 'download' stage). Full-download
    // mode: empty pipeline or CPU-first chain gets the whole raw tensor.
    bool gpu_first =
        !post_pipeline_.empty() &&
        post_pipeline_.firstInputForm() == DataForm::kDeviceBlob;

    post_ctx_.shape.assign(out_shape.d, out_shape.d + out_shape.nbDims);
    post_ctx_.device_data = device_buffers_[first_output];
    post_ctx_.device_dtype = PostDType::kF32;

    if (gpu_first)
    {
        raw_output_.clear();
    }
    else
    {
        size_t count = 1;
        for (int d : post_ctx_.shape) count *= static_cast<size_t>(d);
        post_ctx_.host_data.resize(count);
        CUDA_CHECK(cudaMemcpyAsync(post_ctx_.host_data.data(), device_buffers_[first_output],
            count * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));

        // getRawOutput() mirrors the primary output (reused storage, no
        // per-frame allocation).
        raw_output_.assign(post_ctx_.host_data.begin(), post_ctx_.host_data.end());
    }

    if (!post_pipeline_.empty())
    {
        post_pipeline_.run(post_ctx_);
    }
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

void TensorRTEngine::setPreprocessPipeline(Pipeline<IPreStage, PreContext> pipeline)
{
    pre_pipeline_ = std::move(pipeline);
}

void TensorRTEngine::setPostprocessPipeline(Pipeline<IPostStage, PostContext> pipeline)
{
    post_pipeline_ = std::move(pipeline);
}

} // namespace anytrt
