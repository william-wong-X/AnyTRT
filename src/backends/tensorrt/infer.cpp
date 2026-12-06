#include "anytrt/infer.h"

#include <opencv2/core/cuda.hpp>
#include <opencv2/core/cuda_stream_accessor.hpp>

namespace anytrt
{

Infer::Infer(const EngineConfig& config)
    : engine_(std::make_unique<TensorRTEngine>(config))
{
}

Infer::~Infer() = default;

void Infer::loadFromConfig(const std::string& config_path)
{
    auto config = parsePipelineConfig(config_path);

    // Create the TensorRT backend from the engine section only.
    engine_ = std::make_unique<TensorRTEngine>(config.engine);
    engine_->load(config.engine.model_path);

    // Register all built-in stages before creating pipeline instances.
    registerAllStages();

    // Canonical fusion at config level (GPU only: prepare is a CUDA kernel).
    if (gpuAvailable())
        fuseCanonicalPrepareChain(config.preprocess);

    buildPipelines(config);
}

void Infer::load(const std::string& model_path)
{
    engine_ = std::make_unique<TensorRTEngine>();
    engine_->load(model_path);
    registerAllStages();
}

void Infer::buildPipelines(const PipelineConfig& config)
{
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

void Infer::infer(const cv::Mat* images, int batch_size)
{
    if (!pre_pipeline_.empty())
    {
        pre_ctx_.batch_size = batch_size;
        pre_ctx_.cpu_images.assign(images, images + batch_size);
        pre_ctx_.stream = engine_->getStream();
        pre_ctx_.cv_stream = cv::cuda::StreamAccessor::wrapStream(engine_->getStream());

        auto input_tensors = engine_->getInputTensors();
        if (!input_tensors.empty())
        {
            nvinfer1::Dims dims = engine_->getEngine()->getTensorShape(input_tensors[0].name.c_str());
            if (dims.nbDims == 4)
            {
                pre_ctx_.target_h = dims.d[2];
                pre_ctx_.target_w = dims.d[3];
            }
        }

        pre_ctx_.device_output = engine_->getInputDeviceBuffer(0);
        pre_pipeline_.run(pre_ctx_);
    }

    int32_t nb_tensors = engine_->getEngine()->getNbIOTensors();
    for (int32_t i = 0; i < nb_tensors; ++i)
    {
        const char* name = engine_->getEngine()->getIOTensorName(i);
        if (engine_->getEngine()->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT)
        {
            nvinfer1::Dims shape = engine_->getEngine()->getTensorShape(name);
            if (engine_->config().enable_dynamic_batch)
            {
                shape.d[0] = batch_size;
                engine_->getContext()->setInputShape(name, shape);
            }
            engine_->getContext()->setTensorAddress(name, engine_->getInputDeviceBuffer(0));
        }
        else
        {
            engine_->getContext()->setTensorAddress(name, engine_->getOutputDeviceBuffer(0));
        }
    }

    if (!engine_->getContext()->enqueueV3(engine_->getStream()))
        throw std::runtime_error("TensorRT inference failed");

    runPostPipeline(batch_size);
}

void Infer::infer(
    const std::vector<void*>& inputs,
    const std::vector<void*>& outputs,
    int batch_size)
{
    engine_->infer(inputs, outputs, batch_size);
}

void Infer::runPostPipeline(int batch_size)
{
    post_ctx_.batch_size = batch_size;
    post_ctx_.stream = engine_->getStream();

    // Locate the primary (first) output tensor.
    int32_t nb_tensors = engine_->getEngine()->getNbIOTensors();
    int first_output = -1;
    nvinfer1::Dims out_shape;
    for (int32_t i = 0; i < nb_tensors; ++i)
    {
        const char* name = engine_->getEngine()->getIOTensorName(i);
        if (engine_->getEngine()->getTensorIOMode(name) == nvinfer1::TensorIOMode::kOUTPUT)
        {
            first_output = i;
            out_shape = engine_->getContext()->getTensorShape(name);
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
    post_ctx_.device_data = engine_->getOutputDeviceBuffer(0);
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
        CUDA_CHECK(cudaMemcpyAsync(post_ctx_.host_data.data(), engine_->getOutputDeviceBuffer(0),
            count * sizeof(float), cudaMemcpyDeviceToHost, engine_->getStream()));
        CUDA_CHECK(cudaStreamSynchronize(engine_->getStream()));

        // getRawOutput() mirrors the primary output (reused storage, no
        // per-frame allocation).
        raw_output_.assign(post_ctx_.host_data.begin(), post_ctx_.host_data.end());
    }

    if (!post_pipeline_.empty())
    {
        post_pipeline_.run(post_ctx_);
    }
}

void Infer::setPreprocessPipeline(Pipeline<IPreStage, PreContext> pipeline)
{
    pre_pipeline_ = std::move(pipeline);
}

void Infer::setPostprocessPipeline(Pipeline<IPostStage, PostContext> pipeline)
{
    post_pipeline_ = std::move(pipeline);
}

} // namespace anytrt
