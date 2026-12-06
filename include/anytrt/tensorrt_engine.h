#pragma once

#include <memory>
#include <string>
#include <vector>

#include <NvInfer.h>

#include "anytrt/common.h"
#include "anytrt/types.h"

namespace anytrt
{

// Pure TensorRT backend: model loading, execution context, device buffer
// management and enqueue. Does not know anything about pre/post-processing
// pipelines.
class TensorRTEngine
{
public:
    explicit TensorRTEngine(const EngineConfig& config = {});
    ~TensorRTEngine();

    TensorRTEngine(const TensorRTEngine&) = delete;
    TensorRTEngine& operator=(const TensorRTEngine&) = delete;

    void load(const std::string& model_path);

    // Load only the engine section of a config file (model_path, precision,
    // device_id, dynamic_batch, calibration). Pre/post-process pipelines are
    // not parsed here; use Infer::loadFromConfig for full config loading.
    void loadFromEngineConfig(const std::string& config_path);

    std::vector<TensorInfo> getInputTensors() const;
    std::vector<TensorInfo> getOutputTensors() const;

    // Low-level tensor inference: copies inputs to device, enqueues, copies
    // outputs back to host. Caller owns input/output host pointers.
    void infer(
        const std::vector<void*>& inputs,
        const std::vector<void*>& outputs,
        int batch_size = 1);

    // Device buffer accessors for the orchestration layer.
    void* getInputDeviceBuffer(size_t idx) const;
    void* getOutputDeviceBuffer(size_t idx) const;
    size_t inputBufferCount() const;
    size_t outputBufferCount() const;

    std::vector<std::vector<int>> getActualOutputShapes() const;

    nvinfer1::ICudaEngine* getEngine() const { return engine_.get(); }
    nvinfer1::IExecutionContext* getContext() const { return context_.get(); }
    cudaStream_t getStream() const { return stream_; }

    const EngineConfig& config() const { return config_; }

private:
    void initGPU();
    void buildEngine(const std::string& onnx_path);
    void loadEngine(const std::vector<char>& engine_data);
    void setupContext();
    void allocateBuffers();

    EngineConfig config_;
    TRTLogger logger_;
    CudaStream stream_;

    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;

    std::vector<void*> device_buffers_;
    std::vector<size_t> buffer_sizes_;
    size_t input_count_ = 0;
    size_t output_count_ = 0;
};

} // namespace anytrt
