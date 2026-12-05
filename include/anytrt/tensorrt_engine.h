#pragma once

#include <memory>
#include <string>
#include <vector>

#include <NvInfer.h>

#include "anytrt/common.h"
#include "anytrt/stage.h"
#include "anytrt/stage_registry.h"
#include "anytrt/pipeline_config.h"
#include "anytrt/types.h"

namespace anytrt
{

class TensorRTEngine
{
public:
    explicit TensorRTEngine(const EngineConfig& config = {});
    ~TensorRTEngine();

    TensorRTEngine(const TensorRTEngine&) = delete;
    TensorRTEngine& operator=(const TensorRTEngine&) = delete;

    void load(const std::string& model_path);
    void loadFromConfig(const std::string& config_path);

    std::vector<TensorInfo> getInputTensors() const;
    std::vector<TensorInfo> getOutputTensors() const;

    void infer(
        const std::vector<void*>& inputs,
        const std::vector<void*>& outputs,
        int batch_size = 1);

    void infer(
        const cv::Mat* images,
        int batch_size);

    std::vector<std::vector<int>> getActualOutputShapes() const;

    const std::vector<float>& getRawOutput() const { return raw_output_; }
    const std::vector<std::vector<DetectResult>>& getDetections() const { return post_ctx_.detections; }
    const std::vector<ClassifyResult>& getClassifications() const { return post_ctx_.classifications; }
    const std::vector<std::vector<std::string>>& getTexts() const { return post_ctx_.texts; }
    const std::vector<cv::Mat>& getImages() const { return post_ctx_.images; }
    const std::vector<std::vector<float>>& getFeatures() const { return post_ctx_.features; }
    const std::vector<PoseResult>& getPoses() const { return post_ctx_.poses; }

    // getRawOutput(): host copy of the FIRST output tensor. Populated when the
    // post pipeline is empty or starts with a CPU stage (full download mode).
    // Left empty when the pipeline consumes the device tensor directly (GPU
    // segments + 'download'), in which case use the structured getters above.

    nvinfer1::ICudaEngine* getEngine() const { return engine_.get(); }

    void setPreprocessPipeline(Pipeline<IPreStage, PreContext> pipeline);
    void setPostprocessPipeline(Pipeline<IPostStage, PostContext> pipeline);

private:
    void initGPU();
    void buildEngine(const std::string& onnx_path);
    void loadEngine(const std::vector<char>& engine_data);
    void allocateBuffers();
    void setupContext();
    void runPostPipeline(int batch_size);

    EngineConfig config_;
    TRTLogger logger_;
    CudaStream stream_;

    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;

    std::vector<void*> device_buffers_;
    std::vector<size_t> buffer_sizes_;

    Pipeline<IPreStage, PreContext> pre_pipeline_;
    Pipeline<IPostStage, PostContext> post_pipeline_;

    PreContext pre_ctx_;
    PostContext post_ctx_;
    std::vector<float> raw_output_;
};

} // namespace anytrt
