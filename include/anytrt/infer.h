#pragma once

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "anytrt/pipeline_config.h"
#include "anytrt/stage.h"
#include "anytrt/stage_registry.h"
#include "anytrt/tensorrt_engine.h"

namespace anytrt
{

// Orchestration layer: holds a TensorRTEngine backend plus pre/post-processing
// pipelines, and executes the full inference flow
//   pre-pipeline -> TensorRT enqueue -> post-pipeline.
// TensorRTEngine itself only knows about TensorRT; Infer knows about stages.
class Infer
{
public:
    explicit Infer(const EngineConfig& config = {});
    ~Infer();

    Infer(const Infer&) = delete;
    Infer& operator=(const Infer&) = delete;

    // Full config loading: parses engine + preprocess + postprocess sections,
    // builds the TensorRT engine, assembles both pipelines and fuses the
    // canonical prepare chain when a GPU is available.
    void loadFromConfig(const std::string& config_path);

    // Load only the model (engine section), without pipelines.
    void load(const std::string& model_path);

    // Full image inference: preprocess on GPU/CPU, TensorRT enqueue,
    // postprocess on GPU/CPU.
    void infer(const cv::Mat* images, int batch_size);

    // Low-level tensor inference (bypasses pre/post pipelines).
    void infer(
        const std::vector<void*>& inputs,
        const std::vector<void*>& outputs,
        int batch_size = 1);

    // Result getters (populated by the post pipeline).
    const std::vector<float>& getRawOutput() const { return raw_output_; }
    const std::vector<std::vector<DetectResult>>& getDetections() const { return post_ctx_.detections; }
    const std::vector<ClassifyResult>& getClassifications() const { return post_ctx_.classifications; }
    const std::vector<std::vector<std::string>>& getTexts() const { return post_ctx_.texts; }
    const std::vector<cv::Mat>& getImages() const { return post_ctx_.images; }
    const std::vector<std::vector<float>>& getFeatures() const { return post_ctx_.features; }
    const std::vector<PoseResult>& getPoses() const { return post_ctx_.poses; }

    // Direct access to the backend engine.
    TensorRTEngine* engine() const { return engine_.get(); }
    nvinfer1::ICudaEngine* trtEngine() const { return engine_->getEngine(); }

    std::vector<TensorInfo> getInputTensors() const { return engine_->getInputTensors(); }
    std::vector<TensorInfo> getOutputTensors() const { return engine_->getOutputTensors(); }
    std::vector<std::vector<int>> getActualOutputShapes() const { return engine_->getActualOutputShapes(); }

    // Override pipelines with manually constructed ones.
    void setPreprocessPipeline(Pipeline<IPreStage, PreContext> pipeline);
    void setPostprocessPipeline(Pipeline<IPostStage, PostContext> pipeline);

private:
    void runPostPipeline(int batch_size);
    void buildPipelines(const PipelineConfig& config);

    std::unique_ptr<TensorRTEngine> engine_;

    Pipeline<IPreStage, PreContext> pre_pipeline_;
    Pipeline<IPostStage, PostContext> post_pipeline_;

    PreContext pre_ctx_;
    PostContext post_ctx_;
    std::vector<float> raw_output_;
};

} // namespace anytrt
