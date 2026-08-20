#pragma once

#include <memory>
#include <string>
#include <vector>

#include <NvInfer.h>

#include "anytrt/common.h"
#include "anytrt/postprocessor.h"
#include "anytrt/preprocessor.h"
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

    std::vector<TensorInfo> getInputTensors() const;
    std::vector<TensorInfo> getOutputTensors() const;

    void infer(
        const std::vector<void*>& inputs,
        const std::vector<void*>& outputs,
        int batch_size = 1);

    std::vector<std::vector<int>> getActualOutputShapes() const;

    void setPreprocessor(std::unique_ptr<IPreprocessor> preprocessor);
    void setPostprocessor(std::unique_ptr<IPostprocessor> postprocessor);

    void setPreprocessor(const std::string& name);
    void setPostprocessor(const std::string& name);

    IPreprocessor* getPreprocessor() const { return preprocessor_.get(); }
    IPostprocessor* getPostprocessor() const { return postprocessor_.get(); }

    nvinfer1::ICudaEngine* getEngine() const { return engine_.get(); }

private:
    void initGPU();
    void buildEngine(const std::string& onnx_path);
    void loadEngine(const std::vector<char>& engine_data);
    void allocateBuffers();
    void setupContext();

    EngineConfig config_;
    TRTLogger logger_;
    CudaStream stream_;

    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;

    std::vector<void*> device_buffers_;
    std::vector<size_t> buffer_sizes_;

    std::unique_ptr<IPreprocessor> preprocessor_;
    std::unique_ptr<IPostprocessor> postprocessor_;
};

} // namespace anytrt
