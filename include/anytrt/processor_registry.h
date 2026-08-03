#pragma once

#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

#include <NvInfer.h>

#include "anytrt/postprocessor.h"
#include "anytrt/preprocessor.h"
#include "anytrt/model_type.h"

namespace anytrt
{

class ProcessorRegistry
{
public:
    using PreprocessorFactory =
        std::function<std::unique_ptr<IPreprocessor>()>;
    using PostprocessorFactory =
        std::function<std::unique_ptr<IPostprocessor>()>;

    static ProcessorRegistry& instance()
    {
        static ProcessorRegistry reg;
        return reg;
    }

    void registerPreprocessor(
        const std::string& name,
        PreprocessorFactory factory)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        preprocessor_factories_[name] = std::move(factory);
    }

    void registerPostprocessor(
        const std::string& name,
        PostprocessorFactory factory)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        postprocessor_factories_[name] = std::move(factory);
    }

    std::unique_ptr<IPreprocessor> createPreprocessor(
        nvinfer1::ICudaEngine* engine,
        const std::string& name = "")
    {
        std::string actual_name = name;
        if (actual_name.empty())
        {
            actual_name = defaultPreprocessorName(engine);
        }

        std::lock_guard<std::mutex> lock(mutex_);
        auto it = preprocessor_factories_.find(actual_name);
        if (it != preprocessor_factories_.end())
        {
            return it->second();
        }
        return nullptr;
    }

    std::unique_ptr<IPostprocessor> createPostprocessor(
        nvinfer1::ICudaEngine* engine,
        const std::string& name = "")
    {
        std::string actual_name = name;
        if (actual_name.empty())
        {
            actual_name = defaultPostprocessorName(engine);
        }

        std::lock_guard<std::mutex> lock(mutex_);
        auto it = postprocessor_factories_.find(actual_name);
        if (it != postprocessor_factories_.end())
        {
            return it->second();
        }
        return nullptr;
    }

private:
    ProcessorRegistry() = default;

    std::string defaultPreprocessorName(nvinfer1::ICudaEngine* engine)
    {
        ModelType type = detectModelType(engine);
        switch (type)
        {
        case ModelType::kClassification:
            return "classifier";
        case ModelType::kObjectDetection:
        case ModelType::kInstanceSegmentation:
            return "detector";
        case ModelType::kSemanticSegmentation:
            return "segmenter";
        case ModelType::kFeatureExtraction:
        case ModelType::kSuperResolution:
        case ModelType::kOCR:
        case ModelType::kDepthEstimation:
        case ModelType::kPoseEstimation:
            return "generic";
        case ModelType::kAudioASR:
        case ModelType::kTimeSeries:
            return "";
        default:
            return "generic";
        }
    }

    std::string defaultPostprocessorName(nvinfer1::ICudaEngine* engine)
    {
        ModelType type = detectModelType(engine);
        switch (type)
        {
        case ModelType::kClassification:
        case ModelType::kFeatureExtraction:
            return "classifier";
        case ModelType::kObjectDetection:
            return "detector";
        case ModelType::kInstanceSegmentation:
            return "instance_detector";
        case ModelType::kSemanticSegmentation:
            return "segmenter";
        case ModelType::kDepthEstimation:
            return "depth";
        case ModelType::kPoseEstimation:
            return "pose";
        case ModelType::kSuperResolution:
            return "super_resolution";
        case ModelType::kOCR:
            return "ocr";
        case ModelType::kAudioASR:
            return "asr";
        case ModelType::kTimeSeries:
            return "timeseries";
        default:
            return "";
        }
    }

    std::mutex mutex_;
    std::unordered_map<std::string, PreprocessorFactory> preprocessor_factories_;
    std::unordered_map<std::string, PostprocessorFactory> postprocessor_factories_;
};

} // namespace anytrt
