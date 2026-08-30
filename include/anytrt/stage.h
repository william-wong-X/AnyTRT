#pragma once

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/cudawarping.hpp>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include "anytrt/types.h"

namespace anytrt
{

enum class DataForm
{
    kCpuMatBatch,    // std::vector<cv::Mat>
    kGpuMatBatch,    // std::vector<cv::cuda::GpuMat>
    kDeviceBlob,     // GPU buffer (N,C,H,W float32)
    kTensorHost,     // CPU float buffer + shape
    kBoxes,          // std::vector<std::vector<DetectResult>>
    kClasses,        // std::vector<ClassifyResult>
    kTexts,          // std::vector<std::vector<std::string>>
    kImages,         // std::vector<cv::Mat>
    kFeatures,       // std::vector<std::vector<float>>
    kNone            // placeholder / passthrough
};

struct PreContext
{
    int batch_size = 0;
    int target_h = 0;
    int target_w = 0;
    int channels = 3;

    std::vector<cv::Mat> cpu_images;
    std::vector<cv::cuda::GpuMat> gpu_images;

    void* device_output = nullptr;
    cudaStream_t stream = 0;
};

struct PostContext
{
    int batch_size = 0;

    const void* device_data = nullptr;
    std::vector<int> shape;
    int dtype_bytes = 4;

    std::vector<float> host_data;

    std::vector<std::vector<DetectResult>> detections;
    std::vector<ClassifyResult> classifications;
    std::vector<std::vector<std::string>> texts;
    std::vector<cv::Mat> images;
    std::vector<std::vector<float>> features;
};

class IPreStage
{
public:
    virtual ~IPreStage() = default;
    virtual void configureParams(const nlohmann::json& params) {}
    virtual void process(PreContext& ctx) = 0;
    virtual DataForm inputForm() const = 0;
    virtual DataForm outputForm() const = 0;
};

class IPostStage
{
public:
    virtual ~IPostStage() = default;
    virtual void configureParams(const nlohmann::json& params) {}
    virtual void process(PostContext& ctx) = 0;
    virtual DataForm inputForm() const = 0;
    virtual DataForm outputForm() const = 0;
};

template <typename StageT, typename CtxT>
class Pipeline
{
public:
    void addStage(std::unique_ptr<StageT> stage)
    {
        stages_.push_back(std::move(stage));
    }

    void validate() const
    {
        for (size_t i = 1; i < stages_.size(); ++i)
        {
            if (stages_[i]->inputForm() != stages_[i - 1]->outputForm())
            {
                throw std::runtime_error(
                    "Pipeline form mismatch at stage " + std::to_string(i) +
                    ": expected " + formName(stages_[i - 1]->outputForm()) +
                    ", got " + formName(stages_[i]->inputForm()));
            }
        }
    }

    void run(CtxT& ctx) const
    {
        for (const auto& stage : stages_)
        {
            stage->process(ctx);
        }
    }

    size_t size() const { return stages_.size(); }
    bool empty() const { return stages_.empty(); }

private:
    static const char* formName(DataForm f)
    {
        switch (f)
        {
        case DataForm::kCpuMatBatch: return "CpuMatBatch";
        case DataForm::kGpuMatBatch: return "GpuMatBatch";
        case DataForm::kDeviceBlob:  return "DeviceBlob";
        case DataForm::kTensorHost:  return "TensorHost";
        case DataForm::kBoxes:       return "Boxes";
        case DataForm::kClasses:     return "Classes";
        case DataForm::kTexts:       return "Texts";
        case DataForm::kImages:      return "Images";
        case DataForm::kFeatures:    return "Features";
        case DataForm::kNone:        return "None";
        }
        return "Unknown";
    }

    std::vector<std::unique_ptr<StageT>> stages_;
};

} // namespace anytrt
