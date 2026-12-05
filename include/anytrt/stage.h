#pragma once

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/core/cuda.hpp>
#include <opencv2/cudawarping.hpp>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include "anytrt/common.h"
#include "anytrt/types.h"

namespace anytrt
{

enum class DataForm
{
    kCpuMatBatch,    // std::vector<cv::Mat>
    kGpuMatBatch,    // std::vector<cv::cuda::GpuMat>
    kDeviceBlob,     // GPU buffer (dense NxCxHxW float32)
    kHostBlob,       // CPU pinned/pageable buffer (dense NxCxHxW float32)
    kTensorHost,     // CPU float buffer + shape
    kBoxes,          // std::vector<std::vector<DetectResult>>
    kClasses,        // std::vector<ClassifyResult>
    kTexts,          // std::vector<std::vector<std::string>>
    kImages,         // std::vector<cv::Mat>
    kFeatures,       // std::vector<std::vector<float>>
    kNone            // placeholder / passthrough
};

// Device a stage implementation runs on. DataForm already encodes where the
// data lives; Device only decides which registered implementation to pick.
enum class Device
{
    kCPU,
    kGPU
};

// Element dtype of a device blob consumed by post stages.
enum class PostDType
{
    kF32,
    kI32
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
    cv::cuda::Stream cv_stream;  // engine stream wrapped for cv::cuda calls

    // Reusable GPU workspaces (allocated lazily, reused across frames)
    cv::cuda::GpuMat batch_u8;                   // stacked (batch*target_h, target_w) CV_8UC3
    std::vector<cv::cuda::GpuMat> batch_views;   // per-image headers into batch_u8
    std::vector<cv::cuda::GpuMat> batch_f32;     // per-image float scratch (target-sized or original-sized)
    cv::cuda::GpuMat scratch_u8;                 // (target_h, target_w) CV_8UC3 letterbox resize temp

    // CPU-chain staging (kHostBlob, dense NCHW float32)
    std::vector<float> host_blob;
    std::vector<cv::Mat> cpu_work;               // reusable CPU-chain buffers
};

struct PostContext
{
    int batch_size = 0;

    void* device_data = nullptr;     // current device blob (may point into device_ws)
    std::vector<int> shape;          // logical shape of device_data / host_data
    PostDType device_dtype = PostDType::kF32;
    int dtype_bytes = 4;

    // Reusable device workspace for GPU post stages
    void* device_ws = nullptr;
    size_t device_ws_bytes = 0;

    cudaStream_t stream = 0;

    std::vector<float> host_data;

    std::vector<std::vector<DetectResult>> detections;
    std::vector<ClassifyResult> classifications;
    std::vector<std::vector<std::string>> texts;
    std::vector<cv::Mat> images;
    std::vector<std::vector<float>> features;
    std::vector<PoseResult> poses;
};

class IPreStage
{
public:
    virtual ~IPreStage() = default;

    virtual void configureParams(const nlohmann::json& params) {}
    virtual void process(PreContext& ctx) = 0;
    virtual DataForm inputForm() const = 0;
    virtual DataForm outputForm() const = 0;

    void setName(const std::string& name) { name_ = name; }
    const std::string& name() const { return name_; }

private:
    std::string name_ = "stage";
};

class IPostStage
{
public:
    virtual ~IPostStage() = default;

    virtual void configureParams(const nlohmann::json& params) {}
    virtual void process(PostContext& ctx) = 0;
    virtual DataForm inputForm() const = 0;
    virtual DataForm outputForm() const = 0;

    void setName(const std::string& name) { name_ = name; }
    const std::string& name() const { return name_; }

private:
    std::string name_ = "stage";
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
                    " ('" + stages_[i]->name() + "', expects " +
                    formName(stages_[i]->inputForm()) + "): previous stage '" +
                    stages_[i - 1]->name() + "' produces " +
                    formName(stages_[i - 1]->outputForm()));
            }
        }
    }

    void run(CtxT& ctx) const
    {
        for (const auto& stage : stages_)
        {
            if (!stageTimingEnabled())
            {
                stage->process(ctx);
                continue;
            }
            auto t0 = std::chrono::steady_clock::now();
            stage->process(ctx);
            cudaDeviceSynchronize();
            auto t1 = std::chrono::steady_clock::now();
            std::cout << "[anytrt][timing] " << stage->name() << ": "
                      << std::chrono::duration<double, std::milli>(t1 - t0).count()
                      << " ms" << std::endl;
        }
    }

    DataForm firstInputForm() const
    {
        return stages_.empty() ? DataForm::kNone : stages_.front()->inputForm();
    }

    size_t size() const { return stages_.size(); }
    bool empty() const { return stages_.empty(); }

private:
    static bool stageTimingEnabled()
    {
        static const bool enabled = []()
        {
            const char* env = std::getenv("ANYTRT_STAGE_TIMING");
            return env != nullptr && env[0] != '\0' && env[0] != '0';
        }();
        return enabled;
    }

    static const char* formName(DataForm f)
    {
        switch (f)
        {
        case DataForm::kCpuMatBatch: return "CpuMatBatch";
        case DataForm::kGpuMatBatch: return "GpuMatBatch";
        case DataForm::kDeviceBlob:  return "DeviceBlob";
        case DataForm::kHostBlob:    return "HostBlob";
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

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

// Lazily (re)allocate a device buffer, keeping the old allocation when it is
// already large enough. Buffers live for the engine lifetime, so there is no
// per-frame cudaMalloc/cudaFree churn.
inline void* ensureDeviceBuffer(void** buf, size_t* bytes, size_t need)
{
    if (*bytes < need)
    {
        if (*buf) cudaFree(*buf);
        CUDA_CHECK(cudaMalloc(buf, need));
        *bytes = need;
    }
    return *buf;
}

inline void freeDeviceBuffer(void** buf, size_t* bytes)
{
    if (*buf)
    {
        cudaFree(*buf);
        *buf = nullptr;
        *bytes = 0;
    }
}

// Stacked uint8 workspace: (batch * target_h, target_w) CV_8UC3, allocated
// with cv::cuda::createContinuous so every per-image plane is a dense
// H*W*C block (kernels can read it flat).
inline void ensureBatchU8Workspace(PreContext& ctx)
{
    int rows = ctx.batch_size * ctx.target_h;
    bool ok = ctx.batch_u8.rows == rows &&
              ctx.batch_u8.cols == ctx.target_w &&
              ctx.batch_u8.type() == CV_8UC3 &&
              ctx.batch_u8.isContinuous();
    if (ok) return;

    cv::cuda::createContinuous(rows, ctx.target_w, CV_8UC3, ctx.batch_u8);
    size_t plane = static_cast<size_t>(ctx.target_h) * ctx.batch_u8.step;
    ctx.batch_views.assign(ctx.batch_size, cv::cuda::GpuMat());
    for (int i = 0; i < ctx.batch_size; ++i)
    {
        ctx.batch_views[i] = cv::cuda::GpuMat(
            ctx.target_h, ctx.target_w, CV_8UC3,
            ctx.batch_u8.data + i * plane, ctx.batch_u8.step);
    }
}

inline void ensureScratchU8(PreContext& ctx)
{
    if (ctx.scratch_u8.rows != ctx.target_h ||
        ctx.scratch_u8.cols != ctx.target_w ||
        ctx.scratch_u8.type() != CV_8UC3)
    {
        cv::cuda::createContinuous(ctx.target_h, ctx.target_w, CV_8UC3, ctx.scratch_u8);
    }
}

// Per-image float scratch sized to a given source (originals may vary in size)
inline void ensureBatchF32For(PreContext& ctx, int idx, int rows, int cols)
{
    if (static_cast<int>(ctx.batch_f32.size()) < ctx.batch_size)
        ctx.batch_f32.resize(ctx.batch_size);
    auto& buf = ctx.batch_f32[idx];
    if (buf.rows != rows || buf.cols != cols || buf.type() != CV_32FC3)
        buf.create(rows, cols, CV_32FC3);
}

} // namespace anytrt
