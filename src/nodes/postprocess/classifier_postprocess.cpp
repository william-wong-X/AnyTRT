#include "classifier_postprocess.h"

#include <algorithm>
#include <cmath>
#include <numeric>

#include <cuda_runtime.h>

namespace anytrt
{

ClassifierPostprocessor::ClassifierPostprocessor(int top_k)
    : top_k_(top_k)
{
}

void ClassifierPostprocessor::configure(nvinfer1::ICudaEngine* engine)
{
    int32_t nb = engine->getNbIOTensors();
    for (int32_t i = 0; i < nb; ++i)
    {
        const char* name = engine->getIOTensorName(i);
        if (engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kOUTPUT)
        {
            nvinfer1::Dims dims = engine->getTensorShape(name);
            if (dims.nbDims == 2)
            {
                num_classes_ = dims.d[1];
                break;
            }
        }
    }
}

void ClassifierPostprocessor::process(
    const void* device_output,
    void* result)
{
    host_buffer_.resize(num_classes_);
    cudaMemcpy(
        host_buffer_.data(),
        device_output,
        num_classes_ * sizeof(float),
        cudaMemcpyDeviceToHost);

    // Softmax
    float max_val = *std::max_element(
        host_buffer_.begin(), host_buffer_.end());
    float sum = 0.0f;
    for (auto& v : host_buffer_)
    {
        v = std::exp(v - max_val);
        sum += v;
    }
    for (auto& v : host_buffer_)
    {
        v /= sum;
    }

    ClassificationResult* out =
        static_cast<ClassificationResult*>(result);
    out->probabilities = host_buffer_;

    // Top-k
    std::vector<int> indices(num_classes_);
    std::iota(indices.begin(), indices.end(), 0);
    std::partial_sort(
        indices.begin(),
        indices.begin() + std::min(top_k_, num_classes_),
        indices.end(),
        [&](int a, int b) { return host_buffer_[a] > host_buffer_[b]; });

    out->top_class = indices[0];
    out->top_confidence = host_buffer_[indices[0]];
}

} // namespace anytrt
