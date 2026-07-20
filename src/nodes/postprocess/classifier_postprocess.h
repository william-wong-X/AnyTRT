#pragma once

#include <vector>

#include "anytrt/postprocessor.h"

namespace anytrt
{

struct ClassificationResult
{
    int top_class = -1;
    float top_confidence = 0.0f;
    std::vector<float> probabilities;
};

class ClassifierPostprocessor : public IPostprocessor
{
public:
    explicit ClassifierPostprocessor(int top_k = 5);

    void configure(nvinfer1::ICudaEngine* engine) override;
    void process(
        const void* device_output,
        void* result) override;

private:
    int top_k_ = 5;
    int num_classes_ = 0;
    std::vector<float> host_buffer_;
};

} // namespace anytrt
