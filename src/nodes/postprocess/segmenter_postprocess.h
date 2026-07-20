#pragma once

#include <vector>

#include "anytrt/postprocessor.h"

namespace anytrt
{

struct SegmentationResult
{
    std::vector<int> class_map;
    int height = 0;
    int width = 0;
    int num_classes = 0;
};

class SegmenterPostprocessor : public IPostprocessor
{
public:
    explicit SegmenterPostprocessor(int num_classes = 0);

    void configure(nvinfer1::ICudaEngine* engine) override;
    void process(
        const void* device_output,
        void* result) override;

private:
    int num_classes_ = 0;
    int output_h_ = 0;
    int output_w_ = 0;
    std::vector<float> host_buffer_;
};

} // namespace anytrt
