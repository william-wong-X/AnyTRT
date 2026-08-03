#pragma once

#include <NvInfer.h>

namespace anytrt
{

class IPostprocessor
{
public:
    virtual ~IPostprocessor() = default;

    virtual void configure(nvinfer1::ICudaEngine* engine) = 0;

    virtual void process(
        const void* device_output,
        int batch_size,
        void* result) = 0;
};

} // namespace anytrt
