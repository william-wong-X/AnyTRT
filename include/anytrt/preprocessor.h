#pragma once

#include <NvInfer.h>

namespace anytrt
{

class IPreprocessor
{
public:
    virtual ~IPreprocessor() = default;

    virtual void configure(nvinfer1::ICudaEngine* engine) = 0;

    virtual void process(
        const void* input_data,
        void* device_output,
        int batch_size) = 0;
};

} // namespace anytrt
