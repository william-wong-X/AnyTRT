#pragma once

#include <iostream>
#include <memory>
#include <string>
#include <stdexcept>

#include <cuda_runtime.h>
#include <NvInfer.h>

#define CUDA_CHECK(call) \
    do \
    { \
        cudaError_t err = call; \
        if (err != cudaSuccess) \
        { \
            throw std::runtime_error( \
                std::string("CUDA error: ") + cudaGetErrorString(err)); \
        } \
    } while (0)

namespace anytrt
{

class TRTLogger : public nvinfer1::ILogger
{
public:
    void log(Severity severity, char const* msg) noexcept override
    {
        if (severity <= Severity::kWARNING)
        {
            std::cerr << "[TRT] " << msg << std::endl;
        }
    }
};

class CudaStream
{
public:
    CudaStream()
    {
        CUDA_CHECK(cudaStreamCreate(&stream_));
    }

    ~CudaStream()
    {
        cudaStreamDestroy(stream_);
    }

    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;

    operator cudaStream_t() const
    {
        return stream_;
    }

private:
    cudaStream_t stream_;
};

} // namespace anytrt
