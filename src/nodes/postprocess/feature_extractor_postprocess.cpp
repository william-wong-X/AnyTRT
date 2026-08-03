#include "feature_extractor_postprocess.h"

#include <cmath>
#include <cuda_runtime.h>

namespace anytrt
{

FeatureExtractorPostprocessor::FeatureExtractorPostprocessor(bool l2_normalize)
    : l2_normalize_(l2_normalize)
{
}

void FeatureExtractorPostprocessor::configure(nvinfer1::ICudaEngine* engine)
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
                feature_dim_ = dims.d[1];
                break;
            }
        }
    }
}

void FeatureExtractorPostprocessor::process(
    const void* device_output,
    int batch_size,
    void* result)
{
    auto& features = *static_cast<std::vector<std::vector<float>>*>(result);
    features.clear();

    host_buffer_.resize(batch_size * feature_dim_);
    cudaMemcpy(
        host_buffer_.data(),
        device_output,
        batch_size * feature_dim_ * sizeof(float),
        cudaMemcpyDeviceToHost);

    for (int b = 0; b < batch_size; ++b)
    {
        const float* feat = host_buffer_.data() + b * feature_dim_;
        std::vector<float> out(feat, feat + feature_dim_);

        if (l2_normalize_)
        {
            float norm = 0.0f;
            for (int i = 0; i < feature_dim_; ++i)
                norm += out[i] * out[i];
            norm = std::sqrt(norm) + 1e-6f;
            for (int i = 0; i < feature_dim_; ++i)
                out[i] /= norm;
        }

        features.push_back(std::move(out));
    }
}

} // namespace anytrt
