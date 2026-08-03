#include "classifier_postprocess.h"

#include <algorithm>
#include <cuda_runtime.h>

#include "kernels/cuda_kernels.h"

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
    int batch_size,
    void* result)
{
    auto& detections = *static_cast<std::vector<ClassifyResult>*>(result);
    detections.clear();

    host_buffer_.resize(batch_size * num_classes_);
    cudaMemcpy(
        host_buffer_.data(),
        device_output,
        batch_size * num_classes_ * sizeof(float),
        cudaMemcpyDeviceToHost);

    for (int b = 0; b < batch_size; ++b)
    {
        const float* scores = host_buffer_.data() + b * num_classes_;

        std::vector<int> indices(num_classes_);
        for (int i = 0; i < num_classes_; ++i)
            indices[i] = i;

        int k = std::min(top_k_, num_classes_);
        std::partial_sort(
            indices.begin(),
            indices.begin() + k,
            indices.end(),
            [&scores](int a, int b) { return scores[a] > scores[b]; });

        ClassifyResult det;
        det.class_id = indices[0];
        det.confidence = scores[indices[0]];
        for (int i = 0; i < k; ++i)
        {
            det.top_k.emplace_back(indices[i], scores[indices[i]]);
        }
        detections.push_back(det);
    }
}

} // namespace anytrt
