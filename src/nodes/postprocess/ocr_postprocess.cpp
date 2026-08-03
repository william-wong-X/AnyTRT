#include "ocr_postprocess.h"

#include <cuda_runtime.h>

#include "kernels/cuda_kernels.h"

namespace anytrt
{

OCRPostprocessor::OCRPostprocessor(const std::vector<std::string>& char_set)
    : char_set_(char_set)
{
}

void OCRPostprocessor::configure(nvinfer1::ICudaEngine* engine)
{
    int32_t nb = engine->getNbIOTensors();
    for (int32_t i = 0; i < nb; ++i)
    {
        const char* name = engine->getIOTensorName(i);
        if (engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kOUTPUT)
        {
            nvinfer1::Dims dims = engine->getTensorShape(name);
            if (dims.nbDims == 3)
            {
                seq_len_ = dims.d[1];
                num_classes_ = dims.d[2];
                break;
            }
        }
    }
}

void OCRPostprocessor::process(
    const void* device_output,
    int batch_size,
    void* result)
{
    auto& texts = *static_cast<std::vector<std::vector<std::string>>*>(result);
    texts.clear();

    size_t total = batch_size * seq_len_ * num_classes_;
    std::vector<float> host_float(total);
    cudaMemcpy(
        host_float.data(),
        device_output,
        total * sizeof(float),
        cudaMemcpyDeviceToHost);

    for (int b = 0; b < batch_size; ++b)
    {
        std::vector<std::string> seq;
        int prev = -1;

        for (int t = 0; t < seq_len_; ++t)
        {
            const float* logits = host_float.data() + b * seq_len_ * num_classes_
                + t * num_classes_;

            int best = 0;
            for (int c = 1; c < num_classes_; ++c)
            {
                if (logits[c] > logits[best])
                    best = c;
            }

            if (best != 0 && best != prev)
            {
                if (best >= 0 && best < static_cast<int>(char_set_.size()))
                    seq.push_back(char_set_[best]);
            }
            prev = best;
        }

        texts.push_back(std::move(seq));
    }
}

} // namespace anytrt
