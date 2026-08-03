#include "pose_postprocess.h"

#include <cuda_runtime.h>

namespace anytrt
{

PosePostprocessor::PosePostprocessor(float conf_thresh, int num_keypoints)
    : conf_thresh_(conf_thresh)
    , num_keypoints_(num_keypoints)
{
}

void PosePostprocessor::configure(nvinfer1::ICudaEngine* engine)
{
    int32_t nb = engine->getNbIOTensors();
    for (int32_t i = 0; i < nb; ++i)
    {
        const char* name = engine->getIOTensorName(i);
        if (engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kOUTPUT)
        {
            nvinfer1::Dims dims = engine->getTensorShape(name);
            if (dims.nbDims == 4)
            {
                output_h_ = dims.d[2];
                output_w_ = dims.d[3];
                num_keypoints_ = dims.d[1];
                break;
            }
        }
    }
}

void PosePostprocessor::process(
    const void* device_output,
    int batch_size,
    void* result)
{
    auto& poses = *static_cast<std::vector<PoseResult>*>(result);
    poses.clear();

    size_t total = batch_size * num_keypoints_ * 3 * output_h_ * output_w_;
    host_buffer_.resize(total);
    cudaMemcpy(
        host_buffer_.data(),
        device_output,
        total * sizeof(float),
        cudaMemcpyDeviceToHost);

    for (int b = 0; b < batch_size; ++b)
    {
        PoseResult pose;
        const float* data = host_buffer_.data()
            + b * num_keypoints_ * 3 * output_h_ * output_w_;

        for (int k = 0; k < num_keypoints_; ++k)
        {
            const float* kx = data + (k * 3 + 0) * output_h_ * output_w_;
            const float* ky = data + (k * 3 + 1) * output_h_ * output_w_;
            const float* kc = data + (k * 3 + 2) * output_h_ * output_w_;

            float max_conf = -1.0f;
            int best_x = 0, best_y = 0;
            for (int i = 0; i < output_h_ * output_w_; ++i)
            {
                if (kc[i] > max_conf)
                {
                    max_conf = kc[i];
                    best_x = i % output_w_;
                    best_y = i / output_w_;
                }
            }

            if (max_conf > conf_thresh_)
            {
                pose.keypoints.emplace_back(
                    best_x / static_cast<float>(output_w_),
                    best_y / static_cast<float>(output_h_),
                    max_conf);
            }
            else
            {
                pose.keypoints.emplace_back(-1.0f, -1.0f, 0.0f);
            }
        }
        poses.push_back(std::move(pose));
    }
}

} // namespace anytrt
