#include "detector_preprocess.h"

#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>

#include "image_utils.h"

namespace anytrt
{

DetectorPreprocessor::DetectorPreprocessor(
    const std::vector<float>& mean,
    const std::vector<float>& std,
    bool use_letterbox)
    : mean_(mean)
    , std_(std)
    , use_letterbox_(use_letterbox)
{
}

void DetectorPreprocessor::configure(nvinfer1::ICudaEngine* engine)
{
    int32_t nb = engine->getNbIOTensors();
    for (int32_t i = 0; i < nb; ++i)
    {
        const char* name = engine->getIOTensorName(i);
        if (engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT)
        {
            nvinfer1::Dims dims = engine->getTensorShape(name);
            if (dims.nbDims == 4)
            {
                input_h_ = dims.d[2];
                input_w_ = dims.d[3];
                break;
            }
        }
    }
}

void DetectorPreprocessor::process(
    const void* input_data,
    void* device_output,
    int batch_size)
{
    const cv::Mat* images = static_cast<const cv::Mat*>(input_data);
    int c = 3;
    size_t single_size = c * input_h_ * input_w_;
    host_buffer_.resize(batch_size * single_size);

    for (int b = 0; b < batch_size; ++b)
    {
        cv::Mat resized;
        resizeAndNormalize(
            images[b], resized, input_h_, input_w_,
            mean_, std_, use_letterbox_);

        std::vector<float> chw_data;
        normalizeAndHWC2CHW(resized, chw_data, mean_, std_);
        std::memcpy(
            host_buffer_.data() + b * single_size,
            chw_data.data(),
            single_size * sizeof(float));
    }

    cudaMemcpyAsync(
        device_output,
        host_buffer_.data(),
        host_buffer_.size() * sizeof(float),
        cudaMemcpyHostToDevice);
}

} // namespace anytrt
