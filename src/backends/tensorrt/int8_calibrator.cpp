#include "anytrt/int8_calibrator.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>

#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>

namespace anytrt
{

namespace fs = std::filesystem;

Int8Calibrator::Int8Calibrator(
    const std::string& data_dir,
    int batch_size,
    int num_batches,
    const std::string& cache_file)
    : batch_size_(batch_size)
    , num_batches_(num_batches)
    , cache_file_(cache_file)
    , data_dir_(data_dir)
{
}

Int8Calibrator::~Int8Calibrator()
{
    if (device_input_)
    {
        cudaFree(device_input_);
    }
}

int32_t Int8Calibrator::getBatchSize() const noexcept
{
    return batch_size_;
}

bool Int8Calibrator::getBatch(
    void* bindings[],
    char const* names[],
    int32_t nbBindings) noexcept
{
    if (batch_idx_ >= num_batches_)
    {
        return false;
    }

    if (!loadBatch())
    {
        return false;
    }

    if (!device_input_)
    {
        cudaMalloc(&device_input_, input_host_.size() * sizeof(float));
    }

    cudaMemcpyAsync(
        device_input_,
        input_host_.data(),
        input_host_.size() * sizeof(float),
        cudaMemcpyHostToDevice);

    bindings[0] = device_input_;
    ++batch_idx_;
    return true;
}

bool Int8Calibrator::loadBatch()
{
    std::vector<std::string> image_files;
    for (const auto& entry : fs::directory_iterator(data_dir_))
    {
        const auto& path = entry.path();
        std::string ext = path.extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp")
        {
            image_files.push_back(path.string());
        }
    }

    std::sort(image_files.begin(), image_files.end());

    if (image_files.empty())
    {
        return false;
    }

    int start_idx = (batch_idx_ * batch_size_) % image_files.size();

    // Assume model input is 3xHxW, use a default size if not known
    // In practice, this should match the model's input dimensions
    int c = 3, h = 640, w = 640;
    input_host_.resize(batch_size_ * c * h * w);

    for (int b = 0; b < batch_size_; ++b)
    {
        int idx = (start_idx + b) % image_files.size();
        cv::Mat img = cv::imread(image_files[idx], cv::IMREAD_COLOR);
        if (img.empty())
        {
            std::cerr << "[INT8 Calibrator] Failed to load: "
                      << image_files[idx] << std::endl;
            return false;
        }

        cv::Mat resized;
        cv::resize(img, resized, cv::Size(w, h));

        // HWC -> CHW, BGR -> RGB, normalize to [0, 1]
        resized.convertTo(resized, CV_32FC3, 1.0 / 255.0);

        float* ptr = input_host_.data() + b * c * h * w;
        for (int ch = 0; ch < c; ++ch)
        {
            for (int row = 0; row < h; ++row)
            {
                for (int col = 0; col < w; ++col)
                {
                    // OpenCV is BGR, convert to RGB
                    int src_ch = c - 1 - ch;
                    ptr[ch * h * w + row * w + col] =
                        resized.at<cv::Vec3f>(row, col)[src_ch];
                }
            }
        }
    }

    return true;
}

void const* Int8Calibrator::readCalibrationCache(std::size_t& length) noexcept
{
    calib_cache_.clear();
    std::ifstream input(cache_file_, std::ios::binary);
    if (input.good())
    {
        input.seekg(0, std::ios::end);
        size_t size = input.tellg();
        input.seekg(0, std::ios::beg);
        calib_cache_.resize(size);
        input.read(calib_cache_.data(), size);
        length = calib_cache_.size();
        return calib_cache_.data();
    }
    length = 0;
    return nullptr;
}

void Int8Calibrator::writeCalibrationCache(
    void const* ptr,
    std::size_t length) noexcept
{
    std::ofstream output(cache_file_, std::ios::binary);
    if (output.good())
    {
        output.write(static_cast<const char*>(ptr), length);
    }
}

} // namespace anytrt
