#pragma once

#include <string>
#include <vector>

#include <NvInfer.h>
#include <cuda_runtime.h>

namespace anytrt
{

class Int8Calibrator : public nvinfer1::IInt8EntropyCalibrator2
{
public:
    Int8Calibrator(
        const std::string& data_dir,
        int batch_size,
        int num_batches,
        const std::string& cache_file);

    ~Int8Calibrator() override;

    Int8Calibrator(const Int8Calibrator&) = delete;
    Int8Calibrator& operator=(const Int8Calibrator&) = delete;

    int32_t getBatchSize() const noexcept override;
    bool getBatch(
        void* bindings[],
        char const* names[],
        int32_t nbBindings) noexcept override;
    void const* readCalibrationCache(std::size_t& length) noexcept override;
    void writeCalibrationCache(
        void const* ptr,
        std::size_t length) noexcept override;

private:
    bool loadBatch();

    int batch_size_;
    int num_batches_;
    int batch_idx_ = 0;
    std::string cache_file_;
    std::string data_dir_;

    std::vector<float> input_host_;
    void* device_input_ = nullptr;

    std::vector<char> calib_cache_;
};

} // namespace anytrt
