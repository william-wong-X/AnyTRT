#pragma once

#include <string>
#include <vector>

namespace anytrt
{

enum class Precision
{
    kFP32,
    kFP16,
    kINT8
};

struct EngineConfig
{
    int device_id = 0;
    int max_batch_size = 1;
    int opt_batch_size = 1;
    Precision precision = Precision::kFP32;
    bool enable_dynamic_batch = false;

    // INT8 calibration settings (only used when precision == kINT8)
    std::string calib_data_dir;
    std::string calib_cache_file = "calibration.cache";
    int calib_batch_size = 1;
    int calib_num_batches = 100;
};

struct TensorInfo
{
    std::string name;
    std::vector<int> dims;
    size_t byte_size = 0;
};

} // namespace anytrt
