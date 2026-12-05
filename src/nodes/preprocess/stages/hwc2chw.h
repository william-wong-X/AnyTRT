#pragma once

#include "anytrt/stage.h"
#include "anytrt/stage_registry.h"

namespace anytrt
{

// GPU chain: float HWC GpuMat -> dense NCHW float, straight into the engine
// input buffer. For the canonical uint8 chain use 'prepare' instead, which
// fuses scale + normalize + channel swap into the same pass.
class Hwc2ChwStage : public IPreStage
{
public:
    DataForm inputForm() const override { return DataForm::kGpuMatBatch; }
    DataForm outputForm() const override { return DataForm::kDeviceBlob; }
    void process(PreContext& ctx) override;
};

// CPU chain: repack float HWC Mats into a dense NCHW host blob that the CPU
// 'upload' stage then pushes to device.
class Hwc2ChwCpuStage : public IPreStage
{
public:
    DataForm inputForm() const override { return DataForm::kCpuMatBatch; }
    DataForm outputForm() const override { return DataForm::kHostBlob; }
    void process(PreContext& ctx) override;
};

} // namespace anytrt
