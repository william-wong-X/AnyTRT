#pragma once

#include <vector>

#include "anytrt/stage.h"
#include "anytrt/stage_registry.h"

namespace anytrt
{

// GPU chain: upload CPU images to device memory through a pinned staging
// buffer with async copies on the engine stream (no pageable-mem sync stall).
class UploadStage : public IPreStage
{
public:
    ~UploadStage() override;
    DataForm inputForm() const override { return DataForm::kCpuMatBatch; }
    DataForm outputForm() const override { return DataForm::kGpuMatBatch; }
    void process(PreContext& ctx) override;

private:
    std::vector<cv::cuda::HostMem> pinned_pool_;
};

// CPU chain: push a dense NCHW float host blob into the engine input buffer.
// Sits at the END of a CPU pipeline (after hwc2chw).
class UploadHostStage : public IPreStage
{
public:
    DataForm inputForm() const override { return DataForm::kHostBlob; }
    DataForm outputForm() const override { return DataForm::kDeviceBlob; }
    void process(PreContext& ctx) override;
};

} // namespace anytrt
