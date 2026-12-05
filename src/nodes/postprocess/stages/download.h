#pragma once

#include "anytrt/stage.h"
#include "anytrt/stage_registry.h"

namespace anytrt
{

// Transfer stage closing a GPU segment of the post pipeline:
// DeviceBlob -> TensorHost. Copies the (possibly reduced) device blob through
// a pinned staging buffer on the engine stream with a single sync, converting
// to float host_data. A CPU stage placed before it is rejected at validation
// time (form mismatch), which keeps chains free of hidden mid-pipeline
// round trips.
class DownloadStage : public IPostStage
{
public:
    ~DownloadStage() override;
    DataForm inputForm() const override { return DataForm::kDeviceBlob; }
    DataForm outputForm() const override { return DataForm::kTensorHost; }
    void process(PostContext& ctx) override;

private:
    void* pinned_ = nullptr;
    size_t pinned_bytes_ = 0;
};

} // namespace anytrt
