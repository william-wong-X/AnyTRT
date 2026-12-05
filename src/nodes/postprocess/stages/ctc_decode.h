#pragma once

#include <string>
#include <vector>

#include "anytrt/stage.h"
#include "anytrt/stage_registry.h"

namespace anytrt
{

// CPU impl: dense argmax + blank/skip dedup + char_set lookup, all on host.
class CtcDecodeStage : public IPostStage
{
public:
    void configureParams(const nlohmann::json& params) override;
    DataForm inputForm() const override { return DataForm::kTensorHost; }
    DataForm outputForm() const override { return DataForm::kTexts; }
    void process(PostContext& ctx) override;

protected:
    // Shared CTC assembly (blank=0, skip repeated) used by both impls once
    // the per-timestep ids are available on the host.
    void assemble(const std::vector<int>& ids, int batch, int seq_len,
        PostContext& ctx);

    std::vector<std::string> char_set_;
};

// GPU impl: argmax over [B, T, C] runs on device; only the [B, T] id matrix
// (T ints, not T*C floats) crosses to the host for the string assembly.
class CtcDecodeGpuStage : public CtcDecodeStage
{
public:
    DataForm inputForm() const override { return DataForm::kDeviceBlob; }
    DataForm outputForm() const override { return DataForm::kTexts; }
    void process(PostContext& ctx) override;
    ~CtcDecodeGpuStage() override;

private:
    void* pinned_ = nullptr;
    size_t pinned_bytes_ = 0;
};

} // namespace anytrt
