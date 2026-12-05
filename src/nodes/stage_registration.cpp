#include "anytrt/stage_registry.h"

#include "preprocess/stages/upload.h"
#include "preprocess/stages/bgr2rgb.h"
#include "preprocess/stages/resize.h"
#include "preprocess/stages/letterbox.h"
#include "preprocess/stages/scale.h"
#include "preprocess/stages/normalize.h"
#include "preprocess/stages/hwc2chw.h"
#include "preprocess/stages/prepare.h"

#include "postprocess/stages/conf_filter.h"
#include "postprocess/stages/nms.h"
#include "postprocess/stages/topk.h"
#include "postprocess/stages/argmax.h"
#include "postprocess/stages/yolo_decode.h"
#include "postprocess/stages/depth_colormap.h"
#include "postprocess/stages/l2_normalize.h"
#include "postprocess/stages/ctc_decode.h"
#include "postprocess/stages/denorm_to_mat.h"
#include "postprocess/stages/pose_heatmap_decode.h"
#include "postprocess/stages/download.h"

namespace
{

namespace builtin
{

void doRegister()
{
    static bool done = false;
    if (done) return;
    done = true;

    auto& pre = anytrt::PreStageRegistry::instance();
    auto& post = anytrt::PostStageRegistry::instance();

    // ---- preprocess: GPU implementations -----------------------------
    pre.registerStage("upload", anytrt::Device::kGPU,
        []() { return std::make_unique<anytrt::UploadStage>(); });
    pre.registerStage("bgr2rgb", anytrt::Device::kGPU,
        []() { return std::make_unique<anytrt::Bgr2RgbStage>(); });
    pre.registerStage("resize", anytrt::Device::kGPU,
        []() { return std::make_unique<anytrt::ResizeStage>(); });
    pre.registerStage("letterbox", anytrt::Device::kGPU,
        []() { return std::make_unique<anytrt::LetterboxStage>(); });
    pre.registerStage("scale", anytrt::Device::kGPU,
        []() { return std::make_unique<anytrt::ScaleStage>(); });
    pre.registerStage("normalize", anytrt::Device::kGPU,
        []() { return std::make_unique<anytrt::NormalizeStage>(); });
    pre.registerStage("hwc2chw", anytrt::Device::kGPU,
        []() { return std::make_unique<anytrt::Hwc2ChwStage>(); });
    pre.registerStage("prepare", anytrt::Device::kGPU,
        []() { return std::make_unique<anytrt::PrepareStage>(); });

    // ---- preprocess: CPU implementations (fallback chain) -------------
    pre.registerStage("bgr2rgb", anytrt::Device::kCPU,
        []() { return std::make_unique<anytrt::Bgr2RgbCpuStage>(); });
    pre.registerStage("resize", anytrt::Device::kCPU,
        []() { return std::make_unique<anytrt::ResizeCpuStage>(); });
    pre.registerStage("letterbox", anytrt::Device::kCPU,
        []() { return std::make_unique<anytrt::LetterboxCpuStage>(); });
    pre.registerStage("scale", anytrt::Device::kCPU,
        []() { return std::make_unique<anytrt::ScaleCpuStage>(); });
    pre.registerStage("normalize", anytrt::Device::kCPU,
        []() { return std::make_unique<anytrt::NormalizeCpuStage>(); });
    pre.registerStage("hwc2chw", anytrt::Device::kCPU,
        []() { return std::make_unique<anytrt::Hwc2ChwCpuStage>(); });
    pre.registerStage("upload", anytrt::Device::kCPU,
        []() { return std::make_unique<anytrt::UploadHostStage>(); });

    // ---- postprocess: CPU (sparse/small data stays on host) -----------
    post.registerStage("conf_filter", anytrt::Device::kCPU,
        []() { return std::make_unique<anytrt::ConfFilterStage>(); });
    post.registerStage("nms", anytrt::Device::kCPU,
        []() { return std::make_unique<anytrt::NmsStage>(); });
    post.registerStage("topk", anytrt::Device::kCPU,
        []() { return std::make_unique<anytrt::TopkStage>(); });
    post.registerStage("argmax", anytrt::Device::kCPU,
        []() { return std::make_unique<anytrt::ArgmaxStage>(); });
    post.registerStage("yolo_decode", anytrt::Device::kCPU,
        []() { return std::make_unique<anytrt::YoloDecodeStage>(); });
    post.registerStage("depth_colormap", anytrt::Device::kCPU,
        []() { return std::make_unique<anytrt::DepthColormapStage>(); });
    post.registerStage("l2_normalize", anytrt::Device::kCPU,
        []() { return std::make_unique<anytrt::L2NormalizeStage>(); });
    post.registerStage("ctc_decode", anytrt::Device::kCPU,
        []() { return std::make_unique<anytrt::CtcDecodeStage>(); });
    post.registerStage("denorm_to_mat", anytrt::Device::kCPU,
        []() { return std::make_unique<anytrt::DenormToMatStage>(); });
    post.registerStage("pose_heatmap_decode", anytrt::Device::kCPU,
        []() { return std::make_unique<anytrt::PoseHeatmapDecodeStage>(); });

    // ---- postprocess: GPU dense reductions (run before download) -----
    post.registerStage("argmax", anytrt::Device::kGPU,
        []() { return std::make_unique<anytrt::ArgmaxGpuStage>(); });
    post.registerStage("ctc_decode", anytrt::Device::kGPU,
        []() { return std::make_unique<anytrt::CtcDecodeGpuStage>(); });
    post.registerStage("pose_heatmap_decode", anytrt::Device::kGPU,
        []() { return std::make_unique<anytrt::PoseHeatmapDecodeGpuStage>(); });

    // ---- postprocess: transfer boundary (GPU segment -> CPU segment) --
    post.registerStage("download", anytrt::Device::kGPU,
        []() { return std::make_unique<anytrt::DownloadStage>(); });
}

} // namespace builtin

// Static-init registration (runs when this object file is pulled into the
// link). TensorRTEngine::load additionally calls anytrt::registerAllStages()
// explicitly, which guarantees registration even when the linker drops this
// object from a static archive.
struct AutoRegister
{
    AutoRegister() { builtin::doRegister(); }
};

static AutoRegister g_auto_register;

} // anonymous namespace

namespace anytrt
{

void registerAllStages()
{
    builtin::doRegister();
}

} // namespace anytrt
