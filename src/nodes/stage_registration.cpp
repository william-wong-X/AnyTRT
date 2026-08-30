#include "anytrt/stage_registry.h"
#include "preprocess/stages/upload.h"
#include "preprocess/stages/bgr2rgb.h"
#include "preprocess/stages/resize.h"
#include "preprocess/stages/letterbox.h"
#include "preprocess/stages/scale.h"
#include "preprocess/stages/normalize.h"
#include "preprocess/stages/hwc2chw.h"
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

namespace
{

struct AutoRegister
{
    AutoRegister()
    {
        auto& pre = anytrt::PreStageRegistry::instance();
        auto& post = anytrt::PostStageRegistry::instance();

        pre.registerStage("upload",
            []() { return std::make_unique<anytrt::UploadStage>(); });
        pre.registerStage("bgr2rgb",
            []() { return std::make_unique<anytrt::Bgr2RgbStage>(); });
        pre.registerStage("resize",
            []() { return std::make_unique<anytrt::ResizeStage>(); });
        pre.registerStage("letterbox",
            []() { return std::make_unique<anytrt::LetterboxStage>(); });
        pre.registerStage("scale",
            []() { return std::make_unique<anytrt::ScaleStage>(); });
        pre.registerStage("normalize",
            []() { return std::make_unique<anytrt::NormalizeStage>(); });
        pre.registerStage("hwc2chw",
            []() { return std::make_unique<anytrt::Hwc2ChwStage>(); });

        post.registerStage("conf_filter",
            []() { return std::make_unique<anytrt::ConfFilterStage>(); });
        post.registerStage("nms",
            []() { return std::make_unique<anytrt::NmsStage>(); });
        post.registerStage("topk",
            []() { return std::make_unique<anytrt::TopkStage>(); });
        post.registerStage("argmax",
            []() { return std::make_unique<anytrt::ArgmaxStage>(); });
        post.registerStage("yolo_decode",
            []() { return std::make_unique<anytrt::YoloDecodeStage>(); });
        post.registerStage("depth_colormap",
            []() { return std::make_unique<anytrt::DepthColormapStage>(); });
        post.registerStage("l2_normalize",
            []() { return std::make_unique<anytrt::L2NormalizeStage>(); });
        post.registerStage("ctc_decode",
            []() { return std::make_unique<anytrt::CtcDecodeStage>(); });
        post.registerStage("denorm_to_mat",
            []() { return std::make_unique<anytrt::DenormToMatStage>(); });
        post.registerStage("pose_heatmap_decode",
            []() { return std::make_unique<anytrt::PoseHeatmapDecodeStage>(); });
    }
};

static AutoRegister g_auto_register;

} // anonymous namespace
