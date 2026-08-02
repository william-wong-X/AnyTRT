#include "anytrt/processor_registry.h"

#include "preprocess/classifier_preprocess.h"
#include "preprocess/detector_preprocess.h"
#include "postprocess/classifier_postprocess.h"
#include "postprocess/detector_postprocess.h"
#include "postprocess/segmenter_postprocess.h"

namespace anytrt
{

struct AutoRegister
{
    AutoRegister()
    {
        auto& reg = ProcessorRegistry::instance();

        // ============================================================
        // Preprocessors
        // ============================================================
        // "classifier": used by classification, feature extraction,
        //   super-resolution, OCR, depth, segmentation
        reg.registerPreprocessor("classifier",
            []() -> std::unique_ptr<IPreprocessor> {
                return std::make_unique<ClassifierPreprocessor>();
            });

        // "detector": used by object detection, instance segmentation,
        //   pose estimation
        reg.registerPreprocessor("detector",
            []() -> std::unique_ptr<IPreprocessor> {
                return std::make_unique<DetectorPreprocessor>();
            });

        // ============================================================
        // Postprocessors
        // ============================================================
        // "classifier": classification, feature extraction
        reg.registerPostprocessor("classifier",
            []() -> std::unique_ptr<IPostprocessor> {
                return std::make_unique<ClassifierPostprocessor>();
            });

        // "detector": object detection
        reg.registerPostprocessor("detector",
            []() -> std::unique_ptr<IPostprocessor> {
                return std::make_unique<DetectorPostprocessor>();
            });

        // "segmenter": semantic segmentation
        reg.registerPostprocessor("segmenter",
            []() -> std::unique_ptr<IPostprocessor> {
                return std::make_unique<SegmenterPostprocessor>();
            });

        // ============================================================
        // NOT registered (users must implement):
        //   "instance_detector" - instance segmentation
        //   "depth"             - depth estimation
        //   "pose"              - pose estimation
        //   "super_resolution"  - super resolution
        //   "ocr"               - text recognition
        //   "asr"               - audio speech recognition
        //   "timeseries"        - time series forecasting
        // ============================================================
    }
};

static AutoRegister g_auto_register;

} // namespace anytrt
