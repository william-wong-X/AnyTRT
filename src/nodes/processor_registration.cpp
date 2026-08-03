#include "anytrt/processor_registry.h"

#include "preprocess/classifier_preprocess.h"
#include "preprocess/detector_preprocess.h"
#include "preprocess/segmenter_preprocess.h"
#include "preprocess/generic_preprocess.h"
#include "postprocess/classifier_postprocess.h"
#include "postprocess/detector_postprocess.h"
#include "postprocess/segmenter_postprocess.h"
#include "postprocess/depth_postprocess.h"
#include "postprocess/feature_extractor_postprocess.h"
#include "postprocess/super_resolution_postprocess.h"
#include "postprocess/ocr_postprocess.h"
#include "postprocess/pose_postprocess.h"

namespace anytrt
{

struct AutoRegister
{
    AutoRegister()
    {
        auto& reg = ProcessorRegistry::instance();

        // Preprocessors
        reg.registerPreprocessor("classifier",
            []() -> std::unique_ptr<IPreprocessor> {
                return std::make_unique<ClassifierPreprocessor>();
            });

        reg.registerPreprocessor("detector",
            []() -> std::unique_ptr<IPreprocessor> {
                return std::make_unique<DetectorPreprocessor>();
            });

        reg.registerPreprocessor("segmenter",
            []() -> std::unique_ptr<IPreprocessor> {
                return std::make_unique<SegmenterPreprocessor>();
            });

        reg.registerPreprocessor("generic",
            []() -> std::unique_ptr<IPreprocessor> {
                return std::make_unique<GenericPreprocessor>();
            });

        // Postprocessors
        reg.registerPostprocessor("classifier",
            []() -> std::unique_ptr<IPostprocessor> {
                return std::make_unique<ClassifierPostprocessor>();
            });

        reg.registerPostprocessor("detector",
            []() -> std::unique_ptr<IPostprocessor> {
                return std::make_unique<DetectorPostprocessor>();
            });

        reg.registerPostprocessor("segmenter",
            []() -> std::unique_ptr<IPostprocessor> {
                return std::make_unique<SegmenterPostprocessor>();
            });

        reg.registerPostprocessor("depth",
            []() -> std::unique_ptr<IPostprocessor> {
                return std::make_unique<DepthPostprocessor>();
            });

        reg.registerPostprocessor("feature_extractor",
            []() -> std::unique_ptr<IPostprocessor> {
                return std::make_unique<FeatureExtractorPostprocessor>();
            });

        reg.registerPostprocessor("super_resolution",
            []() -> std::unique_ptr<IPostprocessor> {
                return std::make_unique<SuperResolutionPostprocessor>();
            });

        reg.registerPostprocessor("ocr",
            []() -> std::unique_ptr<IPostprocessor> {
                return std::make_unique<OCRPostprocessor>();
            });

        reg.registerPostprocessor("pose",
            []() -> std::unique_ptr<IPostprocessor> {
                return std::make_unique<PosePostprocessor>();
            });
    }
};

static AutoRegister g_auto_register;

} // namespace anytrt
