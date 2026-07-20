#include "anytrt/processor_registry.h"

#include "preprocess/classifier_preprocess.h"
#include "preprocess/detector_preprocess.h"
#include "preprocess/segmenter_preprocess.h"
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
    }
};

static AutoRegister g_auto_register;

} // namespace anytrt
