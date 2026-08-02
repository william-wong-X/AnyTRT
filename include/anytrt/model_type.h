#pragma once

#include <string>
#include <algorithm>
#include <vector>

#include <NvInfer.h>

namespace anytrt
{

enum class ModelType
{
    kUnknown,
    kClassification,
    kObjectDetection,
    kSemanticSegmentation,
    kInstanceSegmentation,
    kPoseEstimation,
    kDepthEstimation,
    kSuperResolution,
    kOCR,
    kAudioASR,
    kTimeSeries,
    kFeatureExtraction
};

inline const char* modelTypeToString(ModelType type)
{
    switch (type)
    {
    case ModelType::kClassification:
        return "classification";
    case ModelType::kObjectDetection:
        return "object_detection";
    case ModelType::kSemanticSegmentation:
        return "semantic_segmentation";
    case ModelType::kInstanceSegmentation:
        return "instance_segmentation";
    case ModelType::kPoseEstimation:
        return "pose_estimation";
    case ModelType::kDepthEstimation:
        return "depth_estimation";
    case ModelType::kSuperResolution:
        return "super_resolution";
    case ModelType::kOCR:
        return "ocr";
    case ModelType::kAudioASR:
        return "audio_asr";
    case ModelType::kTimeSeries:
        return "time_series";
    case ModelType::kFeatureExtraction:
        return "feature_extraction";
    default:
        return "unknown";
    }
}

inline ModelType stringToModelType(const std::string& str)
{
    if (str == "classification") return ModelType::kClassification;
    if (str == "object_detection") return ModelType::kObjectDetection;
    if (str == "semantic_segmentation") return ModelType::kSemanticSegmentation;
    if (str == "instance_segmentation") return ModelType::kInstanceSegmentation;
    if (str == "pose_estimation") return ModelType::kPoseEstimation;
    if (str == "depth_estimation") return ModelType::kDepthEstimation;
    if (str == "super_resolution") return ModelType::kSuperResolution;
    if (str == "ocr") return ModelType::kOCR;
    if (str == "audio_asr") return ModelType::kAudioASR;
    if (str == "time_series") return ModelType::kTimeSeries;
    if (str == "feature_extraction") return ModelType::kFeatureExtraction;
    return ModelType::kUnknown;
}

struct TensorMeta
{
    std::string name;
    nvinfer1::Dims dims;
    nvinfer1::DataType dtype;
    nvinfer1::TensorIOMode io_mode;
};

inline bool isImageInput(const TensorMeta& tensor)
{
    return tensor.dims.nbDims == 4 &&
           tensor.dims.d[1] == 3 &&
           tensor.dims.d[0] == -1;
}

inline bool isSpectrogramInput(const TensorMeta& tensor)
{
    // Audio spectrogram: (N, 1, freq, time) or (N, C, T, F)
    return tensor.dims.nbDims == 4 && tensor.dims.d[0] == -1;
}

inline bool isSequenceInput(const TensorMeta& tensor)
{
    // Time series: (N, seq_len, features) or (N, features, seq_len)
    return tensor.dims.nbDims == 3 && tensor.dims.d[0] == -1;
}

inline bool dimsEqualExceptBatch(const nvinfer1::Dims& a, const nvinfer1::Dims& b)
{
    if (a.nbDims != b.nbDims) return false;
    for (int i = 1; i < a.nbDims; ++i)
    {
        if (a.d[i] != b.d[i] && a.d[i] != -1 && b.d[i] != -1)
            return false;
    }
    return true;
}

inline ModelType detectModelType(nvinfer1::ICudaEngine* engine)
{
    std::vector<TensorMeta> inputs, outputs;
    int32_t nb = engine->getNbIOTensors();

    for (int32_t i = 0; i < nb; ++i)
    {
        const char* name = engine->getIOTensorName(i);
        TensorMeta meta;
        meta.name = name;
        meta.dims = engine->getTensorShape(name);
        meta.dtype = engine->getTensorDataType(name);
        meta.io_mode = engine->getTensorIOMode(name);

        if (meta.io_mode == nvinfer1::TensorIOMode::kINPUT)
            inputs.push_back(meta);
        else if (meta.io_mode == nvinfer1::TensorIOMode::kOUTPUT)
            outputs.push_back(meta);
    }

    if (inputs.empty() || outputs.empty())
    {
        return ModelType::kUnknown;
    }

    // ============================================================
    // 1. Name-based heuristics (strongest signal)
    // ============================================================
    for (const auto& o : outputs)
    {
        std::string lower_name = o.name;
        std::transform(lower_name.begin(), lower_name.end(),
            lower_name.begin(), ::tolower);

        // Object detection
        if (lower_name.find("detection") != std::string::npos ||
            lower_name.find("boxes") != std::string::npos ||
            lower_name.find("bbox") != std::string::npos)
        {
            return ModelType::kObjectDetection;
        }

        // Classification
        if (lower_name.find("logit") != std::string::npos ||
            lower_name.find("softmax") != std::string::npos ||
            lower_name.find("prob") != std::string::npos ||
            lower_name.find("class_score") != std::string::npos)
        {
            return ModelType::kClassification;
        }

        // Depth
        if (lower_name.find("depth") != std::string::npos)
        {
            return ModelType::kDepthEstimation;
        }

        // Pose / keypoints
        if (lower_name.find("keypoint") != std::string::npos ||
            lower_name.find("heatmap") != std::string::npos ||
            lower_name.find("pose") != std::string::npos)
        {
            return ModelType::kPoseEstimation;
        }

        // OCR / text
        if (lower_name.find("logits") != std::string::npos &&
            lower_name.find("text") != std::string::npos)
        {
            return ModelType::kOCR;
        }

        // Segmentation
        if (lower_name.find("mask") != std::string::npos &&
            lower_name.find("segment") != std::string::npos)
        {
            return ModelType::kSemanticSegmentation;
        }
    }

    // ============================================================
    // 2. Non-image inputs (audio, time series)
    // ============================================================

    // Audio ASR: spectrogram input + 3D output (N, T', vocab)
    if (inputs.size() == 1 && isSpectrogramInput(inputs[0]))
    {
        for (const auto& o : outputs)
        {
            if (o.dims.nbDims == 3)
            {
                return ModelType::kAudioASR;
            }
        }
    }

    // Time series: sequence input + sequence output
    if (inputs.size() == 1 && isSequenceInput(inputs[0]))
    {
        for (const auto& o : outputs)
        {
            if (o.dims.nbDims == 3)
            {
                return ModelType::kTimeSeries;
            }
        }
    }

    // ============================================================
    // 3. Image-based shape heuristics
    // ============================================================
    if (inputs.size() == 1 && isImageInput(inputs[0]))
    {
        // --- Single output ---
        if (outputs.size() == 1)
        {
            const auto& out = outputs[0];

            // Classification: (N, num_classes)
            if (out.dims.nbDims == 2)
            {
                return ModelType::kClassification;
            }

            // Feature extraction: (N, embedding_dim) where dim is large
            // and no spatial structure
            if (out.dims.nbDims == 2 && out.dims.d[1] > 128)
            {
                return ModelType::kFeatureExtraction;
            }

            if (out.dims.nbDims == 4)
            {
                // Depth: single channel output
                if (out.dims.d[1] == 1)
                {
                    return ModelType::kDepthEstimation;
                }

                // Semantic segmentation: same spatial dims, more channels
                if (dimsEqualExceptBatch(out.dims, inputs[0].dims))
                {
                    if (out.dims.d[1] > inputs[0].dims.d[1])
                    {
                        return ModelType::kSemanticSegmentation;
                    }
                }

                // Pose estimation: (N, num_keypoints, H', W') heatmap
                if (out.dims.d[1] >= 14 && out.dims.d[1] <= 100 &&
                    dimsEqualExceptBatch(out.dims, inputs[0].dims))
                {
                    return ModelType::kPoseEstimation;
                }

                // Super-resolution: same channels, larger spatial
                if (out.dims.d[1] == inputs[0].dims.d[1] &&
                    (out.dims.d[2] > inputs[0].dims.d[2] ||
                     out.dims.d[3] > inputs[0].dims.d[3]))
                {
                    return ModelType::kSuperResolution;
                }
            }

            // OCR: 3D output (N, seq_len, vocab_size)
            if (out.dims.nbDims == 3)
            {
                return ModelType::kOCR;
            }
        }

        // --- Multiple outputs ---
        if (outputs.size() >= 2)
        {
            bool has_bbox = false;
            bool has_score = false;
            bool has_mask = false;
            bool has_keypoint = false;

            for (const auto& o : outputs)
            {
                std::string lower_name = o.name;
                std::transform(lower_name.begin(), lower_name.end(),
                    lower_name.begin(), ::tolower);

                if (lower_name.find("box") != std::string::npos ||
                    lower_name.find("loc") != std::string::npos)
                {
                    has_bbox = true;
                }
                else if (lower_name.find("score") != std::string::npos ||
                         lower_name.find("class") != std::string::npos ||
                         lower_name.find("conf") != std::string::npos)
                {
                    has_score = true;
                }
                else if (lower_name.find("mask") != std::string::npos)
                {
                    has_mask = true;
                }
                else if (lower_name.find("keypoint") != std::string::npos ||
                         lower_name.find("landmark") != std::string::npos)
                {
                    has_keypoint = true;
                }
            }

            // Instance segmentation: bbox + score + mask
            if (has_bbox && has_score && has_mask)
            {
                return ModelType::kInstanceSegmentation;
            }

            // Object detection: bbox + score
            if (has_bbox && has_score)
            {
                return ModelType::kObjectDetection;
            }

            // Pose estimation: bbox + keypoint
            if (has_bbox && has_keypoint)
            {
                return ModelType::kPoseEstimation;
            }
        }
    }

    return ModelType::kUnknown;
}

} // namespace anytrt
