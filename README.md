# AnyTRT

Universal C++ TensorRT inference framework supporting any ONNX model type with a configurable stage pipeline, GPU-direct pre/post-processing and a dual CPU/GPU stage registry.

## Features

- **12 Model Types**: Classification, Detection, Segmentation, Pose, Depth, OCR, Super Resolution, Feature Extraction, Audio ASR, Time Series
- **GPU-Direct Preprocessing**: upload → GPU stages → fused single-kernel `prepare` (swap + scale + normalize + HWC2CHW) writing straight into the engine input buffer. One H2D, zero round trips on the canonical chain
- **Dual CPU/GPU Stage Registry**: every stage name may register a CPU and a GPU implementation; the device is resolved once at engine load time (`"impl": "auto" | "gpu" | "cpu"`). Mixed-device chains are rejected at validation, never silently bridged mid-pipeline
- **GPU Post Reductions**: `argmax` / `ctc_decode` / `pose_heatmap_decode` run on device before the download boundary, shrinking D2H traffic by up to the channel factor; sparse stages (nms, conf_filter, topk) stay on CPU by design
- **Stage Timing**: set `ANYTRT_STAGE_TIMING=1` to log per-stage wall time
- **Dynamic Batch**: Configurable min/opt/max batch size
- **INT8 Calibration**: Built-in INT8 calibrator with calibration cache
- **Engine Caching**: ONNX→.engine auto-cached, validated by timestamps

## Dependencies

Place the following libraries under `3rdparty/` before building:

| Dependency | Version | Directory | Download |
|-----------|---------|-----------|----------|
| TensorRT | 10.15.1.29 | `3rdparty/TensorRT-10.15.1.29/` | [NVIDIA TensorRT](https://developer.nvidia.com/tensorrt) |
| OpenCV | 4.13.0 (CUDA enabled) | `3rdparty/opencv-4.13.0/` | [OpenCV](https://opencv.org/releases/) |
| Eigen3 | 5.0.0 | `3rdparty/engine-5.0.0/` (headers in `include/eigen3/`) | [Eigen](https://gitlab.com/libeigen/eigen) |
| nlohmann/json | 3.12.0 | `3rdparty/json-3.12.0/` (header-only) | [json](https://github.com/nlohmann/json/releases) |

### Expected `3rdparty/` structure

```
3rdparty/
├── TensorRT-10.15.1.29/
│   ├── include/
│   └── lib/
├── opencv-4.13.0/
│   ├── include/
│   └── lib/
├── engine-5.0.0/
│   └── include/eigen3/
└── json-3.12.0/
    └── include/nlohmann/
```

## Build

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

## Test

```bash
cmake --build build -j$(nproc)
./build/tests/anytrt_kernel_smoke    # kernel & pipeline smoke tests (no model needed)
```

> **Note**: `tests/` currently contains only `kernel_smoke.cpp` (CUDA kernels + prepare stage, no ONNX model required). There are no end-to-end engine integration tests yet; `examples/` is also missing. Contributions welcome.

## Configuration

```jsonc
{
  "engine": {
    "model_path": "yolov8s.onnx",
    "precision": "fp16",
    "device_id": 0,
    "dynamic_batch": { "enabled": true, "opt": 4, "max": 16 }
  },
  "preprocess": {
    "pipeline": [
      { "stage": "upload" },
      { "stage": "bgr2rgb" },
      { "stage": "letterbox", "params": { "fill": 114 } },
      { "stage": "scale", "params": { "factor": 0.00392156862 } },
      { "stage": "normalize" },
      { "stage": "hwc2chw" }
    ]
  },
  "postprocess": {
    "pipeline": [
      { "stage": "yolo_decode", "params": { "layout": "cxcywh" } },
      { "stage": "conf_filter", "params": { "threshold": 0.25 } },
      { "stage": "nms", "params": { "iou_threshold": 0.45 } }
    ]
  }
}
```

- Each stage accepts `"impl": "auto" | "gpu" | "cpu"` (default `auto`: GPU when
  available, otherwise the CPU fallback chain).
- On a GPU, the contiguous `[bgr2rgb] [scale] [normalize] hwc2chw` run is
  automatically fused into a single `prepare` kernel at load time.
- Post pipelines mixing GPU and CPU stages must insert an explicit
  `{ "stage": "download" }` at the device boundary (e.g. after a GPU `argmax`
  and before CPU `depth_colormap`); validation rejects anything else.

## Architecture

Two classes split the concerns:

| Class | Responsibility | Header |
|-------|---------------|--------|
| `TensorRTEngine` | Pure TensorRT backend: model load/build, execution context, device buffers, `enqueueV3` | `anytrt/tensorrt_engine.h` |
| `Infer` | Pipeline orchestration: pre-pipeline → TensorRT enqueue → post-pipeline, result getters | `anytrt/infer.h` |

Usage example:

```cpp
#include "anytrt/infer.h"

anytrt::Infer infer;
infer.loadFromConfig("config.json");   // parses engine + pre/post pipelines
infer.infer(images, batch_size);        // pre → TRT → post

auto dets = infer.getDetections();
auto texts = infer.getTexts();
```

`TensorRTEngine` can also be used directly for low-level tensor inference
without any pipeline:

```cpp
anytrt::TensorRTEngine engine;
engine.load("model.engine");
engine.infer(inputs, outputs, batch_size);
```

## Directory Structure

```
AnyTRT/
├── include/anytrt/              # Public API headers
│   ├── common.h                 # CUDA_CHECK, TRTLogger, CudaStream
│   ├── types.h                  # EngineConfig, result types
│   ├── model_type.h             # 12 ModelType enum + detectModelType()
│   ├── tensorrt_engine.h        # TensorRTEngine — pure TensorRT backend
│   ├── infer.h                  # Infer — pipeline orchestration + full inference
│   ├── stage.h                  # IPreStage/IPostStage, Pipeline, DataForm, contexts
│   ├── stage_registry.h         # Dual CPU/GPU stage registries
│   └── pipeline_config.h        # PipelineConfig, parsePipelineConfig(), fusion
├── src/
│   ├── backends/tensorrt/       # TensorRT backend
│   │   ├── model_loader.cpp     # ONNX→.engine build + cache
│   │   ├── tensorrt_engine.cpp  # TensorRT engine, context, buffers, enqueue
│   │   ├── infer.cpp            # Pipeline orchestration: pre → enqueue → post
│   │   ├── pipeline_config.cpp  # JSON config parser + prepare-chain fusion
│   │   └── int8_calibrator.cpp  # INT8 calibration
│   └── nodes/                   # Stage implementations
│       ├── kernels/             # CUDA kernels (prepare, hwc2chw, argmax, ctc, heatmap)
│       ├── preprocess/stages/   # upload, bgr2rgb, resize, letterbox, scale,
│       │                        # normalize, hwc2chw, prepare (GPU + CPU variants)
│       └── postprocess/stages/  # argmax, ctc_decode, pose_heatmap_decode (GPU+CPU),
│                                # download, nms, conf_filter, topk, yolo_decode, ...
├── tests/                       # kernel_smoke (no-model smoke tests)
├── examples/                    # (missing) usage examples — not yet added
├── cmake/                       # CMake modules
└── 3rdparty/                    # Pre-built dependencies (gitignored)
```

## Status & Roadmap

| Area | Status |
|------|--------|
| TensorRTEngine (pure TensorRT backend) | ✅ Complete |
| Infer (pipeline orchestration + full inference) | ✅ Complete |
| Core pipeline (pre + post stages, CPU/GPU registry) | ✅ Complete |
| Fused `prepare` kernel (single-pass uint8 preprocess) | ✅ Complete |
| `download` stage (device→host post boundary) | ✅ Complete |
| JSON config → pipeline auto-wiring | ✅ Complete |
| Stage timing (`ANYTRT_STAGE_TIMING=1`) | ✅ Complete |
| Dynamic batch + INT8 calibration | ✅ Complete |
| End-to-end usage examples | ❌ Missing (`examples/` not added) |
| Integration tests (engine + ONNX model) | ❌ Missing (`tests/` has smoke test only) |
| Pipeline presets (`"name": "yolov8"` without `pipeline`) | ❌ Not implemented — use explicit `pipeline` array |
