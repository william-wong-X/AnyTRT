# AnyTRT

Universal C++ TensorRT inference framework supporting any ONNX model type with GPU-accelerated pre/post-processing and extensible processor registry.

## Features

- **12 Model Types**: Classification, Detection, Segmentation, Pose, Depth, OCR, Super Resolution, Feature Extraction, Audio ASR, Time Series
- **GPU Preprocessing**: All preprocessors run on GPU (resize, normalize, HWC→CHW via CUDA kernels)
- **Extensible Registry**: Custom preprocessors/postprocessors auto-register and auto-detect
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
cd build && ctest -V
```

## Directory Structure

```
AnyTRT/
├── include/anytrt/              # Public API headers
│   ├── common.h                 # CUDA_CHECK, TRTLogger, CudaStream
│   ├── types.h                  # EngineConfig, result types
│   ├── model_type.h             # 12 ModelType enum + detectModelType()
│   ├── tensorrt_engine.h        # TensorRTEngine main class
│   ├── preprocessor.h           # IPreprocessor interface
│   ├── postprocessor.h          # IPostprocessor interface
│   └── processor_registry.h     # ProcessorRegistry singleton
├── src/
│   ├── backends/tensorrt/       # TensorRT backend
│   │   ├── model_loader.cpp     # ONNX→.engine build + cache
│   │   ├── tensorrt_engine.cpp  # Engine init, buffer alloc, inference
│   │   └── int8_calibrator.cpp  # INT8 calibration
│   └── nodes/                   # GPU pre/post processors
│       ├── kernels/             # CUDA kernels (HWC2CHW, argmax, softmax)
│       ├── preprocess/          # GPU preprocessors
│       └── postprocess/         # GPU+CPU postprocessors
├── cmake/                       # CMake modules
├── 3rdparty/                    # Pre-built dependencies (gitignored)
├── tests/                       # Unit tests
└── examples/                    # Usage examples
```
