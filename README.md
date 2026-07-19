# AnyTRT

C++ inference project based on TensorRT.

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
