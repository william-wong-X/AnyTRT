# AGENTS.md - Guidelines for Agentic Coding

## Project Overview

AnyTRT is a C++ inference project using:
- **TensorRT 10.15.1** (NVIDIA deep learning inference)
- **OpenCV 4.13.0** (image processing)
- **Eigen3** (linear algebra)
- **nlohmann/json 3.12.0** (JSON parsing)

## Build System (CMake)

### Standard Build Commands
```bash
# Configure build (out-of-source)
cmake -B build -DCMAKE_BUILD_TYPE=Release

# Build the project
cmake --build build -j$(nproc)

# Build with verbose output
cmake --build build -j$(nproc) --verbose
```

### Running Tests
```bash
# Run all tests
cd build && ctest

# Run a single test by name
cd build && ctest -R <test_name>

# Run tests with verbose output
cd build && ctest -V

# Run a specific test binary directly
./build/tests/test_name
```

### Linting and Formatting
```bash
# Format code (if clang-format configured)
find src/ -name "*.cpp" -o -name "*.h" | xargs clang-format -i

# Check formatting without modifying
find src/ -name "*.cpp" -o -name "*.h" | xargs clang-format --dry-run --Werror
```

## Code Style

### General Rules
- **Indentation**: 4 spaces (no tabs)
- **Line length**: 120 characters max
- **File encoding**: UTF-8, LF line endings
- **Braces**: Allman style (opening brace on new line)

### Naming Conventions
| Element          | Convention          | Example              |
|------------------|---------------------|----------------------|
| Classes/Structs  | PascalCase          | `TensorRTInfer`      |
| Functions/Methods| camelCase           | `loadModel()`        |
| Variables        | snake_case          | `input_tensor`       |
| Constants        | UPPER_SNAKE_CASE    | `MAX_BATCH_SIZE`     |
| Files            | snake_case          | `model_loader.cpp`   |
| Namespaces       | lowercase           | `anytrt`             |
| Template params  | PascalCase          | `TensorType`         |

### Includes and Headers
- Use `#pragma once` for header guards
- Order of includes: own header → std → third-party → project headers
- Separate groups with blank line

```cpp
// model_loader.h
#pragma once

#include <string>
#include <vector>

#include <NvInfer.h>
#include <opencv2/core.hpp>

#include "anytrt/common.h"
```

### Types and Aliases
- Prefer `using` over `typedef`
- Use `auto` for complex types, explicit for simple
- Use `size_t` for sizes/indices

```cpp
using TensorPtr = std::unique_ptr<nvinfer1::ICudaEngine>;
auto tensor = std::make_unique<nvinfer1::ICudaEngine>();
int count = 10;  // explicit for simple types
```

### Error Handling
- Use exceptions for recoverable errors
- Use `assert()` for debug-only invariant checks
- CUDA/TensorRT errors must be checked and propagated

```cpp
// CUDA error checking macro
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            throw std::runtime_error( \
                std::string("CUDA error: ") + cudaGetErrorString(err)); \
        } \
    } while(0)

// TensorRT logger
class TRTLogger : public nvinfer1::ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING)
            std::cerr << "[TRT] " << msg << std::endl;
    }
};
```

### Memory Management
- Use smart pointers (`std::unique_ptr`, `std::shared_ptr`)
- RAII for CUDA resources (streams, memory)
- Prefer `std::vector` over raw arrays

```cpp
class CudaStream {
public:
    CudaStream() { cudaStreamCreate(&stream_); }
    ~CudaStream() { cudaStreamDestroy(stream_); }
    operator cudaStream_t() const { return stream_; }
private:
    cudaStream_t stream_;
};
```

### OpenCV Usage
- Use `cv::Mat` for images, avoid raw pixel manipulation
- Always check image dimensions before processing
- Use `cv::cuda::GpuMat` for GPU-resident images

### JSON Handling
- Use `nlohmann::json` with `.get<T>()` for type-safe access
- Always validate JSON structure before accessing fields

```cpp
auto config = nlohmann::json::parse(config_file);
std::string model_path = config.at("model_path").get<std::string>();
int batch_size = config.value("batch_size", 1);  // with default
```

## Directory Structure (Expected)
```
AnyTRT/
├── src/           # Source files
├── include/       # Public headers
├── tests/         # Unit tests
├── examples/      # Usage examples
├── cmake/         # CMake modules
└── 3rdparty/      # Pre-built dependencies (do not modify)
```

## Testing Framework
- Use Google Test (add via CMake FetchContent or find_package)
- Test files: `test_<module>.cpp`
- One test class per unit, descriptive test names

```cpp
TEST(ModelLoaderTest, LoadsEngineFile) {
    TRTLogger logger;
    auto engine = loadEngine("test.engine", logger);
    ASSERT_NE(engine, nullptr);
}
```

## Git Commit Guidelines
- Use imperative mood: "Add feature" not "Added feature"
- Keep commits atomic and focused
- Reference issues in commit body if applicable
