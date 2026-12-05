#pragma once

#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <opencv2/core/cuda.hpp>

#include "anytrt/stage.h"

namespace anytrt
{

// True when the process has both a CUDA runtime device and an OpenCV build
// with CUDA support (cv::cuda::GpuMat allocations and cv::cuda::* ops usable).
inline bool gpuAvailable()
{
    return cv::cuda::getCudaEnabledDeviceCount() > 0;
}

// Registry keyed by (stage name, Device). Each stage name may register a CPU
// and/or a GPU implementation; resolution happens once at engine load time.
//
// Chain-segment rule (enforced via DataForm): implementations of the same
// stage name may declare different forms (e.g. GPU 'upload' is
// CpuMatBatch->GpuMatBatch while CPU 'upload' is HostBlob->DeviceBlob), so
// mixed-device chains are rejected by Pipeline::validate instead of silently
// inserting hidden transfers.
class PreStageRegistry
{
public:
    using Factory = std::function<std::unique_ptr<IPreStage>()>;
    struct Entry
    {
        Device device;
        Factory factory;
    };

    static PreStageRegistry& instance()
    {
        static PreStageRegistry reg;
        return reg;
    }

    void registerStage(const std::string& name, Device device, Factory factory)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        entries_[name].push_back(Entry{device, std::move(factory)});
    }

    // Legacy overload: registers as a GPU implementation.
    void registerStage(const std::string& name, Factory factory)
    {
        registerStage(name, Device::kGPU, std::move(factory));
    }

    std::unique_ptr<IPreStage> create(const std::string& name, Device device) const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = entries_.find(name);
        if (it == entries_.end())
            return nullptr;
        for (auto& entry : it->second)
        {
            if (entry.device == device)
            {
                auto stage = entry.factory();
                if (stage) stage->setName(name);
                return stage;
            }
        }
        return nullptr;
    }

    // Auto resolution: prefer GPU when available, fall back to CPU.
    std::unique_ptr<IPreStage> create(const std::string& name) const
    {
        Device preferred = gpuAvailable() ? Device::kGPU : Device::kCPU;
        auto stage = create(name, preferred);
        if (!stage)
        {
            Device other = preferred == Device::kGPU ? Device::kCPU : Device::kGPU;
            stage = create(name, other);
        }
        return stage;
    }

    bool has(const std::string& name) const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return entries_.count(name) > 0;
    }

    bool has(const std::string& name, Device device) const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = entries_.find(name);
        if (it == entries_.end()) return false;
        for (auto& entry : it->second)
        {
            if (entry.device == device) return true;
        }
        return false;
    }

    std::vector<std::string> registeredNames() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        std::vector<std::string> names;
        for (auto& kv : entries_)
            names.push_back(kv.first);
        return names;
    }

private:
    PreStageRegistry() = default;
    mutable std::mutex mutex_;
    std::unordered_map<std::string, std::vector<Entry>> entries_;
};

// Registers every built-in stage (CPU and GPU variants). Idempotent. Called
// automatically by TensorRTEngine::load; also safe to call directly from
// tools/tests. Custom stages keep registering via their own static
// initializers (see AGENTS.md) or by calling their registry directly.
void registerAllStages();

class PostStageRegistry
{
public:
    using Factory = std::function<std::unique_ptr<IPostStage>()>;
    struct Entry
    {
        Device device;
        Factory factory;
    };

    static PostStageRegistry& instance()
    {
        static PostStageRegistry reg;
        return reg;
    }

    void registerStage(const std::string& name, Device device, Factory factory)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        entries_[name].push_back(Entry{device, std::move(factory)});
    }

    void registerStage(const std::string& name, Factory factory)
    {
        registerStage(name, Device::kCPU, std::move(factory));
    }

    std::unique_ptr<IPostStage> create(const std::string& name, Device device) const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = entries_.find(name);
        if (it == entries_.end())
            return nullptr;
        for (auto& entry : it->second)
        {
            if (entry.device == device)
            {
                auto stage = entry.factory();
                if (stage) stage->setName(name);
                return stage;
            }
        }
        return nullptr;
    }

    std::unique_ptr<IPostStage> create(const std::string& name) const
    {
        Device preferred = gpuAvailable() ? Device::kGPU : Device::kCPU;
        auto stage = create(name, preferred);
        if (!stage)
        {
            Device other = preferred == Device::kGPU ? Device::kCPU : Device::kGPU;
            stage = create(name, other);
        }
        return stage;
    }

    bool has(const std::string& name) const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return entries_.count(name) > 0;
    }

    bool has(const std::string& name, Device device) const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = entries_.find(name);
        if (it == entries_.end()) return false;
        for (auto& entry : it->second)
        {
            if (entry.device == device) return true;
        }
        return false;
    }

    std::vector<std::string> registeredNames() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        std::vector<std::string> names;
        for (auto& kv : entries_)
            names.push_back(kv.first);
        return names;
    }

private:
    PostStageRegistry() = default;
    mutable std::mutex mutex_;
    std::unordered_map<std::string, std::vector<Entry>> entries_;
};

} // namespace anytrt
