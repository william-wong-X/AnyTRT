#pragma once

#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "anytrt/stage.h"

namespace anytrt
{

class PreStageRegistry
{
public:
    using Factory = std::function<std::unique_ptr<IPreStage>()>;

    static PreStageRegistry& instance()
    {
        static PreStageRegistry reg;
        return reg;
    }

    void registerStage(const std::string& name, Factory factory)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        factories_[name] = std::move(factory);
    }

    std::unique_ptr<IPreStage> create(const std::string& name) const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = factories_.find(name);
        if (it != factories_.end())
            return it->second();
        return nullptr;
    }

    bool has(const std::string& name) const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return factories_.count(name) > 0;
    }

    std::vector<std::string> registeredNames() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        std::vector<std::string> names;
        for (auto& kv : factories_)
            names.push_back(kv.first);
        return names;
    }

private:
    PreStageRegistry() = default;
    mutable std::mutex mutex_;
    std::unordered_map<std::string, Factory> factories_;
};

class PostStageRegistry
{
public:
    using Factory = std::function<std::unique_ptr<IPostStage>()>;

    static PostStageRegistry& instance()
    {
        static PostStageRegistry reg;
        return reg;
    }

    void registerStage(const std::string& name, Factory factory)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        factories_[name] = std::move(factory);
    }

    std::unique_ptr<IPostStage> create(const std::string& name) const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = factories_.find(name);
        if (it != factories_.end())
            return it->second();
        return nullptr;
    }

    bool has(const std::string& name) const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return factories_.count(name) > 0;
    }

    std::vector<std::string> registeredNames() const
    {
        std::lock_guard<std::mutex> lock(mutex_);
        std::vector<std::string> names;
        for (auto& kv : factories_)
            names.push_back(kv.first);
        return names;
    }

private:
    PostStageRegistry() = default;
    mutable std::mutex mutex_;
    std::unordered_map<std::string, Factory> factories_;
};

} // namespace anytrt
