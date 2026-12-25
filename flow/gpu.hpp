#pragma once
// Public interface of the CUDA backend. It exposes no CUDA types, so a build without CUDA can use a stub.

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "sim.hpp"

namespace flowrender {
struct Camera;
}

namespace flow {

struct Scene;

// Checks both the runtime device and the presence of a compatible kernel image.
// The CPU-only build implements the same query and returns its build status.
bool cudaAvailable(std::string* reason = nullptr);

// Runs the simulation and the renderer on an NVIDIA device. Failures are thrown as exceptions.
class GpuEngine {
public:
    GpuEngine(const Scene& scene, const Params& params);
    ~GpuEngine();
    GpuEngine(const GpuEngine&) = delete;
    GpuEngine& operator=(const GpuEngine&) = delete;
    GpuEngine(GpuEngine&&) noexcept;
    GpuEngine& operator=(GpuEngine&&) noexcept;

    void setParams(const Params& params);
    void step(float time);
    // step() enqueues a complete timestep in one stream. Use synchronize() at
    // timing boundaries. render() and readState() also wait for their own results.
    void synchronize() const;
    std::vector<std::uint8_t> render(const flowrender::Camera& camera, int width, int height);
    std::vector<Cell> readState() const;
    const std::string& deviceName() const;
    int stepCount() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace flow
