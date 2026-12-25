// Stands in for the CUDA backend in builds without it. Every call reports why the GPU is missing.

#include "gpu.hpp"
#include <stdexcept>

namespace flow {
namespace {
constexpr const char* unavailable = "This build has no CUDA backend. Reconfigure with -DFLOW_ENABLE_CUDA=ON.";
[[noreturn]] void fail() { throw std::runtime_error(unavailable); }
}  // namespace

bool cudaAvailable(std::string* reason) {
    if (reason) *reason = unavailable;
    return false;
}

struct GpuEngine::Impl {};
GpuEngine::GpuEngine(const Scene&, const Params&) { fail(); }
GpuEngine::~GpuEngine() = default;
GpuEngine::GpuEngine(GpuEngine&&) noexcept = default;
GpuEngine& GpuEngine::operator=(GpuEngine&&) noexcept = default;
void GpuEngine::setParams(const Params&) { fail(); }
void GpuEngine::step(float) { fail(); }
void GpuEngine::synchronize() const { fail(); }
std::vector<std::uint8_t> GpuEngine::render(const flowrender::Camera&, int, int) { fail(); }
std::vector<Cell> GpuEngine::readState() const { fail(); }
const std::string& GpuEngine::deviceName() const { fail(); }
int GpuEngine::stepCount() const { fail(); }
}  // namespace flow
