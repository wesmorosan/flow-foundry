// The same Driver API launcher consumes the same embedded CUDA module on Windows and Linux.
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#include <cuda.h>
#include "gpu.hpp"
#include "render.hpp"
#include "scene.hpp"

#include <array>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace flow {
namespace detail {
extern const unsigned long long deviceImage[];
}
namespace {

// These structures are passed to the kernels as raw bytes.
static_assert(sizeof(void*) == sizeof(CUdeviceptr), "The CUDA renderer requires a 64-bit executable.");
static_assert(std::is_trivially_copyable_v<Params> && std::is_trivially_copyable_v<Cell>);
static_assert(std::is_trivially_copyable_v<flowrender::RenderGrid> &&
              std::is_trivially_copyable_v<flowrender::Camera>);

// Loads the CUDA driver at run time. The program therefore also starts on computers without an NVIDIA card.
class DriverLibrary {
public:
    DriverLibrary() {
#if defined(_WIN32)
        handle_ = LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
#else
        handle_ = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
#endif
        if (!handle_) throw std::runtime_error("NVIDIA CUDA driver library was not found");
    }
    DriverLibrary(const DriverLibrary&) = delete;
    DriverLibrary& operator=(const DriverLibrary&) = delete;
    ~DriverLibrary() {
#if defined(_WIN32)
        FreeLibrary(handle_);
#else
        dlclose(handle_);
#endif
    }
    template <class T>
    T symbol(const char* name) const {
#if defined(_WIN32)
        auto address = GetProcAddress(handle_, name);
#else
        auto address = dlsym(handle_, name);
#endif
        if (!address) throw std::runtime_error(std::string("CUDA driver is missing ") + name);
        return reinterpret_cast<T>(address);
    }

private:
#if defined(_WIN32)
    HMODULE handle_ = nullptr;
#else
    void* handle_ = nullptr;
#endif
};

// Let cuda.h resolve versioned ABI symbols (for example cuMemAlloc_v2).
#define FLOW_STRINGIFY_IMPL(x) #x
#define FLOW_STRINGIFY(x) FLOW_STRINGIFY_IMPL(x)
// clang-format off
#define FLOW_DRIVER_ENTRYPOINTS(X) \
    X(cuInit) X(cuGetErrorName) X(cuGetErrorString) X(cuDeviceGetCount) \
    X(cuDeviceGet) X(cuDeviceGetName) X(cuDevicePrimaryCtxRetain) X(cuDevicePrimaryCtxRelease) \
    X(cuCtxPushCurrent) X(cuCtxPopCurrent) X(cuModuleLoadData) X(cuModuleUnload) \
    X(cuModuleGetFunction) X(cuStreamCreate) X(cuStreamSynchronize) X(cuStreamDestroy) \
    X(cuMemAlloc) X(cuMemFree) X(cuMemcpyHtoD) X(cuMemcpyDtoH) \
    X(cuMemsetD32) X(cuLaunchKernel)
// clang-format on

// Driver API entry points, resolved once for the whole process.
struct Driver {
    DriverLibrary library;
#define FLOW_ENTRY(name) decltype(&name) name##Fn = library.symbol<decltype(&name)>(FLOW_STRINGIFY(name));
    FLOW_DRIVER_ENTRYPOINTS(FLOW_ENTRY)
#undef FLOW_ENTRY

    Driver() { check(cuInitFn(0), "initializing CUDA"); }
    static Driver& get() {
        static Driver driver;
        return driver;
    }
    void check(CUresult result, const char* operation) const {
        if (result == CUDA_SUCCESS) return;
        const char* name = nullptr;
        const char* description = nullptr;
        cuGetErrorNameFn(result, &name);
        cuGetErrorStringFn(result, &description);
        throw std::runtime_error(std::string(operation) + ": " + (name ? name : "CUDA error") + " (" +
                                 (description ? description : "unknown") + ")");
    }
};
#undef FLOW_DRIVER_ENTRYPOINTS
#undef FLOW_STRINGIFY
#undef FLOW_STRINGIFY_IMPL

// Makes a CUDA context current for the lifetime of the object.
class CurrentContext {
public:
    CurrentContext(Driver& driver, CUcontext context) : api_(driver) {
        api_.check(api_.cuCtxPushCurrentFn(context), "activating CUDA context");
    }
    CurrentContext(const CurrentContext&) = delete;
    CurrentContext& operator=(const CurrentContext&) = delete;
    ~CurrentContext() {
        CUcontext old{};
        api_.cuCtxPopCurrentFn(&old);
    }

private:
    Driver& api_;
};

// Device buffers owned by a session.
enum BufferId : unsigned {
    Solid,
    Source,
    Palette,
    State,
    Advected,
    Rhs,
    InverseDiagonal,
    Pressure0,
    Pressure1,
    BrickBounds,
    Sunlight,
    Image,
    BufferCount
};

// Device, context, module, stream and buffers of one engine. Releases everything it owns.
class Session {
public:
    Driver& api = Driver::get();
    CUcontext context{};
    CUstream stream{};
    std::string name;

    Session() {
        int count = 0;
        api.check(api.cuDeviceGetCountFn(&count), "enumerating CUDA devices");
        std::string last = "No CUDA device is visible";
        for (int ordinal = 0; ordinal < count; ++ordinal) {
            try {
                api.check(api.cuDeviceGetFn(&device_, ordinal), "selecting CUDA device");
                api.check(api.cuDevicePrimaryCtxRetainFn(&context, device_), "retaining CUDA context");
                CurrentContext current(api, context);
                api.check(api.cuModuleLoadDataFn(&module_, detail::deviceImage),
                          "loading Flow's CUDA kernels");
                api.check(api.cuStreamCreateFn(&stream, CU_STREAM_NON_BLOCKING),
                          "creating simulation stream");
                char model[256]{};
                api.check(api.cuDeviceGetNameFn(model, sizeof(model), device_), "reading CUDA device name");
                name = model;
                return;
            } catch (const std::exception& e) {
                last = e.what();
                release();
            }
        }
        throw std::runtime_error(last);
    }
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    ~Session() { release(); }

    CUfunction kernel(const char* name) const {
        CUfunction f{};
        api.check(api.cuModuleGetFunctionFn(&f, module_, name), name);
        return f;
    }
    CUdeviceptr operator[](BufferId id) const { return addresses_[id]; }
    void reserve(BufferId id, std::size_t bytes) {
        if (bytes <= capacities_[id]) return;
        CUdeviceptr replacement{};
        api.check(api.cuMemAllocFn(&replacement, bytes), "allocating device memory");
        auto previous = std::exchange(addresses_[id], replacement);
        capacities_[id] = bytes;
        if (previous) api.check(api.cuMemFreeFn(previous), "releasing old device buffer");
    }
    void upload(BufferId id, const void* src, std::size_t bytes) {
        reserve(id, bytes);
        api.check(api.cuMemcpyHtoDFn((*this)[id], src, bytes), "uploading scene data");
    }
    void wait() const { api.check(api.cuStreamSynchronizeFn(stream), "finishing CUDA work"); }

    template <class... A>
    void launch(CUfunction kernel, unsigned gx, unsigned gy, unsigned bx, unsigned by, A... args) const {
        void* parameters[]{static_cast<void*>(&args)...};
        api.check(api.cuLaunchKernelFn(kernel, gx, gy, 1, bx, by, 1, 0, stream, parameters, nullptr),
                  "launching a Flow kernel");
    }

private:
    CUdevice device_{};
    CUmodule module_{};
    std::array<CUdeviceptr, BufferCount> addresses_{};
    std::array<std::size_t, BufferCount> capacities_{};

    void release() noexcept {
        if (!context) return;
        if (api.cuCtxPushCurrentFn(context) == CUDA_SUCCESS) {
            if (stream) api.cuStreamSynchronizeFn(stream);
            for (auto ptr : addresses_)
                if (ptr) api.cuMemFreeFn(ptr);
            if (stream) api.cuStreamDestroyFn(stream);
            if (module_) api.cuModuleUnloadFn(module_);
            CUcontext old{};
            api.cuCtxPopCurrentFn(&old);
        }
        api.cuDevicePrimaryCtxReleaseFn(device_);
        addresses_.fill(0);
        capacities_.fill(0);
        module_ = nullptr;
        stream = nullptr;
        context = nullptr;
    }
};

// Number of blocks needed to cover count items.
int groups(int count, int width) {
    return 1 + (count - 1) / width;
}

// Multiplies the dimensions and rejects totals that do not fit into an int.
int checkedGridCount(int x, int y, int z) {
    // All shared field functions address cells using int indices.
    if (x <= 0 || y <= 0 || z <= 0 || x > INT_MAX / y || x * y > (INT_MAX - 255) / z)
        throw std::invalid_argument("Invalid Flow grid dimensions");
    return x * y * z;
}

template <class T>
const T* onDevice(CUdeviceptr address) {
    return reinterpret_cast<const T*>(static_cast<std::uintptr_t>(address));
}
}  // namespace

// Returns whether the simulation can run here, and why not, or the name of the device.
bool cudaAvailable(std::string* reason) {
    try {
        Session probe;  // Loading the real fatbinary also tests architecture/driver compatibility.
        if (reason) *reason = probe.name;
        return true;
    } catch (const std::exception& e) {
        if (reason) *reason = e.what();
        return false;
    }
}

// Everything that depends on CUDA, kept out of the public header.
struct GpuEngine::Impl {
    Session dev;
    Grid grid;
    Params params;
    int cells, bricksX, bricksY, brickCount;
    int steps = 0;
    bool boundsDirty = true, sunlightDirty = true;
    flowrender::Vec3 sun{};
    BufferId pressure = Pressure0, nextPressure = Pressure1;
    CUfunction advect{}, divergence{}, jacobi{}, project{}, bounds{}, lighting{}, trace{};

    Impl(const Scene& scene, const Params& p)
        : grid{scene.nx, scene.ny, scene.nz},
          params(p),
          cells(validatedCellCount(grid)),
          bricksX(groups(grid.nx, flowrender::kBrickSize)),
          bricksY(groups(grid.ny, flowrender::kBrickSize)),
          brickCount(bricksX * bricksY * groups(grid.nz, flowrender::kBrickSize)) {
        validateParams(params);
        if (scene.solid.size() != static_cast<std::size_t>(cells) ||
            scene.source.size() != scene.solid.size())
            throw std::invalid_argument("Scene mask sizes differ from the Flow grid");
        CurrentContext current(dev.api, dev.context);
        CUfunction initialize = dev.kernel("flowInitialize");
        advect = dev.kernel("flowAdvect");
        divergence = dev.kernel("flowDivergence");
        jacobi = dev.kernel("flowJacobi");
        project = dev.kernel("flowProject");
        bounds = dev.kernel("flowBrickBounds");
        lighting = dev.kernel("flowSunCache");
        trace = dev.kernel("flowTrace");

        dev.upload(Solid, scene.solid.data(), scene.solid.size());
        dev.upload(Source, scene.source.data(), scene.source.size());
        static_assert(sizeof(scene.colors) == 256 * 4);
        dev.upload(Palette, scene.colors.data(), sizeof(scene.colors));
        dev.reserve(State, cells * sizeof(Cell));
        dev.reserve(Advected, cells * sizeof(Cell));
        for (auto slot : {Rhs, InverseDiagonal, Pressure0, Pressure1})
            dev.reserve(slot, cells * sizeof(float));
        for (auto slot : {BrickBounds, Sunlight}) dev.reserve(slot, brickCount * sizeof(float));
        // A warm start reads the last pressure solution. Both ping-pong buffers begin at zero.
        for (auto slot : {Pressure0, Pressure1})
            dev.api.check(dev.api.cuMemsetD32Fn(dev[slot], 0, cells), "clearing pressure");
        // Copies/clears above use the default stream; subsequent work uses the private stream.
        dev.api.check(dev.api.cuStreamSynchronizeFn(nullptr), "finishing initial uploads");
        dev.launch(initialize, groups(cells, 256), 1, 256, 1, grid, dev[Solid], params, dev[State],
                   dev[InverseDiagonal]);
        dev.wait();
    }

    void advance(float time) {
        if (!std::isfinite(time)) throw std::invalid_argument("Invalid simulation time");
        CurrentContext current(dev.api, dev.context);
        int blocks = groups(cells, 256);
        dev.launch(advect, blocks, 1, 256, 1, grid, dev[Solid], dev[Source], dev[State], params, time,
                   dev[Advected]);
        dev.launch(divergence, blocks, 1, 256, 1, grid, dev[Solid], dev[Advected], params.wind, dev[Rhs]);
        for (int iteration = 0; iteration < params.iterations; ++iteration) {
            dev.launch(jacobi, blocks, 1, 256, 1, grid, dev[InverseDiagonal], dev[Rhs], dev[pressure],
                       dev[nextPressure]);
            std::swap(pressure, nextPressure);
        }
        dev.launch(project, blocks, 1, 256, 1, grid, dev[Solid], dev[Advected], dev[pressure], dev[State]);
        ++steps;
        boundsDirty = sunlightDirty = true;
    }

    std::vector<uint8_t> draw(flowrender::Camera camera, int width, int height) {
        int pixelCount = checkedGridCount(width, height, 1);
        std::vector<uint8_t> output(static_cast<std::size_t>(pixelCount) * 3);
        CurrentContext current(dev.api, dev.context);
        dev.reserve(Image, output.size());
        flowrender::RenderGrid volume{grid.nx,
                                      grid.ny,
                                      grid.nz,
                                      onDevice<uint8_t>(dev[Solid]),
                                      onDevice<uint8_t>(dev[Palette]),
                                      onDevice<Cell>(dev[State]),
                                      onDevice<float>(dev[BrickBounds]),
                                      onDevice<float>(dev[Sunlight])};
        camera.sun = flowrender::unit(camera.sun);
        if (boundsDirty) {
            dev.launch(bounds, groups(brickCount, 128), 1, 128, 1, volume, bricksX, bricksY, brickCount,
                       dev[BrickBounds]);
            boundsDirty = false;
        }
        if (sunlightDirty || camera.sun.x != sun.x || camera.sun.y != sun.y || camera.sun.z != sun.z) {
            dev.launch(lighting, groups(brickCount, 128), 1, 128, 1, volume, bricksX, bricksY, brickCount,
                       camera.sun, dev[Sunlight]);
            sun = camera.sun;
            sunlightDirty = false;
        }
        dev.launch(trace, groups(width, 16), groups(height, 8), 16, 8, volume, camera, width, height,
                   dev[Image]);
        dev.wait();
        dev.api.check(dev.api.cuMemcpyDtoHFn(output.data(), dev[Image], output.size()),
                      "reading rendered pixels");
        return output;
    }
};

GpuEngine::GpuEngine(const Scene& scene, const Params& p) : impl_(std::make_unique<Impl>(scene, p)) {}
GpuEngine::~GpuEngine() = default;
GpuEngine::GpuEngine(GpuEngine&&) noexcept = default;
GpuEngine& GpuEngine::operator=(GpuEngine&&) noexcept = default;
void GpuEngine::setParams(const Params& p) {
    validateParams(p);
    impl_->params = p;
}
void GpuEngine::step(float time) {
    impl_->advance(time);
}
void GpuEngine::synchronize() const {
    CurrentContext current(impl_->dev.api, impl_->dev.context);
    impl_->dev.wait();
}
std::vector<uint8_t> GpuEngine::render(const flowrender::Camera& c, int w, int h) {
    return impl_->draw(c, w, h);
}
std::vector<Cell> GpuEngine::readState() const {
    const auto& dev = impl_->dev;
    CurrentContext current(dev.api, dev.context);
    dev.wait();
    std::vector<Cell> state(impl_->cells);
    dev.api.check(dev.api.cuMemcpyDtoHFn(state.data(), dev[State], state.size() * sizeof(Cell)),
                  "reading fluid state");
    return state;
}
const std::string& GpuEngine::deviceName() const {
    return impl_->dev.name;
}
int GpuEngine::stepCount() const {
    return impl_->steps;
}
}  // namespace flow
