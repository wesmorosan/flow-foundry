// CPU backend of the renderer: runs the shared pixel function on all processor cores.

#include "render.hpp"
#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>

namespace flowrender {
namespace {
// Standard threads instead of OpenMP: MSVC 2022 crashes when it outlines OpenMP loops around the inlined ray
// tracer.
template <class Body>
void parallelFor(int count, int grain, const Body& body) {
    std::atomic<int> next{0};
    auto work = [&] {
        for (int first; (first = next.fetch_add(grain)) < count;)
            for (int i = first; i < std::min(count, first + grain); i++) body(i);
    };
    std::vector<std::thread> pool;
    for (unsigned n = std::max(1u, std::thread::hardware_concurrency()); n > 1; n--) pool.emplace_back(work);
    work();
    for (auto& t : pool) t.join();
}
}  // namespace

// Recomputes the density bound and the sunlight of every brick.
void buildCache(RenderGrid& grid, RenderCache& cache, Vec3 sun) {
    const int nx = bricks(grid.nx), ny = bricks(grid.ny), nz = bricks(grid.nz);
    const int count = nx * ny * nz;
    cache.maxDensity.resize(count);
    cache.sunlight.resize(count);
    grid.brickMax = cache.maxDensity.data();
    grid.sunCache = cache.sunlight.data();
    sun = unit(sun);
    parallelFor(count, 64, [&](int i) {
        cache.maxDensity[i] = computeBrickMax(grid, i % nx, (i / nx) % ny, i / (nx * ny));
    });
    parallelFor(count, 64, [&](int i) {
        cache.sunlight[i] = computeSun(grid, i % nx, (i / nx) % ny, i / (nx * ny), sun);
    });
}

// Renders the image in groups of rows.
void renderCPU(const RenderGrid& grid, const Camera& camera, int width, int height, uint8_t* rgb) {
    Camera cam = camera;
    cam.sun = unit(cam.sun);
    const CameraFrame frame = cameraFrame(cam);
    const float aspect = float(width) / height;
    parallelFor(height, 4, [&](int y) {
        const float sy = 1 - 2 * (y + .5f) / height;
        for (int x = 0; x < width; x++) {
            Vec3 c = tracePixel(grid, cam, frame, 2 * (x + .5f) / width - 1, sy, aspect) * cam.exposure;
            uint8_t* pixel = rgb + 3 * (y * width + x);
            pixel[0] = display(c.x);
            pixel[1] = display(c.y);
            pixel[2] = display(c.z);
        }
    });
}
}  // namespace flowrender
