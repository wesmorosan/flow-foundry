// Device-only translation unit. These unmangled names are the Driver API entry points.
#include "sim.hpp"
#include "render.hpp"

using flow::Cell;
using flow::Grid;
using flow::Params;
using flowrender::Camera;
using flowrender::RenderGrid;
using flowrender::Vec3;

namespace {
__device__ int threadIndex() { return static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); }
}  // namespace

// Simulation kernels. Each thread handles one cell through the shared functions in sim.hpp.
extern "C" __global__ void flowInitialize(Grid g, const uint8_t* solid, Params p, Cell* state,
                                          float* invDiagonal) {
    const int i = threadIndex();
    if (i < g.size()) {
        state[i] = flow::initialCell(g, i, solid, p);
        invDiagonal[i] =
            flow::detail::inverseDiagonal(g, i, i % g.nx, (i / g.nx) % g.ny, i / (g.nx * g.ny), solid);
    }
}

extern "C" __global__ void flowAdvect(Grid g, const uint8_t* solid, const uint8_t* source, const Cell* state,
                                      Params p, float time, Cell* advected) {
    const int i = threadIndex();
    if (i < g.size()) advected[i] = flow::advectCell(g, i, solid, source, state, p, time);
}

extern "C" __global__ void flowDivergence(Grid g, const uint8_t* solid, const Cell* advected, float wind,
                                          float* rhs) {
    const int i = threadIndex();
    if (i < g.size()) rhs[i] = flow::divergenceCell(g, i, solid, advected, wind);
}

extern "C" __global__ void flowJacobi(Grid g, const float* invDiagonal, const float* rhs,
                                      const float* pressure, float* next) {
    const int i = threadIndex();
    if (i < g.size()) {
        const float sum =
            flow::detail::pressureSum(g, i, i % g.nx, (i / g.nx) % g.ny, i / (g.nx * g.ny), pressure);
        next[i] = (sum - rhs[i]) * invDiagonal[i];
    }
}

extern "C" __global__ void flowProject(Grid g, const uint8_t* solid, const Cell* advected,
                                       const float* pressure, Cell* state) {
    const int i = threadIndex();
    if (i < g.size()) state[i] = flow::projectCell(g, i, solid, advected, pressure);
}

// Rendering kernels: two tables with one value per brick, then one thread per pixel.
extern "C" __global__ void flowBrickBounds(RenderGrid g, int bx, int by, int count, float* bounds) {
    const int i = threadIndex();
    if (i < count) bounds[i] = flowrender::computeBrickMax(g, i % bx, (i / bx) % by, i / (bx * by));
}

extern "C" __global__ void flowSunCache(RenderGrid g, int bx, int by, int count, Vec3 sun, float* lighting) {
    const int i = threadIndex();
    if (i < count) lighting[i] = flowrender::computeSun(g, i % bx, (i / bx) % by, i / (bx * by), sun);
}

extern "C" __global__ void flowTrace(RenderGrid g, Camera camera, int width, int height, uint8_t* rgb) {
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x < width && y < height)
        flowrender::renderPixel(g, camera, x, y, width, height,
                                rgb + 3ULL * (x + static_cast<unsigned long long>(y) * width));
}
