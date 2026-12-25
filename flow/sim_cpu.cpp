// CPU driver of the solver: owns the buffers and runs the shared cell functions over the whole grid.

#include "sim.hpp"
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace flow {

// Rejects grids whose cells could not be addressed with an int.
int validatedCellCount(Grid g) {
    if (g.nx < 2 || g.ny < 2 || g.nz < 2 || g.nx > 2048 || g.ny > 2048 || g.nz > 2048 ||
        static_cast<int64_t>(g.nx) * g.ny * g.nz > std::numeric_limits<int>::max())
        throw std::invalid_argument("Invalid flow grid dimensions");
    return g.size();
}

// Rejects settings that are not finite or that would make a step unstable.
void validateParams(const Params& p) {
    if (!(p.dt > 0.f && p.dt <= .1f) || !std::isfinite(p.wind) || !std::isfinite(p.buoyancy) ||
        !std::isfinite(p.turbulence) || !std::isfinite(p.emission) || p.emission < 0.f || p.iterations < 1 ||
        p.iterations > 1024)
        throw std::invalid_argument("Invalid flow simulation parameters");
    for (const Jet& j : p.jets)
        if (!std::isfinite(j.vx) || !std::isfinite(j.vy) || !std::isfinite(j.vz) ||
            !(j.density >= 0.f && std::isfinite(j.density)) ||
            !(j.temperature >= 0.f && std::isfinite(j.temperature)))
            throw std::invalid_argument("Invalid flow source parameters");
}

// Copies the masks and precomputes everything that depends only on the geometry.
CpuSim::CpuSim(Grid g, const uint8_t* solid, const uint8_t* source, Params params)
    : grid_(g), params_(params) {
    int n = validatedCellCount(g);
    if (!solid || !source) throw std::invalid_argument("Missing flow geometry or source data");
    validateParams(params);
    solid_.assign(solid, solid + n);
    source_.assign(source, source + n);
    current_.resize(n);
    advected_.resize(n);
    rhs_.resize(n);
    pressure_.resize(n);
    scratch_.resize(n);
    invDiagonal_.resize(n);
    for (int z = 0; z < g.nz; ++z)
        for (int y = 0; y < g.ny; ++y)
            for (int x = 0; x < g.nx; ++x) {
                const int i = g.index(x, y, z);
                current_[i] = initialCell(g, i, solid_.data(), params);
                invDiagonal_[i] = detail::inverseDiagonal(g, i, x, y, z, solid_.data());
            }
}

// Advances the simulation by one step of params().dt.
void CpuSim::step(float time) {
    validateParams(params_);
    if (!std::isfinite(time)) throw std::invalid_argument("Invalid simulation time");
    const Grid g = grid_;
    const Params params = params_;
    const int plane = g.nx * g.ny;
    const uint8_t* solid = solid_.data();
    const uint8_t* src = source_.data();
    Cell* current = current_.data();
    Cell* adv = advected_.data();
    float* rhs = rhs_.data();
    const float* inv = invDiagonal_.data();
    float *p0 = pressure_.data(), *p1 = scratch_.data();

// Coordinate loops avoid per-cell integer division. Every stage synchronizes
// inside one team. The inverse pressure diagonal is static for this geometry.
#pragma omp parallel if (g.size() > 32768)
    {
#pragma omp for collapse(2) schedule(static)
        for (int z = 0; z < g.nz; ++z)
            for (int y = 0; y < g.ny; ++y) {
                for (int x = 0; x < g.nx; ++x) {
                    const int i = g.index(x, y, z);
                    adv[i] = detail::advectAt(g, i, x, y, z, solid, src, current, params, time);
                }
            }
#pragma omp for collapse(2) schedule(static)
        for (int z = 0; z < g.nz; ++z)
            for (int y = 0; y < g.ny; ++y) {
                for (int x = 0; x < g.nx; ++x) {
                    const int i = g.index(x, y, z);
                    rhs[i] = detail::divergenceAt(g, i, x, y, z, solid, adv, params.wind);
                }
            }

        // p is zero throughout solid cells. An interior stencil can therefore
        // read all six adjacent slots without branching around each obstacle.
        for (int iter = 0; iter < params.iterations; ++iter) {
            const float* old = (iter & 1) ? p1 : p0;
            float* dst = (iter & 1) ? p0 : p1;
#pragma omp for collapse(2) schedule(static)
            for (int z = 0; z < g.nz; ++z)
                for (int y = 0; y < g.ny; ++y) {
                    const int row = g.index(0, y, z);
                    if (y != 0 && y != g.ny - 1 && z != 0 && z != g.nz - 1) {
                        for (int x = 1; x < g.nx - 1; ++x) {
                            const int i = row + x;
                            const float sum = old[i - 1] + old[i + 1] + old[i - g.nx] + old[i + g.nx] +
                                              old[i - plane] + old[i + plane];
                            dst[i] = (sum - rhs[i]) * inv[i];
                        }
                        dst[row] = (detail::pressureSum(g, row, 0, y, z, old) - rhs[row]) * inv[row];
                        const int end = row + g.nx - 1;
                        dst[end] = (detail::pressureSum(g, end, g.nx - 1, y, z, old) - rhs[end]) * inv[end];
                    } else {
                        for (int x = 0; x < g.nx; ++x) {
                            const int i = row + x;
                            dst[i] = (detail::pressureSum(g, i, x, y, z, old) - rhs[i]) * inv[i];
                        }
                    }
                }
        }
        const float* pressure = (params.iterations & 1) ? p1 : p0;
#pragma omp for collapse(2) schedule(static)
        for (int z = 0; z < g.nz; ++z)
            for (int y = 0; y < g.ny; ++y) {
                for (int x = 0; x < g.nx; ++x) {
                    const int i = g.index(x, y, z);
                    current[i] = detail::projectAt(g, i, x, y, z, solid, adv, pressure);
                }
            }
    }
    if (params.iterations & 1) pressure_.swap(scratch_);
}
}  // namespace flow
