#pragma once
// The numerical core of the fluid solver, written once and compiled for both the CPU and CUDA.
//
// One step runs advectCell, divergenceCell, a fixed number of jacobiCell sweeps and projectCell. Every function
// computes a single cell from read-only input, so the callers are free to choose the order and the hardware.

#include <cmath>
#include <cstdint>
#include <vector>

#if defined(__CUDACC__)
#define FLOW_HD __host__ __device__ inline
#else
#define FLOW_HD inline
#endif

namespace flow {

// Grid dimensions, with x as the fastest axis in memory.
struct Grid {
    int nx, ny, nz;
    FLOW_HD int size() const { return nx * ny * nz; }
    FLOW_HD int index(int x, int y, int z) const { return (z * ny + y) * nx + x; }
};

// Each velocity component lives on the positive face of its cell (MAC layout).
// Smoke density and temperature live at cell centers. Distances are in voxels.
struct Cell {
    float u, v, w, density, temperature;
};

// Target velocity, smoke density and temperature of one injector.
struct Jet {
    float vx, vy, vz, density, temperature;
};

// Simulation settings. Velocities are in voxels per second.
struct Params {
    float dt = .025f;
    float wind = 13.f;
    float buoyancy = 19.f;
    float turbulence = 6.f;
    float emission = 1.f;
    int iterations = 18;
    Jet jets[3] = {{8, 0, 27, 1.05f, 1.20f}, {21, 0, 14, .95f, 1.05f}, {8, 0, 25, 1.05f, 1.20f}};
};

// Clamps x to [lo, hi].
FLOW_HD float bound(float x, float lo, float hi) { return fminf(hi, fmaxf(lo, x)); }

// State at time zero: clear, cool air that already moves with the wind.
FLOW_HD Cell initialCell(Grid g, int i, const uint8_t* solid, Params p) {
    Cell a{};
    if (!solid[i] && (i % g.nx == g.nx - 1 || !solid[i + 1])) a.u = p.wind;
    return a;
}

namespace detail {

// Tests the voxel nearest to a position given in cell-center coordinates.
FLOW_HD bool isSolid(Grid g, const uint8_t* solid, float x, float y, float z) {
    const int ix = static_cast<int>(floorf(x + .5f));
    const int iy = static_cast<int>(floorf(y + .5f));
    const int iz = static_cast<int>(floorf(z + .5f));
    return ix >= 0 && iy >= 0 && iz >= 0 && ix < g.nx && iy < g.ny && iz < g.nz &&
           solid[g.index(ix, iy, iz)] != 0;
}

// Separable Hermite reconstruction. Minmod endpoint slopes keep every 1D
// interpolant between its two bracketing samples, including extrema.
struct Scalars {
    float d, t;
};

// Smaller of two slopes, or zero when their signs differ.
FLOW_HD float minmod(float x, float y) {
    return x * y <= 0.f ? 0.f : copysignf(fminf(fabsf(x), fabsf(y)), x);
}

// Limited cubic interpolation between b and c.
FLOW_HD float cubic(float a, float b, float c, float d, float t) {
    const float h = c - b, m0 = minmod(b - a, h), m1 = minmod(h, d - c);
    return bound(b + t * (m0 + t * (3.f * h - 2.f * m0 - m1 + t * (m0 + m1 - 2.f * h))), fminf(b, c),
                 fmaxf(b, c));
}

// Interpolates density and temperature together.
FLOW_HD Scalars cubicScalars(const Scalars* s, float t) {
    return {cubic(s[0].d, s[1].d, s[2].d, s[3].d, t), cubic(s[0].t, s[1].t, s[2].t, s[3].t, t)};
}

// Replaces the linear density and temperature with the cubic result where all 64 samples are fluid.
FLOW_HD void sharpenScalars(Grid g, int base, int ax, int ay, int az, float fx, float fy, float fz,
                            const uint8_t* solid, const Cell* prev, Cell& a) {
    if (ax < 1 || ay < 1 || az < 1 || ax + 2 >= g.nx || ay + 2 >= g.ny || az + 2 >= g.nz) return;
    if (a.density < .001f && a.temperature < .001f) return;
    const int plane = g.nx * g.ny;
    Scalars lineZ[4];
    for (int z = 0; z < 4; ++z) {
        Scalars lineY[4];
        for (int y = 0; y < 4; ++y) {
            const int row = base + (y - 1) * g.nx + (z - 1) * plane;
            Scalars lineX[4];
            for (int x = 0; x < 4; ++x) {
                const int pos = row + x - 1;
                if (solid[pos]) return;  // Stay with wall-aware linear interpolation.
                lineX[x] = {prev[pos].density, prev[pos].temperature};
            }
            lineY[y] = cubicScalars(lineX, fx);
        }
        lineZ[z] = cubicScalars(lineY, fy);
    }
    const Scalars v = cubicScalars(lineZ, fz);
    a.density = v.d;
    a.temperature = v.t;
}

struct Curl {
    float x, y, z;
};

// Vorticity at one cell.
FLOW_HD Curl curlAt(const Cell* a, int i, int row, int plane) {
    // MAC circulations on the three edges adjacent to a common cell.
    // Forward differences keep both terms of each component collocated.
    return {(a[i + row].w - a[i].w) - (a[i + plane].v - a[i].v),
            (a[i + plane].u - a[i].u) - (a[i + 1].w - a[i].w),
            (a[i + 1].v - a[i].v) - (a[i + row].u - a[i].u)};
}

// Length of the vorticity vector.
FLOW_HD float curlMagnitude(const Cell* a, int i, int row, int plane) {
    const Curl q = curlAt(a, i, row, plane);
    return sqrtf(q.x * q.x + q.y * q.y + q.z * q.z);
}

// Vorticity confinement (Fedkiw et al. 2001), with a limit on the added acceleration.
FLOW_HD void confine(Cell& a, const Cell* prev, Grid g, int i, int x, int y, int z, Params p) {
    if (x < 1 || y < 1 || z < 1 || x + 2 >= g.nx || y + 2 >= g.ny || z + 2 >= g.nz) return;
    const int row = g.nx, plane = row * g.ny;
    const Curl omega = curlAt(prev, i, row, plane);
    float gx = curlMagnitude(prev, i + 1, row, plane) - curlMagnitude(prev, i - 1, row, plane);
    float gy = curlMagnitude(prev, i + row, row, plane) - curlMagnitude(prev, i - row, row, plane);
    float gz = curlMagnitude(prev, i + plane, row, plane) - curlMagnitude(prev, i - plane, row, plane);
    const float norm2 = gx * gx + gy * gy + gz * gz;
    if (norm2 < 1.e-7f) return;
    const float inv = 1.f / sqrtf(norm2);
    // N cross omega returns energy to rolling fronts lost to interpolation.
    // Limit acceleration in the immediate high-shear sheath at a nozzle.
    const float scale = p.dt * p.turbulence * .78f * inv;
    const float cap = 52.f * p.dt;
    a.u += bound((gy * omega.z - gz * omega.y) * scale, -cap, cap);
    a.v += bound((gz * omega.x - gx * omega.z) * scale, -cap, cap);
    a.w += bound((gx * omega.y - gy * omega.x) * scale, -cap, cap);
}

// A first-order backtrace translates all five lattices by the cell's averaged
// advecting velocity. The three stored positive-face families retain their
// staggered placement. Scalars receive a bounded cubic reconstruction in free fluid.
FLOW_HD Cell advectAt(Grid g, int i, int x, int y, int z, const uint8_t* solid, const uint8_t* source,
                      const Cell* prev, Params p, float time) {
    if (solid[i]) return {};
    const int plane = g.nx * g.ny;
    const Cell old = prev[i];
    const float vx = .5f * (old.u + (x ? prev[i - 1].u : p.wind));
    const float vy = .5f * (old.v + (y ? prev[i - g.nx].v : 0.f));
    const float vz = .5f * (old.w + (z ? prev[i - plane].w : 0.f));

    float sx = x - p.dt * vx, sy = y - p.dt * vy, sz = z - p.dt * vz;
    // Clip backtraces that would jump through a one-cell baffle. In ordinary
    // sub-cell steps only the endpoint test is needed.
    const float travel = fmaxf(fabsf(vx), fmaxf(fabsf(vy), fabsf(vz))) * p.dt;
    const int segments = static_cast<int>(ceilf(travel * 2.f));
    for (int k = 1; k <= segments; ++k) {
        const float fraction = static_cast<float>(k) / segments;
        if (isSolid(g, solid, x + (sx - x) * fraction, y + (sy - y) * fraction, z + (sz - z) * fraction)) {
            const float last = static_cast<float>(k - 1) / segments;
            sx = x + (sx - x) * last;
            sy = y + (sy - y) * last;
            sz = z + (sz - z) * last;
            break;
        }
    }

    Cell a{};
    if (sx < -.5f || sx > g.nx - .5f || sz > g.nz - .5f) {
        a.u = p.wind;  // Incoming fluid from outside is cool and clear.
    } else {
        sx = bound(sx, 0.f, static_cast<float>(g.nx - 1));
        sy = bound(sy, 0.f, static_cast<float>(g.ny - 1));
        sz = bound(sz, 0.f, static_cast<float>(g.nz - 1));
        const int ax = static_cast<int>(sx), ay = static_cast<int>(sy), az = static_cast<int>(sz);
        const int dx = ax + 1 < g.nx ? 1 : 0, dy = ay + 1 < g.ny ? g.nx : 0, dz = az + 1 < g.nz ? plane : 0;
        const float fx = sx - ax, fy = sy - ay, fz = sz - az;
        const int base = g.index(ax, ay, az);
        float fluidWeight = 0.f;
        for (int k = 0; k < 2; ++k)
            for (int j = 0; j < 2; ++j)
                for (int l = 0; l < 2; ++l) {
                    const int pos = base + k * dz + j * dy + l * dx;
                    const float weight = (k ? fz : 1.f - fz) * (j ? fy : 1.f - fy) * (l ? fx : 1.f - fx);
                    const Cell b = prev[pos];
                    a.u += weight * b.u;
                    a.v += weight * b.v;
                    a.w += weight * b.w;
                    a.density += weight * b.density;
                    a.temperature += weight * b.temperature;
                    fluidWeight += solid[pos] ? 0.f : weight;
                }
        // Normalize only scalar quantities. Blocked staggered faces carry zero flux.
        if (fluidWeight > .0001f) {
            a.density /= fluidWeight;
            a.temperature /= fluidWeight;
        }
        sharpenScalars(g, base, ax, ay, az, fx, fy, fz, solid, prev, a);
    }
    a.density /= 1.f + .115f * p.dt;
    a.temperature /= 1.f + .62f * p.dt;
    // Mild wind restoration supplies a persistent tunnel inflow without locking
    // the transverse motions induced by the jet, buoyancy and pressure solve.
    a.u += (p.wind - a.u) * bound(p.dt * (x < 3 ? 5.f : .13f), 0.f, 1.f);
    a.w += p.dt * (p.buoyancy * a.temperature - 1.8f * a.density);
    if (a.density > .001f || source[i]) {
        confine(a, prev, g, i, x, y, z, p);
        // Three components of a smooth curl field. Each component is independent
        // of its own coordinate; the driver adds eddies without random discontinuities.
        const float amp = p.turbulence * p.dt * fminf(1.f, .25f + 1.6f * a.density);
        a.u += amp * (sinf(.193f * y + .121f * z - 2.6f * time) + .45f * sinf(.294f * z - 1.10f * time));
        a.v += amp * (sinf(.178f * z + .192f * x + 1.8f * time) + .55f * sinf(.30f * x - 2.35f * time));
        a.w += amp * (sinf(.135f * x - .182f * y - 2.2f * time) + .36f * sinf(.249f * y + 2.65f * time));
    }
    const unsigned sid = source[i];
    if (sid >= 1 && sid <= 3 && p.emission > 0.f) {
        const Jet jet = p.jets[sid - 1];
        // Periodic modulations shed visible packets while keeping steady inflow.
        const float phase = time * 4.8f + sid * 1.77f;
        const float pulse = .88f + .22f * sinf(phase) + .07f * sinf(phase * 1.83f + .17f * y);
        // Nozzle shear varies in space and time, triggering resolved instabilities
        // before the streams meet the baffle. Rotate about two transverse axes.
        const float tiltA = .18f * sinf(phase * .47f + .25f * y) + .07f * sinf(.30f * z + phase);
        const float tiltB = .17f * sinf(phase * .69f + .24f * x) + .06f * cosf(.22f * y - phase);
        const float jetX = jet.vx + tiltA * jet.vz - tiltB * jet.vy;
        const float jetY = jet.vy + tiltB * jet.vz + tiltB * jet.vx;
        const float jetZ = jet.vz - tiltA * jet.vx - tiltB * jet.vy;
        const float inject = bound(20.f * p.dt, 0.f, 1.f);
        a.u += (jetX * pulse - a.u) * inject;
        a.v += (jetY * pulse - a.v) * inject;
        a.w += (jetZ * pulse - a.w) * inject;
        a.density += (p.emission * jet.density * pulse - a.density) * inject;
        a.temperature += (p.emission * jet.temperature * pulse - a.temperature) * inject;
    }
    // Side and floor walls are free-slip. The right end and ceiling are open.
    if (x + 1 < g.nx && solid[i + 1]) a.u = 0.f;
    if (y + 1 == g.ny || solid[i + g.nx]) a.v = 0.f;
    if (z + 1 < g.nz && solid[i + plane]) a.w = 0.f;
    return a;
}

// Net outflow of a cell. Solid cells report zero.
FLOW_HD float divergenceAt(Grid g, int i, int x, int y, int z, const uint8_t* solid, const Cell* a,
                           float wind) {
    if (solid[i]) return 0.f;
    return (a[i].u - (x ? a[i - 1].u : wind)) + (a[i].v - (y ? a[i - g.nx].v : 0.f)) +
           (a[i].w - (z ? a[i - g.nx * g.ny].w : 0.f));
}

// One over the number of open faces: the diagonal of the pressure system.
FLOW_HD float inverseDiagonal(Grid g, int i, int x, int y, int z, const uint8_t* solid) {
    if (solid[i]) return 0.f;
    const int plane = g.nx * g.ny;
    // A prescribed inlet face at x=0, zero pressure at both open exits,
    // homogeneous Neumann data on all remaining walls.
    int n = (x > 0 && !solid[i - 1]) + (x + 1 == g.nx || !solid[i + 1]) + (y > 0 && !solid[i - g.nx]) +
            (y + 1 < g.ny && !solid[i + g.nx]) + (z > 0 && !solid[i - plane]) +
            (z + 1 == g.nz || !solid[i + plane]);
    return n ? 1.f / static_cast<float>(n) : 0.f;
}

// Sum of the six neighboring pressures. Open boundaries count as zero.
FLOW_HD float pressureSum(Grid g, int i, int x, int y, int z, const float* a) {
    const int plane = g.nx * g.ny;
    return (x > 0 ? a[i - 1] : 0.f) + (x + 1 < g.nx ? a[i + 1] : 0.f) + (y > 0 ? a[i - g.nx] : 0.f) +
           (y + 1 < g.ny ? a[i + g.nx] : 0.f) + (z > 0 ? a[i - plane] : 0.f) +
           (z + 1 < g.nz ? a[i + plane] : 0.f);
}

// Subtracts the pressure gradient, which leaves a nearly divergence-free velocity.
FLOW_HD Cell projectAt(Grid g, int i, int x, int y, int z, const uint8_t* solid, const Cell* adv,
                       const float* pressure) {
    if (solid[i]) return {};
    Cell a = adv[i];
    const float p = pressure[i];
    const int plane = g.nx * g.ny;
    if (x + 1 == g.nx)
        a.u += p;
    else if (!solid[i + 1])
        a.u += p - pressure[i + 1];
    else
        a.u = 0.f;
    if (y + 1 < g.ny && !solid[i + g.nx])
        a.v += p - pressure[i + g.nx];
    else
        a.v = 0.f;
    if (z + 1 == g.nz)
        a.w += p;
    else if (!solid[i + plane])
        a.w += p - pressure[i + plane];
    else
        a.w = 0.f;
    return a;
}
}  // namespace detail

// Advection, forces and emission for cell i.
FLOW_HD Cell advectCell(Grid g, int i, const uint8_t* solid, const uint8_t* source, const Cell* prev,
                        Params p, float time) {
    return detail::advectAt(g, i, i % g.nx, (i / g.nx) % g.ny, i / (g.nx * g.ny), solid, source, prev, p,
                            time);
}

// Pass Params.wind as the final argument when using a non-default inlet speed.
FLOW_HD float divergenceCell(Grid g, int i, const uint8_t* solid, const Cell* a, float wind = 13.f) {
    return detail::divergenceAt(g, i, i % g.nx, (i / g.nx) % g.ny, i / (g.nx * g.ny), solid, a, wind);
}

// One Jacobi update of the pressure in cell i.
FLOW_HD float jacobiCell(Grid g, int i, const uint8_t* solid, const float* rhs, const float* p) {
    const int x = i % g.nx, y = (i / g.nx) % g.ny, z = i / (g.nx * g.ny);
    return (detail::pressureSum(g, i, x, y, z, p) - rhs[i]) * detail::inverseDiagonal(g, i, x, y, z, solid);
}

// Final velocity of cell i after the pressure solve.
FLOW_HD Cell projectCell(Grid g, int i, const uint8_t* solid, const Cell* a, const float* p) {
    return detail::projectAt(g, i, i % g.nx, (i / g.nx) % g.ny, i / (g.nx * g.ny), solid, a, p);
}

// Both throw std::invalid_argument when a value is out of range.
void validateParams(const Params& params);
int validatedCellCount(Grid grid);

// Reference solver on the processor. The GPU backend is verified against it cell by cell.
class CpuSim {
public:
    CpuSim(Grid g, const uint8_t* solid, const uint8_t* source, Params params = {});
    void step(float time);
    Grid grid() const { return grid_; }
    const std::vector<Cell>& cells() const { return current_; }
    std::vector<Cell>& cells() { return current_; }
    Params& params() { return params_; }
    const Params& params() const { return params_; }

private:
    Grid grid_;
    Params params_;
    std::vector<uint8_t> solid_, source_;
    std::vector<Cell> current_, advected_;
    std::vector<float> rhs_, pressure_, scratch_, invDiagonal_;
};

}  // namespace flow
