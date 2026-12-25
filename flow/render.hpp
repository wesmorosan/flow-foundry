#pragma once
// Ray tracer for smoke and voxels in the solver's own grid, compiled for both the CPU and CUDA.
//
// A ray first looks for the nearest solid voxel, then gathers smoke up to that point. Both walks go through
// bricks of 8 x 8 x 8 cells and skip the ones that a small per-brick table reports as empty.

#include "sim.hpp"
#include <cmath>
#include <cstdint>
#include <vector>

#if defined(__CUDACC__)
#define FLOW_RENDER_HD __host__ __device__ inline
#else
#define FLOW_RENDER_HD inline
#endif

namespace flowrender {
constexpr int kBrickSize = 8;
constexpr float kFar = 1.e20f, kBias = .002f;

// Minimal float vector for host and device code.
struct Vec3 {
    float x = 0, y = 0, z = 0;
    FLOW_RENDER_HD float operator[](int a) const { return a == 0 ? x : (a == 1 ? y : z); }
    FLOW_RENDER_HD float& operator[](int a) { return a == 0 ? x : (a == 1 ? y : z); }
};
FLOW_RENDER_HD Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
FLOW_RENDER_HD Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
FLOW_RENDER_HD Vec3 operator*(Vec3 a, float b) { return {a.x * b, a.y * b, a.z * b}; }
FLOW_RENDER_HD Vec3 operator*(Vec3 a, Vec3 b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
FLOW_RENDER_HD float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
FLOW_RENDER_HD Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
FLOW_RENDER_HD Vec3 unit(Vec3 a) { return a * (1.f / sqrtf(fmaxf(1.e-16f, dot(a, a)))); }
FLOW_RENDER_HD float sat(float a) { return fminf(1, fmaxf(0, a)); }
FLOW_RENDER_HD int clampi(int i, int low, int high) { return i < low ? low : (i > high ? high : i); }
FLOW_RENDER_HD float lerp(float a, float b, float t) { return a + (b - a) * t; }
FLOW_RENDER_HD Vec3 mix(Vec3 a, Vec3 b, float t) { return a + (b - a) * t; }

// Smooth ramp from 0 at a to 1 at b.
FLOW_RENDER_HD float stepSmooth(float a, float b, float x) {
    float t = sat((x - a) / (b - a));
    return t * t * (3 - 2 * t);
}

// Read-only view of everything a ray needs. The pointers refer to host or device memory.
struct RenderGrid {
    int nx = 0, ny = 0, nz = 0;
    const uint8_t* solid = nullptr;
    const uint8_t* palette = nullptr;  // [id][sRGB, sRGB, sRGB, emission*64]
    const flow::Cell* cells = nullptr;
    const float* brickMax = nullptr;
    const float* sunCache = nullptr;
};

// Camera, light direction and display mode.
struct Camera {
    Vec3 eye, target, sun;
    float fov = 36, exposure = 1;
    int mode = 0;  // 0 beauty, 1 temperature, 2 traversal, 3 velocity magnitude
};

// Host storage behind RenderGrid::brickMax and RenderGrid::sunCache.
struct RenderCache {
    std::vector<float> maxDensity, sunlight;
};

// CPU backend: refreshes the brick tables, then renders an sRGB image with three bytes per pixel.
void buildCache(RenderGrid& grid, RenderCache& cache, Vec3 sun);
void renderCPU(const RenderGrid& grid, const Camera& cam, int w, int h, uint8_t* rgb);

// Addressing of bricks and cells. solidAt returns 0 outside the grid.
FLOW_RENDER_HD int bricks(int size) { return (size + 7) / 8; }
FLOW_RENDER_HD int brickIndex(const RenderGrid& g, int x, int y, int z) {
    return x + bricks(g.nx) * (y + bricks(g.ny) * z);
}
FLOW_RENDER_HD int address(const RenderGrid& g, int x, int y, int z) { return x + g.nx * (y + g.ny * z); }
FLOW_RENDER_HD int solidAt(const RenderGrid& g, int x, int y, int z) {
    if ((unsigned)x >= (unsigned)g.nx || (unsigned)y >= (unsigned)g.ny || (unsigned)z >= (unsigned)g.nz)
        return 0;
    return g.solid[address(g, x, y, z)];
}

// Decodes the density bound from a brick entry. See computeBrickMax.
FLOW_RENDER_HD float densityBound(float tag) { return tag < 0 ? -1.f - tag : tag; }

// The one-cell halo covers every cell center whose tent reconstruction touches
// the brick. A negative tag shares its storage with the static solid-present bit.
FLOW_RENDER_HD float computeBrickMax(const RenderGrid& g, int bx, int by, int bz) {
    int x0 = 8 * bx, y0 = 8 * by, z0 = 8 * bz;
    float maxDensity = 0;
    bool hasSolid = false;
    for (int z = clampi(z0 - 1, 0, g.nz); z < clampi(z0 + 9, 0, g.nz); ++z)
        for (int y = clampi(y0 - 1, 0, g.ny); y < clampi(y0 + 9, 0, g.ny); ++y)
            for (int x = clampi(x0 - 1, 0, g.nx); x < clampi(x0 + 9, 0, g.nx); ++x) {
                int i = address(g, x, y, z);
                maxDensity = fmaxf(maxDensity, g.cells[i].density);
                if (x >= x0 && x < x0 + 8 && y >= y0 && y < y0 + 8 && z >= z0 && z < z0 + 8 && g.solid[i])
                    hasSolid = true;
            }
    if (!hasSolid) return maxDensity;
    // Round the tagged bound outwards so subtracting the tag cannot hide a
    // positive sub-ULP density when this brick also contains a solid.
    return maxDensity > 0 ? -nextafterf(1.f + maxDensity, kFar) : -1.f;
}

// Part of a ray inside the grid, and the axis of the face through which it enters.
struct Segment {
    float nearT, farT;
    int axis;
};

// Clips a ray against the grid. Returns false when it misses.
FLOW_RENDER_HD bool intersectBounds(const RenderGrid& g, Vec3 o, Vec3 d, float maxT, Segment& seg) {
    int dims[] = {g.nx, g.ny, g.nz};
    seg = {0, maxT, 2};
    for (int a = 0; a < 3; a++) {
        if (fabsf(d[a]) < 1.e-8f) {
            if (o[a] < 0 || o[a] >= dims[a]) return false;
            continue;
        }
        float t0 = -o[a] / d[a], t1 = (dims[a] - o[a]) / d[a];
        float entry = fminf(t0, t1);
        if (entry > seg.nearT) {
            seg.nearT = entry;
            seg.axis = a;
        }
        seg.farT = fminf(seg.farT, fmaxf(t0, t1));
    }
    return seg.nearT < seg.farT;
}

// Steps a ray through a regular lattice (Amanatides and Woo 1987). Used for bricks and for cells.
struct LatticeDDA {
    int cell[3], step[3];
    float next[3], delta[3], t;
    int axis;
    FLOW_RENDER_HD void init(Vec3 o, Vec3 d, float start, int face, int width, const int* lo, const int* hi) {
        t = start;
        axis = face;
        for (int a = 0; a < 3; a++) {
            step[a] = d[a] >= 0 ? 1 : -1;
            float p = o[a] + start * d[a] + step[a] * .00015f;
            cell[a] = clampi(int(floorf(p / width)), lo[a], hi[a]);
            if (fabsf(d[a]) < 1.e-8f) {
                delta[a] = next[a] = kFar;
            } else {
                delta[a] = width / fabsf(d[a]);
                next[a] = ((cell[a] + int(step[a] > 0)) * width - o[a]) / d[a];
            }
        }
    }
    FLOW_RENDER_HD int nextAxis() const {
        return next[0] < next[1] ? (next[0] < next[2] ? 0 : 2) : (next[1] < next[2] ? 1 : 2);
    }
    FLOW_RENDER_HD void advance(int a) {
        t = next[a];
        next[a] += delta[a];
        cell[a] += step[a];
        axis = a;
    }
};

// Nearest solid voxel along a ray.
struct Surface {
    float t;
    Vec3 normal;
    int x, y, z, id;
};

// Finds the first solid voxel, descending only into bricks that contain one.
FLOW_RENDER_HD bool traceSolid(const RenderGrid& g, Vec3 o, Vec3 d, float maxT, Surface& hit) {
    Segment seg;
    if (!intersectBounds(g, o, d, maxT, seg)) return false;
    int low[] = {0, 0, 0}, high[] = {bricks(g.nx) - 1, bricks(g.ny) - 1, bricks(g.nz) - 1};
    LatticeDDA outer;
    outer.init(o, d, seg.nearT, seg.axis, 8, low, high);
    while (outer.t < seg.farT) {
        int k = outer.nextAxis();
        float end = fminf(seg.farT, outer.next[k]);
        int bx = outer.cell[0], by = outer.cell[1], bz = outer.cell[2];
        if ((unsigned)bx > (unsigned)high[0] || (unsigned)by > (unsigned)high[1] ||
            (unsigned)bz > (unsigned)high[2])
            break;
        if (g.brickMax[brickIndex(g, bx, by, bz)] < 0 && outer.t < end) {
            int v0[] = {bx * 8, by * 8, bz * 8},
                v1[] = {clampi(bx * 8 + 7, 0, g.nx - 1), clampi(by * 8 + 7, 0, g.ny - 1),
                        clampi(bz * 8 + 7, 0, g.nz - 1)};
            LatticeDDA inner;
            inner.init(o, d, outer.t, outer.axis, 1, v0, v1);
            while (inner.t < end) {
                int x = inner.cell[0], y = inner.cell[1], z = inner.cell[2];
                int id = g.solid[address(g, x, y, z)];
                if (id) {
                    hit = {inner.t, {}, x, y, z, id};
                    hit.normal[inner.axis] = -float(inner.step[inner.axis]);
                    return true;
                }
                int j = inner.nextAxis();
                if (inner.next[j] >= end - .00002f) break;
                inner.advance(j);
                if (inner.cell[j] < v0[j] || inner.cell[j] > v1[j]) break;
            }
        }
        if (end >= seg.farT) break;
        outer.advance(k);
    }
    return false;
}

// Base index, neighbor offsets and weights for trilinear interpolation.
struct Stencil {
    int base, dx, dy, dz;
    float fx, fy, fz;
};

// Builds the interpolation stencil for a position in voxel units.
FLOW_RENDER_HD Stencil samplePosition(Vec3 p, int nx, int ny, int nz) {
    // Cell-centered values, with constant extension to the volume's outer faces.
    p.x = fminf(float(nx - 1), fmaxf(0, p.x - .5f));
    p.y = fminf(float(ny - 1), fmaxf(0, p.y - .5f));
    p.z = fminf(float(nz - 1), fmaxf(0, p.z - .5f));
    int x = int(p.x), y = int(p.y), z = int(p.z);
    return {x + nx * (y + ny * z),
            x + 1 < nx ? 1 : 0,
            y + 1 < ny ? nx : 0,
            z + 1 < nz ? nx * ny : 0,
            p.x - x,
            p.y - y,
            p.z - z};
}

// Interpolated state of the gas.
struct Medium {
    float density, temp, speed;
};
template <bool Speed>
FLOW_RENDER_HD Medium sampleMedium(const RenderGrid& g, Vec3 p) {
    Stencil q = samplePosition(p, g.nx, g.ny, g.nz);
    float d = 0, t = 0, u = 0, v = 0, w = 0;
    for (int z = 0; z < 2; z++)
        for (int y = 0; y < 2; y++) {
            int i = q.base + z * q.dz + y * q.dy;
            const flow::Cell &a = g.cells[i], &b = g.cells[i + q.dx];
            float factor = (z ? q.fz : 1 - q.fz) * (y ? q.fy : 1 - q.fy);
            d += factor * lerp(a.density, b.density, q.fx);
            t += factor * lerp(a.temperature, b.temperature, q.fx);
            if (Speed) {
                u += factor * lerp(a.u, b.u, q.fx);
                v += factor * lerp(a.v, b.v, q.fx);
                w += factor * lerp(a.w, b.w, q.fx);
            }
        }
    return {d, t, Speed ? sqrtf(u * u + v * v + w * w) : 0};
}

// Sunlight that reaches a point, interpolated from one value per brick.
FLOW_RENDER_HD float sunAt(const RenderGrid& g, Vec3 p) {
    if (!g.sunCache) return 1;
    Stencil q = samplePosition(p * .125f, bricks(g.nx), bricks(g.ny), bricks(g.nz));
    float v = 0;
    for (int z = 0; z < 2; z++)
        for (int y = 0; y < 2; y++) {
            int i = q.base + z * q.dz + y * q.dy;
            v += (z ? q.fz : 1 - q.fz) * (y ? q.fy : 1 - q.fy) *
                 lerp(g.sunCache[i], g.sunCache[i + q.dx], q.fx);
        }
    return v;
}

// Converts smoke density to extinction per voxel.
FLOW_RENDER_HD float extinction(float density) { return fmaxf(0, density) * .195f; }

// Sunlight that reaches one brick, through smoke and past solid voxels.
FLOW_RENDER_HD float computeSun(const RenderGrid& g, int bx, int by, int bz, Vec3 sun) {
    // Average four transmittance measurements, retaining some of the penumbra
    // around thin rails and staircases when interpolating the coarse light field.
    const Vec3 offsets[] = {{2, 2, 2}, {6, 5.5f, 3.5f}, {2.5f, 6, 6}, {6, 2.5f, 5.5f}};
    float total = 0;
    for (int i = 0; i < 4; i++) {
        Vec3 p = Vec3{float(8 * bx), float(8 * by), float(8 * bz)} + offsets[i];
        p.x = fminf(g.nx - .01f, p.x);
        p.y = fminf(g.ny - .01f, p.y);
        p.z = fminf(g.nz - .01f, p.z);
        Surface hit;
        if (traceSolid(g, p, sun, kFar, hit)) continue;
        Segment interval;
        if (!intersectBounds(g, p, sun, kFar, interval)) {
            total += 1;
            continue;
        }
        float tau = 0, step = 2.8f;
        for (float t = 0; t < interval.farT && tau < 5; t += step) {
            float ds = fminf(step, interval.farT - t);
            tau += ds * extinction(sampleMedium<false>(g, p + sun * (t + .5f * ds)).density);
        }
        total += expf(-tau);
    }
    return total * .25f;
}

// Emission of hot gas in the lit view.
FLOW_RENDER_HD Vec3 flame(float temperature) {
    // Linear-RGB thermal ramp. Temperature here is the solver's normalized scalar.
    float h = stepSmooth(.24f, 1.04f, temperature);
    float white = stepSmooth(.86f, 1.42f, temperature);
    // Red radiation remains visible in the cooling margins. Green and blue
    // rise at different thresholds; only the hottest source regions turn gold.
    return {3.8f * h * h, .27f * h * h * h + .86f * white * white, .005f * h + .095f * white * white * white};
}

// Color scale of the temperature view.
FLOW_RENDER_HD Vec3 thermal(float t) {
    if (t < .27f) return mix({.018f, .06f, .19f}, {.34f, .045f, .46f}, sat(t / .27f));
    if (t < .63f) return mix({.34f, .045f, .46f}, {1.6f, .15f, .022f}, (t - .27f) / .36f);
    return mix({1.6f, .15f, .022f}, {3.6f, 2.7f, .95f}, sat((t - .63f) / .53f));
}

// Color scale of the speed view.
FLOW_RENDER_HD Vec3 velocityRamp(float s) {
    float q = sat(s / 38.f);
    return q < .5f ? mix({.012f, .056f, .22f}, {.08f, 1.15f, 1.17f}, 2 * q)
                   : mix({.08f, 1.15f, 1.17f}, {2.5f, .64f, .18f}, (q - .5f) * 2);
}

// Ambient occlusion at a voxel corner, from the three voxels that touch it.
FLOW_RENDER_HD float vertexAO(const RenderGrid& g, const int* c, int u, int v, int du, int dv) {
    int a[] = {c[0], c[1], c[2]};
    a[u] += du;
    bool s1 = solidAt(g, a[0], a[1], a[2]) != 0;
    a[v] += dv;
    bool corner = solidAt(g, a[0], a[1], a[2]) != 0;
    a[u] -= du;
    bool s2 = solidAt(g, a[0], a[1], a[2]) != 0;
    return s1 && s2 ? .46f : 1.f - .155f * (int(s1) + int(s2)) - .095f * int(corner);
}

// Shades a voxel face: bevel, sun shadow, occlusion, glow and a little light from nearby hot gas.
FLOW_RENDER_HD Vec3 shadeSurface(const RenderGrid& g, const Camera& cam, const Surface& h, Vec3 p, Vec3 d) {
    const unsigned char* b = g.palette + 4 * h.id;
    Vec3 albedo{powf(b[0] / 255.f, 2.2f), powf(b[1] / 255.f, 2.2f), powf(b[2] / 255.f, 2.2f)};
    const Vec3 n = h.normal;
    int axis = n.x != 0 ? 0 : (n.y != 0 ? 1 : 2), u = (axis + 1) % 3, v = (axis + 2) % 3;
    int c[] = {h.x, h.y, h.z};
    float fu = sat(p[u] - c[u]), fv = sat(p[v] - c[v]);
    // A sub-voxel bevel affects the shading normal only at exposed convex
    // edges. Coplanar adjacent voxels remain a continuous flat sheet.
    Vec3 shadingNormal = n;
    for (int k = 0; k < 2; k++) {
        const int tangent = k == 0 ? u : v;
        const float fraction = k == 0 ? fu : fv;
        const int sign = fraction < .5f ? -1 : 1;
        const float distance = fminf(fraction, 1.f - fraction);
        if (distance < .23f) {
            c[tangent] += sign;
            if (!solidAt(g, c[0], c[1], c[2]))
                shadingNormal[tangent] = sign * .53f * (1.f - stepSmooth(0, .23f, distance));
            c[tangent] -= sign;
        }
    }
    shadingNormal = unit(shadingNormal);
    float ndl = fmaxf(0, dot(shadingNormal, cam.sun));
    Surface blocker;
    if (ndl && (dot(n, cam.sun) <= 0 || traceSolid(g, p + n * kBias, cam.sun, kFar, blocker))) ndl = 0;
    c[axis] += int(n[axis]);
    float ao = lerp(lerp(vertexAO(g, c, u, v, -1, -1), vertexAO(g, c, u, v, 1, -1), fu),
                    lerp(vertexAO(g, c, u, v, -1, 1), vertexAO(g, c, u, v, 1, 1), fu), fv);
    if (cam.mode != 0) {
        float lum = .2126f * albedo.x + .7152f * albedo.y + .0722f * albedo.z;
        return Vec3{.32f, .48f, .64f} * ((.06f + lum * .36f) * (.52f + .48f * ndl) * ao);
    }
    Vec3 surfacePoint = p + n * 1.6f;
    float visibility = sunAt(g, surfacePoint), sun = lerp(.60f, 1.f, visibility);
    Vec3 ambient = Vec3{.69f, .88f, 1.12f} * ((.35f + .14f * shadingNormal.z + .035f * shadingNormal.x) * ao *
                                              lerp(.75f, 1.f, visibility));
    // Warm spill from the local hot-gas field: a deliberately short-range,
    // single-probe diffuse approximation that responds to the simulated plume.
    Medium local = sampleMedium<false>(g, p + n * 3.0f);
    ambient = ambient + flame(local.temp) * (.45f * sat(2.4f * local.density));
    Vec3 diffuse = albedo * (ambient + Vec3{1.58f, 1.45f, 1.23f} * (ndl * sun));
    float spec = powf(fmaxf(dot(shadingNormal, unit(cam.sun - d)), 0), 24.f) * ndl * .11f;
    return diffuse + albedo * (b[3] / 64.f) + Vec3{spec, spec * .93f, spec * .84f};
}

// Light gathered along a ray, what is left of the background, and counters for the cost view.
struct VolumeResult {
    Vec3 radiance;
    float transmission;
    int activeBricks, skippedBricks, steps;
};

// Marches through the smoke from front to back and stops once almost nothing behind it is visible.
FLOW_RENDER_HD VolumeResult integrate(const RenderGrid& g, const Camera& cam, Vec3 o, Vec3 d, Segment seg) {
    VolumeResult r{{}, 1.f, 0, 0, 0};
    int low[] = {0, 0, 0}, high[] = {bricks(g.nx) - 1, bricks(g.ny) - 1, bricks(g.nz) - 1};
    LatticeDDA dda;
    dda.init(o, d, seg.nearT, seg.axis, 8, low, high);
    // Henyey-Greenstein phase factor normalized relative to isotropic scattering.
    constexpr float asymmetry = .30f;
    float phaseDen = 1.f + asymmetry * asymmetry - 2.f * asymmetry * dot(d, cam.sun);
    float phase = (1.f - asymmetry * asymmetry) / (phaseDen * sqrtf(phaseDen));
    while (dda.t < seg.farT && r.transmission > .007f) {
        int bx = dda.cell[0], by = dda.cell[1], bz = dda.cell[2];
        if ((unsigned)bx > (unsigned)high[0] || (unsigned)by > (unsigned)high[1] ||
            (unsigned)bz > (unsigned)high[2])
            break;
        int k = dda.nextAxis();
        float end = fminf(dda.next[k], seg.farT);
        float maxDensity = densityBound(g.brickMax[brickIndex(g, bx, by, bz)]);
        if (maxDensity > 0 && end > dda.t) {
            r.activeBricks++;
            for (float t = dda.t; t < end && r.transmission > .007f;) {
                float ds = fminf(1.05f, end - t);
                Vec3 p = o + d * (t + ds * .5f);
                Medium m = cam.mode == 3 ? sampleMedium<true>(g, p) : sampleMedium<false>(g, p);
                t += ds;
                r.steps++;
                if (m.density <= 0) continue;
                float alpha = 1.f - expf(-extinction(m.density) * ds);
                Vec3 source;
                if (cam.mode == 1)
                    source = thermal(m.temp) * 1.25f;
                else if (cam.mode == 3)
                    source = velocityRamp(m.speed);
                else {
                    float heat = stepSmooth(.22f, .81f, m.temp);
                    // Reconstruct the nearest four cells of the light path at
                    // full resolution and use the cache for the remaining path.
                    // This preserves self-shadow inside plumes narrower than a brick.
                    float localDensity = sampleMedium<false>(g, p + cam.sun * 2.f).density;
                    float light = sunAt(g, p + cam.sun * 4.f) * expf(-4.f * extinction(localDensity));
                    Vec3 scatter = Vec3{.054f, .072f, .096f} + Vec3{.42f, .39f, .35f} * (phase * light);
                    source = scatter * (1.f - .91f * heat) + flame(m.temp);
                }
                r.radiance = r.radiance + source * (r.transmission * alpha);
                r.transmission *= 1 - alpha;
            }
        } else
            r.skippedBricks++;
        if (end >= seg.farT) break;
        dda.advance(k);
    }
    return r;
}

// Dark studio background.
FLOW_RENDER_HD Vec3 environment(float sx, float sy, Vec3 dir) {
    float light = expf(-2.2f * ((sx + .12f) * (sx + .12f) + (sy - .18f) * (sy - .18f)));
    return Vec3{.004f, .007f, .014f} + Vec3{.0098f, .0145f, .018f} * (light + .18f * sat(dir.z + .5f));
}

// Orthonormal camera basis. scale is the tangent of half the vertical field of view.
struct CameraFrame {
    Vec3 forward, right, up;
    float scale;
};
FLOW_RENDER_HD CameraFrame cameraFrame(const Camera& c) {
    Vec3 forward = unit(c.target - c.eye), axis = fabsf(forward.z) > .999f ? Vec3{0, 1, 0} : Vec3{0, 0, 1};
    Vec3 right = unit(cross(forward, axis));
    return {forward, right, cross(right, forward), tanf(c.fov * .00872664625997165f)};
}

// Radiance for one point of the image plane, with sx and sy in [-1, 1].
FLOW_RENDER_HD Vec3 tracePixel(const RenderGrid& g, const Camera& cam, const CameraFrame& frame, float sx,
                               float sy, float aspect) {
    Vec3 d = unit(frame.forward + frame.right * (sx * aspect * frame.scale) + frame.up * (sy * frame.scale));
    Vec3 back = environment(sx, sy, d);
    Segment seg;
    if (!intersectBounds(g, cam.eye, d, kFar, seg)) return back;
    Surface h;
    bool hit = traceSolid(g, cam.eye, d, seg.farT, h);
    if (hit) {
        seg.farT = h.t;
        back = shadeSurface(g, cam, h, cam.eye + d * h.t, d);
    }
    VolumeResult vol = integrate(g, cam, cam.eye, d, seg);
    if (cam.mode == 2) {
        if (vol.steps == 0 && !hit) return back * .46f;
        float cost = sat(vol.steps / 74.f);
        Vec3 work = cost < .42f ? mix({.015f, .16f, .24f}, {.05f, .82f, .62f}, cost / .42f)
                                : mix({.05f, .82f, .62f}, {2.2f, .34f, .065f}, (cost - .42f) / .58f);
        float visibility = vol.steps ? .6f : .19f;
        return back * .38f + work * visibility;
    }
    return vol.radiance + back * vol.transmission;
}

// Filmic tone curve and gamma for one channel.
FLOW_RENDER_HD uint8_t display(float radiance) {
    float v = fmaxf(0, radiance);
    float tone = v * (2.15f * v + .055f) / (v * (2.04f * v + .53f) + .155f);
    return uint8_t(255.f * powf(sat(tone), 1.f / 2.2f) + .5f);
}

// Renders one pixel into three sRGB bytes.
FLOW_RENDER_HD void renderPixel(const RenderGrid& g, const Camera& cam, int x, int y, int w, int h,
                                uint8_t* rgb) {
    CameraFrame f = cameraFrame(cam);
    Vec3 c = tracePixel(g, cam, f, 2 * (x + .5f) / w - 1, 1 - 2 * (y + .5f) / h, float(w) / h) * cam.exposure;
    rgb[0] = display(c.x);
    rgb[1] = display(c.y);
    rgb[2] = display(c.z);
}
}  // namespace flowrender
#undef FLOW_RENDER_HD
