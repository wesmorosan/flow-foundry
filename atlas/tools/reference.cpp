// CPU reference for the brick atlas. No third-party libraries are required.
// Build: c++ -O3 -std = c++17 -fopenmp reference.cpp -o reference
// Usage: reference file.bvx W H SPP < cameras.txt > frames.rgb
// Each camera line contains eye.xyz target.xyz verticalFov sun.xyz sky.rgb
// exposure clipFraction clipAxis. RGB24 frames have top-left origin.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

// Three-component float vector.
struct V {
    float x = 0, y = 0, z = 0;
    float operator[](int i) const { return i == 0 ? x : i == 1 ? y : z; }
    float& operator[](int i) { return i == 0 ? x : i == 1 ? y : z; }
    V operator+(V b) const { return {x + b.x, y + b.y, z + b.z}; }
    V operator-(V b) const { return {x - b.x, y - b.y, z - b.z}; }
    V operator*(float s) const { return {x * s, y * s, z * s}; }
    V operator*(V b) const { return {x * b.x, y * b.y, z * b.z}; }
    V& operator+=(V b) {
        x += b.x;
        y += b.y;
        z += b.z;
        return *this;
    }
};
float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
V cross(V a, V b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
V norm(V a) { return a * (1.f / std::sqrt(std::max(dot(a, a), 1.e-20f))); }
V mix(V a, V b, float t) { return a * (1 - t) + b * t; }
float clamp01(float x) { return std::clamp(x, 0.f, 1.f); }

// Hash and random numbers for repeatable sampling.
uint32_t mixbits(uint32_t h) {
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    return h ^ (h >> 16);
}
float rand01(uint32_t h) { return (mixbits(h) >> 8) * (1.f / 16777216.f); }
float fract(float f) { return f - std::floor(f); }

// Material from the scene palette.
struct Material {
    V rgb;
    float power = 0;
};
struct Hit {
    float t = 0;
    V n;
    int id = 0;
};

// A packed scene and its brick traversal.
struct Volume {
    int dims[3], brickDims[3], lo[3], hi[3];
    std::array<Material, 256> materials;
    std::vector<uint16_t> index;
    std::vector<uint8_t> vox, light;
    static uint32_t read32(std::istream& in) {
        unsigned char d[4];
        if (!in.read(reinterpret_cast<char*>(d), 4)) throw std::runtime_error("Incomplete BVX header");
        return uint32_t(d[0]) | (uint32_t(d[1]) << 8) | (uint32_t(d[2]) << 16) | (uint32_t(d[3]) << 24);
    }
    explicit Volume(const char* path) {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in) throw std::runtime_error("Unable to open volume");
        auto bytes = in.tellg();
        in.seekg(0);
        char magic[4];
        in.read(magic, 4);
        if (!in || std::string(magic, 4) != "BVX1") throw std::runtime_error("Expected BVX1");
        size_t count = 1;
        for (int i = 0; i < 3; i++) {
            uint32_t n = read32(in);
            if (n == 0 || n > 16384) throw std::runtime_error("Invalid volume dimensions");
            dims[i] = int(n);
            brickDims[i] = (dims[i] + 7) / 8;
            count *= brickDims[i];
        }
        auto unique = read32(in), probes = read32(in);
        uint64_t expected = 24 + 1024 + count * (2 + 3ull * probes) + 512ull * unique;
        if (unique > 65535 || probes > 1 || expected != uint64_t(bytes))
            throw std::runtime_error("BVX section size mismatch");
        for (auto& m : materials) {
            unsigned char p[4];
            in.read(reinterpret_cast<char*>(p), 4);
            m.rgb = {std::pow(p[0] / 255.f, 2.2f), std::pow(p[1] / 255.f, 2.2f),
                     std::pow(p[2] / 255.f, 2.2f)};
            m.power = p[3] / 84.f;
        }
        std::vector<uint8_t> ids(count * 2);
        in.read(reinterpret_cast<char*>(ids.data()), ids.size());
        index.resize(count);
        for (size_t i = 0; i < count; i++) {
            index[i] = uint16_t(ids[i * 2] + (uint16_t(ids[i * 2 + 1]) << 8));
            if (index[i] > unique) throw std::runtime_error("Invalid brick reference");
        }
        vox.resize((unique + 1) * 512);
        in.read(reinterpret_cast<char*>(vox.data() + 512), unique * 512);
        if (probes) {
            light.resize(3 * count);
            in.read(reinterpret_cast<char*>(light.data()), light.size());
        }
        if (!in) throw std::runtime_error("Incomplete BVX payload");
    }
    void clip(float fraction, int axis) {
        for (int k = 0; k < 3; k++) {
            lo[k] = 0;
            hi[k] = dims[k];
        }
        const int k = axis % 3, keep = int(std::round(dims[k] * clamp01(fraction)));
        if (axis < 3)
            hi[k] = keep;
        else
            lo[k] = dims[k] - keep;
    }
    int addr(int x, int y, int z) const { return (z * brickDims[1] + y) * brickDims[0] + x; }
    V probe(int x, int y, int z) const {
        int off = 3 * addr(std::clamp(x, 0, brickDims[0] - 1), std::clamp(y, 0, brickDims[1] - 1),
                           std::clamp(z, 0, brickDims[2] - 1));
        return {float(light[off]), float(light[off + 1]), float(light[off + 2])};
    }
    V irradiance(V p) const {
        if (light.empty()) return {};
        p = p * .125f - V{.5f, .5f, .5f};
        int x = int(std::floor(p.x)), y = int(std::floor(p.y)), z = int(std::floor(p.z));
        float a = p.x - x, b = p.y - y, c = p.z - z;
        return mix(mix(mix(probe(x, y, z), probe(x + 1, y, z), a),
                       mix(probe(x, y + 1, z), probe(x + 1, y + 1, z), a), b),
                   mix(mix(probe(x, y, z + 1), probe(x + 1, y, z + 1), a),
                       mix(probe(x, y + 1, z + 1), probe(x + 1, y + 1, z + 1), a), b),
                   c) *
               (1.f / 255.f);
    }
    // A slab entry clips all ray types identically. Empty bricks step directly to
    // their exit plane. Inside a resident brick the inner DDA uses integer cells.
    bool trace(V o, V d, float limit, Hit& hit) const {
        constexpr float huge = 1.e30f, push = .00035f;
        V inv;
        int step[3];
        float t = 0, exit = limit;
        int axis = 2;
        for (int k = 0; k < 3; k++) {
            if (lo[k] >= hi[k]) return false;
            step[k] = d[k] >= 0 ? 1 : -1;
            if (std::abs(d[k]) < 1.e-10f) {
                if (o[k] < lo[k] || o[k] >= hi[k]) return false;
                inv[k] = step[k] * huge;
                continue;
            }
            inv[k] = 1.f / d[k];
            float a = (lo[k] - o[k]) * inv[k], b = (hi[k] - o[k]) * inv[k];
            if (a > b) std::swap(a, b);
            if (a > t) {
                t = a;
                axis = k;
            }
            exit = std::min(exit, b);
        }
        if (!(t < exit)) return false;
        int cell[3], brick[3];
        float nextBrick[3], deltaB[3], delta[3];
        for (int k = 0; k < 3; k++) {
            // A ray exactly on a boundary belongs to the cell it enters.
            float p = std::fma(t, d[k], o[k]);
            float interior = t == 0 ? std::nextafter(p, p + step[k]) : p + step[k] * push;
            cell[k] = std::clamp(int(std::floor(interior)), lo[k], hi[k] - 1);
            brick[k] = cell[k] >> 3;
            delta[k] = std::abs(inv[k]);
            deltaB[k] = 8 * delta[k];
            nextBrick[k] = delta[k] > 1.e20f ? huge : (((brick[k] + (step[k] > 0)) * 8) - o[k]) * inv[k];
        }
        while (t < exit) {
            int id = index[addr(brick[0], brick[1], brick[2])];
            const int bk = nextBrick[0] < nextBrick[1] ? (nextBrick[0] < nextBrick[2] ? 0 : 2)
                                                       : (nextBrick[1] < nextBrick[2] ? 1 : 2);
            const float boundary = std::min(nextBrick[bk], exit);
            if (id && t < boundary) {
                float next[3];
                int local[3];
                for (int k = 0; k < 3; k++) {
                    float p = std::fma(t, d[k], o[k]);
                    float interior = t == 0 ? std::nextafter(p, p + step[k]) : p + step[k] * push;
                    int c = std::clamp(int(std::floor(interior)), brick[k] * 8, brick[k] * 8 + 7);
                    local[k] = c & 7;
                    next[k] = delta[k] > 1.e20f ? huge : ((c + (step[k] > 0)) - o[k]) * inv[k];
                }
                int j = local[0] + 8 * local[1] + 64 * local[2];
                while (true) {
                    uint8_t m = vox[(id << 9) + j];
                    if (m) {
                        hit.t = t;
                        hit.n = {};
                        hit.n[axis] = -float(step[axis]);
                        hit.id = m;
                        return true;
                    }
                    int k = next[0] < next[1] ? (next[0] < next[2] ? 0 : 2) : (next[1] < next[2] ? 1 : 2);
                    if (next[k] >= boundary - .00003f) break;
                    local[k] += step[k];
                    if ((unsigned)local[k] > 7) break;
                    j += step[k] * (1 << (3 * k));
                    t = std::max(t, next[k]);
                    next[k] += delta[k];
                    axis = k;
                }
            }
            t = nextBrick[bk];
            if (t >= exit) break;
            brick[bk] += step[bk];
            if ((unsigned)brick[bk] >= (unsigned)brickDims[bk]) break;
            nextBrick[bk] += deltaB[bk];
            axis = bk;
        }
        return false;
    }
};

struct Camera {
    V eye, target, sun, sky;
    float fov = 36, exposure = 1, clip = 1;
    int axis = 0;
};

// Result of one camera ray.
struct Sample {
    V beauty, glow;
};
const float pi = 3.14159265358979323846f;

// Background gradient behind the scene.
V background(const Camera& c, float yy, float xx) {
    // Background is linear. The conservative luminance leaves very fine silhouettes readable.
    float halo = .75f + .45f * std::exp(-2.2f * (xx * xx + (yy + .24f) * (yy + .24f)));
    return (c.sky * c.sky * 1.14f + V{.0015f, .002f, .0035f}) * halo * (.88f + .18f * yy);
}

// Shades the first hit, or returns the background.
Sample shade(const Volume& scene, const Camera& cam, V direction, float xx, float yy, uint32_t seed,
             int sample, bool single, V sunRight, V sunUp) {
    Hit h;
    if (!scene.trace(cam.eye, direction, 1.e6f, h)) return {background(cam, yy, xx), {}};
    V n = h.n, p = cam.eye + direction * h.t;
    // Secondary rays start just inside the empty half-space, stable at all scene scales.
    V origin = p + n * .006f;
    const auto& m = scene.materials[h.id];
    V sun = cam.sun;
    if (!single) {
        float angle = 2 * pi * fract(rand01(seed) + sample * .75487767f);
        float radius = .035f * std::sqrt(fract(rand01(seed + 1) + sample * .5698403f));
        sun = norm(sun + (sunRight * std::cos(angle) + sunUp * std::sin(angle)) * radius);
    }
    float nl = std::max(0.f, dot(n, sun));
    Hit occ;
    float direct = nl;
    if (nl > 0 && scene.trace(origin, sun, 1.e5f, occ)) direct = 0;
    V tangent = std::abs(n.z) > .5f ? V{1, 0, 0} : V{0, 0, 1};
    V bitangent = cross(n, tangent);
    // Opposite oblique directions approximate short-range ambient visibility. Start
    // from a fixed pair for a one-sample movie and rotate across high-quality samples.
    float az = single ? .68f : 2 * pi * fract(rand01(seed + 11) + sample * .61803399f);
    V side = tangent * std::cos(az) + bitangent * std::sin(az);
    float ao = 1;
    for (int k = 0; k < 2; k++) {
        V dir = k == 0 ? n * .67f + side * .74236f : n * .67f - side * .74236f;
        if (scene.trace(origin, dir, 12.f, occ)) ao -= .29f * (1 - clamp01(occ.t / 12.f));
    }
    V indirect = scene.irradiance(p + n * 1.6f);
    float hemi = .46f + .13f * n.z + .06f * n.x - .02f * n.y;
    V ambient = V{.88f, .99f, 1.14f} * (hemi * ao) + indirect * (.97f * ao);
    V diffuse = m.rgb * (ambient + V{1.72f, 1.54f, 1.31f} * direct);
    V halfv = norm(sun - direction);
    float spec = direct * .073f * std::pow(std::max(0.f, dot(n, halfv)), 23.f);
    V emit = m.rgb * (m.power * 1.04f);
    return {diffuse + emit + V{spec, spec * .90f, spec * .77f}, emit};
}

// Tone curve for one channel.
float film(float v) {
    // A soft shoulder and shallow toe retain contrast in shaded and emissive regions.
    float x = std::max(v, 0.f), t = x * (2.15f * x + .055f) / (x * (2.04f * x + .53f) + .155f);
    return std::pow(clamp01(t), 1.f / 2.2f);
}

// Renders an image with spp samples per pixel.
void render(const Volume& scene, const Camera& cam, int w, int h, int spp, std::vector<uint8_t>& out) {
    V forward = norm(cam.target - cam.eye);
    V right = norm(cross(forward, std::abs(forward.z) > .999f ? V{0, 1, 0} : V{0, 0, 1}));
    V up = cross(right, forward);
    V sr = norm(cross(cam.sun, std::abs(cam.sun.z) > .999f ? V{0, 1, 0} : V{0, 0, 1}));
    V su = cross(cam.sun, sr);
    float scale = std::tan(cam.fov * pi / 360.f), aspect = float(w) / h;
    std::vector<V> color(size_t(w) * h), glow(color.size());
#pragma omp parallel for schedule(dynamic, 4)
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            uint32_t seed = mixbits(uint32_t(y) * uint32_t(w) + uint32_t(x));
            V sum{}, light{};
            for (int s = 0; s < spp; s++) {
                float jx = spp == 1 ? .5f : fract(rand01(seed + 3) + .5f + s * .75487767f);
                float jy = spp == 1 ? .5f : fract(rand01(seed + 4) + .5f + s * .56984030f);
                float fx = (2 * (x + jx) / w - 1), fy = (1 - 2 * (y + jy) / h);
                auto v = shade(scene, cam, norm(forward + right * (fx * scale * aspect) + up * (fy * scale)),
                               fx, fy, seed, s, spp == 1, sr, su);
                sum += v.beauty;
                light += v.glow;
            }
            color[size_t(y) * w + x] = sum * (1.f / spp);
            glow[size_t(y) * w + x] = light * (1.f / spp);
        }
    // Optical bloom only from emissive material. Average before filtering to keep one-cell lamps stable.
    const int stride = 6, bw = (w + stride - 1) / stride, bh = (h + stride - 1) / stride;
    std::vector<V> blur(size_t(bw) * bh), tmp(blur.size());
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            blur[(y / stride) * bw + x / stride] += glow[size_t(y) * w + x] * (1.f / (stride * stride));
    for (int pass = 0; pass < 2; pass++) {
        for (int y = 0; y < bh; y++)
            for (int x = 0; x < bw; x++) {
                V s{};
                for (int k = -3; k <= 3; k++)
                    s += blur[y * bw + std::clamp(x + k, 0, bw - 1)] * (4 - std::abs(k));
                tmp[y * bw + x] = s * (1.f / 16);
            }
        for (int y = 0; y < bh; y++)
            for (int x = 0; x < bw; x++) {
                V s{};
                for (int k = -3; k <= 3; k++)
                    s += tmp[std::clamp(y + k, 0, bh - 1) * bw + x] * (4 - std::abs(k));
                blur[y * bw + x] = s * (1.f / 16);
            }
    }
#pragma omp parallel for schedule(static)
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            float bx = std::max(0.f, (x + .5f) / stride - .5f), by = std::max(0.f, (y + .5f) / stride - .5f);
            int i = int(bx), j = int(by), i1 = std::min(i + 1, bw - 1), j1 = std::min(j + 1, bh - 1);
            V bloom = mix(mix(blur[j * bw + i], blur[j * bw + i1], bx - i),
                          mix(blur[j1 * bw + i], blur[j1 * bw + i1], bx - i), by - j);
            size_t id = size_t(y) * w + x;
            V result = (color[id] + bloom * .12f) * cam.exposure;
            float dither = (rand01(uint32_t(id) + 721) - .5f) * .7f;
            for (int k = 0; k < 3; k++)
                out[id * 3 + k] = uint8_t(std::clamp(film(result[k]) * 255.f + dither + .5f, 0.f, 255.f));
        }
}
int main(int argc, char** argv) {
    try {
        if (argc != 5) throw std::runtime_error("Usage: reference scene.bvx width height spp");
        int w = std::stoi(argv[2]), h = std::stoi(argv[3]), spp = std::stoi(argv[4]);
        if (w < 1 || h < 1 || w > 8192 || h > 8192 || spp < 1 || spp > 4096)
            throw std::runtime_error("Invalid output dimensions or sample count");
        Volume scene(argv[1]);
        std::vector<uint8_t> output(size_t(w) * h * 3);
        std::string line;
#ifdef _WIN32
        _setmode(_fileno(stdout), _O_BINARY);
#endif
        while (std::getline(std::cin, line)) {
            if (line.empty() || line[0] == '#') continue;
            Camera c;
            std::istringstream s(line);
            const bool validFields = bool(s >> c.eye.x >> c.eye.y >> c.eye.z >> c.target.x >> c.target.y >>
                                          c.target.z >> c.fov >> c.sun.x >> c.sun.y >> c.sun.z >> c.sky.x >>
                                          c.sky.y >> c.sky.z >> c.exposure >> c.clip >> c.axis);
            const V view = c.target - c.eye;
            if (!validFields || c.axis < 0 || c.axis > 5 || c.fov <= 0 || c.fov >= 179 ||
                dot(c.sun, c.sun) < 1.e-10f || dot(view, view) < 1.e-10f)
                throw std::runtime_error("Invalid camera line");
            c.sun = norm(c.sun);
            scene.clip(c.clip, c.axis);
            render(scene, c, w, h, spp, output);
            if (std::fwrite(output.data(), 1, output.size(), stdout) != output.size() || std::fflush(stdout))
                throw std::runtime_error("Frame write failed");
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
