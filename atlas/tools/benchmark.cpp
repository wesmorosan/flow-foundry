// Compare dense unit-cell traversal with two-level brick traversal on identical rays.
// Build and run instructions and measured results are in ../TRAVERSAL.md.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using Vec = std::array<double, 3>;
using Cell = std::array<int, 3>;
constexpr double inf = std::numeric_limits<double>::infinity();

Vec add(const Vec& a, const Vec& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
Vec scale(const Vec& a, double s) { return {a[0] * s, a[1] * s, a[2] * s}; }
Vec cross(const Vec& a, const Vec& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
Vec normalized(const Vec& v) { return scale(v, 1.0 / std::hypot(v[0], v[1], v[2])); }

size_t linear(const Cell& p, const Cell& dims) { return (size_t(p[2]) * dims[1] + p[1]) * dims[0] + p[0]; }

uint32_t read32(std::istream& stream) {
    std::array<unsigned char, 4> b{};
    stream.read(reinterpret_cast<char*>(b.data()), 4);
    return uint32_t(b[0]) | uint32_t(b[1]) << 8 | uint32_t(b[2]) << 16 | uint32_t(b[3]) << 24;
}

// A packed scene, together with its dense equivalent.
struct Volume {
    Cell dims{}, pageDims{};
    std::vector<uint16_t> pages;
    std::vector<uint8_t> atlas;
    std::vector<uint8_t> dense;

    explicit Volume(const std::filesystem::path& path) {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in) throw std::runtime_error("Cannot open " + path.string());
        const auto size = in.tellg();
        in.seekg(0);
        std::array<char, 4> magic{};
        in.read(magic.data(), 4);
        if (std::string(magic.data(), 4) != "BVX1") throw std::runtime_error("Expected BVX1");
        size_t pageCount = 1, cells = 1;
        for (int k = 0; k < 3; ++k) {
            uint32_t n = read32(in);
            if (!n || n > 2048) throw std::runtime_error("Unsupported dimension");
            dims[k] = int(n);
            pageDims[k] = (dims[k] + 7) / 8;
            pageCount *= pageDims[k];
            cells *= n;
        }
        const uint32_t records = read32(in), hasProbes = read32(in);
        const uint64_t expected = 1048 + 512ull * records + pageCount * (2ull + 3ull * hasProbes);
        if (records > 65535 || hasProbes > 1 || uint64_t(size) != expected)
            throw std::runtime_error("Invalid BVX payload size");
        in.seekg(1048);  // Skip the palette. Both kernels return its integer index.
        std::vector<uint8_t> rawPages(2 * pageCount);
        in.read(reinterpret_cast<char*>(rawPages.data()), rawPages.size());
        pages.resize(pageCount);
        for (size_t i = 0; i < pageCount; ++i) {
            pages[i] = uint16_t(rawPages[2 * i] | uint16_t(rawPages[2 * i + 1]) << 8);
            if (pages[i] > records) throw std::runtime_error("Invalid BVX page");
        }
        atlas.resize(size_t(records) * 512);
        in.read(reinterpret_cast<char*>(atlas.data()), atlas.size());
        if (!in) throw std::runtime_error("Incomplete atlas");
        dense.resize(cells);  // Exact dense baseline, including empty cells.
        for (int z = 0; z < pageDims[2]; ++z)
            for (int y = 0; y < pageDims[1]; ++y)
                for (int x = 0; x < pageDims[0]; ++x) {
                    const uint16_t page = pages[linear({x, y, z}, pageDims)];
                    if (!page) continue;
                    for (int dz = 0; dz < 8 && 8 * z + dz < dims[2]; ++dz)
                        for (int dy = 0; dy < 8 && 8 * y + dy < dims[1]; ++dy) {
                            const int length = std::min(8, dims[0] - 8 * x);
                            const size_t src = (page - 1) * 512 + dz * 64 + dy * 8;
                            const size_t dst = linear({8 * x, 8 * y + dy, 8 * z + dz}, dims);
                            std::copy_n(atlas.data() + src, length, dense.data() + dst);
                        }
                }
    }
};

// Half-open range of cells.
struct Box {
    Cell lo, hi;
};

// Ray with the box it is clipped to and a maximum distance.
struct Ray {
    Vec o, d;
    Box box;
    double limit = inf;
};
struct Hit {
    int material = 0;
    double t = 0;
    Cell cell{};
};

// Number of table reads, as a measure of cost that does not depend on the computer.
struct Work {
    uint64_t pages = 0, materials = 0;
};

// Slabs and DDA steps use half-open cells. A ray exactly on a plane belongs to
// the cell it enters. Parallel rays on the high boundary stay outside the box.
bool interval(const Ray& r, double& t, double& end) {
    t = 0;
    end = r.limit;
    for (int k = 0; k < 3; ++k) {
        if (r.d[k] == 0) {
            if (r.o[k] < r.box.lo[k] || r.o[k] >= r.box.hi[k]) return false;
        } else {
            double a = (r.box.lo[k] - r.o[k]) / r.d[k], b = (r.box.hi[k] - r.o[k]) / r.d[k];
            if (a > b) std::swap(a, b);
            t = std::max(t, a);
            end = std::min(end, b);
        }
    }
    return t < end;
}

// Lattice traversal with a configurable cell size, so that bricks and cells share the code.
struct DDA {
    Cell pos{}, sign{};
    Vec next{}, increment{};
    DDA(const Ray& r, double t, int stride, const Cell& lo, const Cell& hi) {
        for (int k = 0; k < 3; ++k) {
            const double p = (r.o[k] + t * r.d[k]) / stride;
            const double nearest = std::round(p);
            const double v = std::abs(nearest - p) < 1e-10 ? nearest : p;
            const int c = r.d[k] < 0 ? int(std::ceil(v)) - 1 : int(std::floor(v));
            pos[k] = std::clamp(c, lo[k], hi[k] - 1);
            if (r.d[k] == 0) {
                next[k] = increment[k] = inf;
                continue;
            }
            sign[k] = r.d[k] > 0 ? 1 : -1;
            const double plane = (pos[k] + (sign[k] > 0)) * stride;
            next[k] = (plane - r.o[k]) / r.d[k];
            increment[k] = std::abs(stride / r.d[k]);
        }
    }
    double boundary() const { return std::min(next[0], std::min(next[1], next[2])); }
    void advance(double t) {
        for (int k = 0; k < 3; ++k) {
            if (next[k] <= t + 1e-10) {  // Cross coincident edges/corners together.
                pos[k] += sign[k];
                next[k] += increment[k];
            }
        }
    }
};

template <bool count, bool sparse>
Hit trace(const Volume& v, const Ray& r, Work& w) {
    double t, end;
    if (!interval(r, t, end)) return {};
    if constexpr (!sparse) {
        DDA step(r, t, 1, r.box.lo, r.box.hi);
        while (true) {
            if constexpr (count) ++w.materials;
            const int m = v.dense[linear(step.pos, v.dims)];
            if (m) return {m, t, step.pos};
            t = step.boundary();
            if (t >= end - 1e-10) return {};
            step.advance(t);
        }
    } else {
        const Cell zero{0, 0, 0};
        DDA brick(r, t, 8, zero, v.pageDims);
        while (true) {
            if constexpr (count) ++w.pages;
            const int page = v.pages[linear(brick.pos, v.pageDims)];
            const double exitPage = std::min(end, brick.boundary());
            if (page) {
                Cell lo, hi;
                for (int k = 0; k < 3; ++k) {
                    lo[k] = std::max(8 * brick.pos[k], r.box.lo[k]);
                    hi[k] = std::min(8 * brick.pos[k] + 8, r.box.hi[k]);
                }
                DDA cell(r, t, 1, lo, hi);
                while (true) {
                    if constexpr (count) ++w.materials;
                    const size_t addr =
                        (page - 1) * 512 + (cell.pos[0] & 7) + 8 * (cell.pos[1] & 7) + 64 * (cell.pos[2] & 7);
                    const int m = v.atlas[addr];
                    if (m) return {m, t, cell.pos};
                    t = cell.boundary();
                    if (t >= exitPage - 1e-10) break;
                    cell.advance(t);
                }
            }
            t = exitPage;
            if (t >= end - 1e-10) return {};
            brick.advance(t);
        }
    }
}

struct Camera {
    std::string name;
    Vec target, direction;
    double distance;
};

// Rays for one scene: camera views with and without a section, axis-aligned rays, and starts on cell corners.
std::vector<Ray> workload(const Volume& v, const Camera& cam) {
    const Box whole{{0, 0, 0}, v.dims};
    Box section = whole;
    section.lo[1] = v.dims[1] * 43 / 100;
    std::vector<Ray> rays;
    const Vec forward = scale(normalized(cam.direction), -1);
    const Vec eye = add(cam.target, scale(forward, -cam.distance));
    const Vec right = normalized(cross(forward, {0, 0, 1})), up = cross(right, forward);
    constexpr int width = 160, height = 90;
    const double extent = std::tan(36 * std::acos(-1.0) / 360);
    for (const Box& box : {whole, section})
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x) {
                const double u = (2 * (x + .5) / width - 1) * extent * width / height;
                const double w = (1 - 2 * (y + .5) / height) * extent;
                rays.push_back({eye, normalized(add(forward, add(scale(right, u), scale(up, w)))), box});
            }
    for (int k = 0; k < 3; ++k)
        for (int s : {-1, 1})
            for (int j = 0; j < 16; ++j)
                for (int i = 0; i < 16; ++i) {
                    Vec o{}, d{};
                    d[k] = s;
                    o[k] = s > 0 ? -1 : v.dims[k] + 1;
                    o[(k + 1) % 3] = v.dims[(k + 1) % 3] * (i + .5) / 16;
                    o[(k + 2) % 3] = v.dims[(k + 2) % 3] * (j + .5) / 16;
                    rays.push_back({o, d, whole});
                }
    // Starts on integer lattice points inside a section and crosses tied planes.
    for (int i = 0; i < 256; ++i) {
        Vec o{double((37 * i) % v.dims[0]), double((71 * i) % v.dims[1]), double((43 * i) % v.dims[2])};
        Vec d = normalized({(i & 1) ? 1. : -1., (i & 2) ? 1. : -1., (i & 4) ? 1. : -1.});
        rays.push_back({o, d, section, 128.0});
    }
    return rays;
}

template <bool sparse>
double timePass(const std::vector<Ray>& rays, const Volume& v, double& checksum) {
    Work unused;
    const auto start = std::chrono::steady_clock::now();
    for (const auto& r : rays) {
        Hit h = trace<false, sparse>(v, r, unused);
        checksum += h.material + .001 * h.t;
    }
    const auto finish = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(finish - start).count();
}

// Checks that both methods find the same hits and compares what they cost.
void compare(const Volume& vol, const Camera& cam) {
    const auto rays = workload(vol, cam);
    Work denseWork, sparseWork;
    uint64_t hits = 0;
    double maxError = 0;
    for (size_t i = 0; i < rays.size(); ++i) {
        Hit a = trace<true, false>(vol, rays[i], denseWork), b = trace<true, true>(vol, rays[i], sparseWork);
        double error = std::abs(a.t - b.t);
        if (a.material != b.material || a.cell != b.cell || error > 1e-7)
            throw std::runtime_error(cam.name + ": traversal disagreement at ray " + std::to_string(i));
        hits += (a.material != 0);
        maxError = std::max(maxError, error);
    }
    double checksum = 0;
    timePass<false>(rays, vol, checksum);
    timePass<true>(rays, vol, checksum);
    std::array<double, 5> denseMs{}, sparseMs{};
    for (int trial = 0; trial < 5; ++trial) {
        if (trial % 2 == 0) denseMs[trial] = timePass<false>(rays, vol, checksum);
        sparseMs[trial] = timePass<true>(rays, vol, checksum);
        if (trial % 2 == 1) denseMs[trial] = timePass<false>(rays, vol, checksum);
    }
    std::sort(denseMs.begin(), denseMs.end());
    std::sort(sparseMs.begin(), sparseMs.end());
    std::cout << cam.name << ',' << rays.size() << ',' << hits << ',' << denseWork.materials << ','
              << sparseWork.pages << ',' << sparseWork.materials << ',' << std::scientific << maxError << ','
              << std::fixed << std::setprecision(3) << denseMs[2] << ',' << sparseMs[2] << ',' << checksum
              << '\n';
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: benchmark directory_containing_bvx_files\n";
        return 2;
    }
    const std::array<Camera, 4> scenes{{
        {"heliostat", {120, 120, 119}, {.54, -.78, .32}, 390},
        {"abyss", {116, 93, 61}, {.44, -.90, .43}, 335},
        {"kiln", {111, 96, 60}, {.72, -1, .65}, 330},
        {"transit", {768, 448, 355}, {.31, -.92, .49}, 1890},
    }};
    try {
        std::cout
            << "scene,rays,hits,dense_material,sparse_page,sparse_material,max_t_error,dense_ms,sparse_ms,checksum\n";
        for (const auto& scene : scenes) {
            Volume volume(std::filesystem::path(argv[1]) / (scene.name + ".bvx"));
            compare(volume, scene);
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
