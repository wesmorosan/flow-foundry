// Reader for MagicaVoxel files. The input is untrusted, so every length is checked before it is used.

#include "vox_import.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <vector>

namespace {
using Bytes = std::vector<uint8_t>;

// Reads a little-endian 32-bit integer.
uint32_t integer(const Bytes& data, size_t i) {
    if (i > data.size() || data.size() - i < 4) throw std::runtime_error("Truncated VOX integer");
    return uint32_t(data[i]) | (uint32_t(data[i + 1]) << 8) | (uint32_t(data[i + 2]) << 16) |
           (uint32_t(data[i + 3]) << 24);
}

// Reads a length-prefixed string and moves pos behind it.
std::string word(const Bytes& bytes, size_t& pos, size_t end) {
    if (pos > end || end - pos < 4) throw std::runtime_error("Truncated VOX dictionary");
    size_t n = integer(bytes, pos);
    pos += 4;
    if (n > end - pos) throw std::runtime_error("Invalid VOX dictionary string");
    std::string result(reinterpret_cast<const char*>(bytes.data() + pos), n);
    pos += n;
    return result;
}
}  // namespace

namespace flow {

// Places the model in a flow chamber. Throws when the file is damaged or does not fit.
Scene loadVoxChamber(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) throw std::runtime_error("Cannot open VOX model: " + path.u8string());
    const auto len = input.tellg();
    if (len < 20 || len > 128 * 1024 * 1024)
        throw std::runtime_error("Expected a single VOX model under 128 MiB");
    Bytes d(static_cast<size_t>(len));
    input.seekg(0);
    input.read(reinterpret_cast<char*>(d.data()), len);
    if (!input || std::memcmp(d.data(), "VOX ", 4) || std::memcmp(d.data() + 8, "MAIN", 4))
        throw std::runtime_error("Expected a MagicaVoxel MAIN container");
    Scene s;
    std::array<unsigned, 3> dims{};
    std::array<float, 256> strength{};
    std::array<bool, 256> emits{};
    size_t points = 0, count = 0;
    unsigned models = 0;
    const size_t first = 20ull + integer(d, 12), end = first + integer(d, 16);
    if (end > d.size()) throw std::runtime_error("Truncated VOX model");
    bool hasPalette = false;
    for (size_t p = first; p < end;) {
        if (end - p < 12) throw std::runtime_error("Truncated VOX chunk");
        std::string id(reinterpret_cast<const char*>(d.data() + p), 4);
        size_t body = p + 12, limit = body + integer(d, p + 4), next = limit + integer(d, p + 8);
        if (next > end) throw std::runtime_error("Bad VOX chunk bounds");
        if (id == "SIZE" && limit - body == 12)
            for (int j = 0; j < 3; j++) dims[j] = integer(d, body + 4 * j);
        if (id == "XYZI") {
            ++models;
            if (limit - body < 4) throw std::runtime_error("Bad XYZI");
            count = integer(d, body);
            points = body + 4;
            if (count > (limit - points) / 4) throw std::runtime_error("Truncated XYZI records");
        }
        if (id == "RGBA" && limit - body == 1024) {
            hasPalette = true;
            for (int j = 1; j < 256; j++)
                s.colors[j] = {d[body + (j - 1) * 4], d[body + (j - 1) * 4 + 1], d[body + (j - 1) * 4 + 2],
                               0};
        }
        if (id == "MATL" && limit - body >= 8) {
            uint32_t idx = integer(d, body), entries = integer(d, body + 4);
            size_t cur = body + 8;
            if (idx < 256)
                for (uint32_t j = 0; j < entries; j++) {
                    auto k = word(d, cur, limit), v = word(d, cur, limit);
                    if (k == "_type") emits[idx] = v == "_emit";
                    if (k == "_emit") strength[idx] = std::stof(v);
                }
        }
        p = next;
    }
    if (models != 1 || !count || !hasPalette ||
        !std::all_of(dims.begin(), dims.end(), [](unsigned n) { return n > 0 && n <= 256; }))
        throw std::runtime_error("Import expects one nonempty VOX model with SIZE, XYZI and RGBA");
    for (int i = 1; i < 256; i++)
        if (emits[i]) s.colors[i][3] = uint8_t(std::clamp(std::max(.5f, strength[i]) * 64, 1.f, 255.f));

    // Fit into a chamber and reserve clear headroom for the simulated exhaust.
    float scale = std::min({(s.nx - 10.f) / dims[0], (s.ny - 8.f) / dims[1], (s.nz * .68f) / dims[2]});
    float ox = (s.nx - dims[0] * scale) * .5f, oy = (s.ny - dims[1] * scale) * .5f;
    Bytes sourceVolume(static_cast<size_t>(dims[0]) * dims[1] * dims[2]);
    for (size_t n = 0; n < count; n++) {
        const auto* v = d.data() + points + 4 * n;
        if (v[0] >= dims[0] || v[1] >= dims[1] || v[2] >= dims[2])
            throw std::runtime_error("Voxel outside SIZE");
        sourceVolume[v[0] + dims[0] * (v[1] + dims[1] * v[2])] = v[3];
    }
    auto cell = [&](int x, int y, int z) { return x + s.nx * (y + s.ny * z); };
    s.solid.assign(s.nx * s.ny * s.nz, 0);
    s.source.assign(s.solid.size(), 0);
    for (int z = 2; z < s.nz; z++)
        for (int y = 0; y < s.ny; y++)
            for (int x = 0; x < s.nx; x++) {
                int i = int(std::floor((x + .5f - ox) / scale)), j = int(std::floor((y + .5f - oy) / scale)),
                    k = int(std::floor((z - 1.5f) / scale));
                if (i >= 0 && j >= 0 && k >= 0 && unsigned(i) < dims[0] && unsigned(j) < dims[1] &&
                    unsigned(k) < dims[2])
                    s.solid[cell(x, y, z)] = sourceVolume[i + dims[0] * (j + dims[1] * k)];
            }
    // Inject only above the top visible surface in a column so smoke has an outlet.
    struct Outlet {
        int x, y, z;
        float brightness;
    };
    std::vector<Outlet> outlets;
    for (int y = 1; y < s.ny - 1; y++)
        for (int x = 1; x < s.nx - 1; x++)
            for (int z = s.nz - 3; z >= 0; --z) {
                auto mat = s.solid[cell(x, y, z)];
                if (!mat) continue;
                float center = 1.f - std::hypot((x - s.nx * .5f) / s.nx, (y - s.ny * .5f) / s.ny);
                outlets.push_back({x, y, z + 1, float(s.colors[mat][3]) + center});
                break;
            }
    if (outlets.empty()) throw std::runtime_error("No solid cells after resampling VOX");
    std::stable_sort(outlets.begin(), outlets.end(),
                     [](const Outlet& a, const Outlet& b) { return a.brightness > b.brightness; });
    std::vector<Outlet> selected;
    for (const auto& o : outlets) {
        bool far = true;
        for (const auto& p : selected)
            if (std::hypot(float(o.x - p.x), float(o.y - p.y)) < 14) far = false;
        if (!far) continue;
        selected.push_back(o);
        int jet = int(selected.size());
        for (int z = o.z; z < std::min(s.nz - 1, o.z + 3); z++)
            for (int y = std::max(0, o.y - 3); y <= std::min(s.ny - 1, o.y + 3); y++)
                for (int x = std::max(0, o.x - 3); x <= std::min(s.nx - 1, o.x + 3); x++)
                    if ((x - o.x) * (x - o.x) + (y - o.y) * (y - o.y) <= 10 && !s.solid[cell(x, y, z)])
                        s.source[cell(x, y, z)] = uint8_t(jet);
        if (selected.size() == 3) break;
    }
    for (int j = 1; j <= 3; j++) {
        s.jetVelocity[j] = {float(3 * (j - 2)), 1.f, 31.f};
        s.jetDensity[j] = 1.7f;
        s.jetTemperature[j] = 1.35f;
    }
    s.wind = 3.0f;
    s.name = path.stem().u8string();
    s.cameraEye = {146.f, -145.f, 110.f};
    s.cameraTarget = {64.f, 40.f, 36.f};
    s.verticalFov = 32.f;
    return s;
}
}  // namespace flow
