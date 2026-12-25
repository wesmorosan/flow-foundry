#pragma once
// The built-in experiments: solid voxels, injectors, wind and a camera.

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace flow {
using FlowPalette = std::array<std::array<std::uint8_t, 4>, 256>;

// Material colors as sRGB bytes, with emission in the fourth channel.
const FlowPalette& palette();

// Everything that defines an experiment.
struct Scene {
    FlowPalette colors = palette();
    int nx = 128, ny = 80, nz = 96;
    std::vector<std::uint8_t> solid, source;  // x + nx * (y + ny * z). Zero is air/off.
    // Source mask ID 1..3 indexes these arrays; index zero is reserved.
    std::array<std::array<float, 3>, 4> jetVelocity{};
    std::array<float, 4> jetDensity{}, jetTemperature{};
    float wind = 0.f;  // +X, cells per second
    std::array<float, 3> cameraEye{}, cameraTarget{};
    float verticalFov = 36.f;
    std::string name;
};

inline constexpr int sceneCount = 3;
// Only the Ember Loom has a removable keel. Its fixed mounts stay on the gantry.
Scene makeScene(int preset, bool deflector = true);
}  // namespace flow
