// Export paired X-Z sections from the same deterministic solver used by Flow Foundry.
#include "../sim.hpp"
#include "../scene.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
constexpr int steps = 220;
constexpr int sectionY = 43;
constexpr float dt = .025f;

// Runs the experiment for the length of the study.
flow::CpuSim simulate(const flow::Scene& scene) {
    flow::Params p;
    p.dt = dt;
    p.iterations = 18;
    p.wind = scene.wind;
    for (int id = 1; id <= 3; ++id) {
        const auto v = scene.jetVelocity[id];
        p.jets[id - 1] = {v[0], v[1], v[2], scene.jetDensity[id], scene.jetTemperature[id]};
    }
    flow::CpuSim sim({scene.nx, scene.ny, scene.nz}, scene.solid.data(), scene.source.data(), p);
    for (int n = 0; n < steps; ++n) {
        sim.step(n * p.dt);
        if ((n + 1) % 55 == 0) std::cerr << "Integrated step " << n + 1 << '\n';
    }
    return sim;
}

// Writes one cell of the section, with velocities averaged to the cell center.
void writeSample(std::ostream& out, const flow::Scene& scene, const flow::CpuSim& sim, int x, int z) {
    const auto& a = sim.cells();
    const auto g = sim.grid();
    const int i = g.index(x, sectionY, z);
    // MAC storage uses positive faces. Average adjacent faces to cell centers.
    const float u = .5f * (a[i].u + (x ? a[i - 1].u : scene.wind));
    const float w = .5f * (a[i].w + (z ? a[i - g.nx * g.ny].w : 0.f));
    out << ',' << int(scene.solid[i]) << ',' << a[i].density << ',' << u << ',' << w;
}

// Runs the pair of simulations and exports the same section from both.
void capture(const char* path) {
    const auto installed = flow::makeScene(0, true);
    const auto open = flow::makeScene(0, false);
    if (installed.source != open.source || installed.jetVelocity != open.jetVelocity ||
        installed.jetDensity != open.jetDensity || installed.jetTemperature != open.jetTemperature ||
        installed.wind != open.wind)
        throw std::runtime_error("Source conditions differ between runs");
    std::cerr << "Baffle installed\n";
    const auto a = simulate(installed);
    std::cerr << "Baffle withdrawn\n";
    const auto b = simulate(open);
    const auto g = a.grid();
    double absSum = 0, baseline = 0, maxDelta = 0;
    int overlap = 0;
    // Same 3D wake region as tests/sim_regression.cpp. Excluding either solid
    // removes the trivial difference caused by replacing the keel with air.
    for (int z = 43; z <= 70; ++z)
        for (int y = 27; y <= 61; ++y)
            for (int x = 44; x <= 84; ++x) {
                const int i = g.index(x, y, z);
                if (installed.solid[i] || open.solid[i]) continue;
                const double delta = std::abs(double(a.cells()[i].density) - b.cells()[i].density);
                absSum += delta;
                maxDelta = std::max(maxDelta, delta);
                baseline += b.cells()[i].density;
                ++overlap;
            }
    std::ofstream out(path);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << std::setprecision(10) << "# steps=" << steps << ",dt=" << dt << ",y_index=" << sectionY << '\n'
        << "# wake_cells=" << overlap << ",sum_abs_diff=" << absSum << ",sum_open_density=" << baseline
        << ",max_abs_diff=" << maxDelta << '\n'
        << "x,z,material_installed,rho_installed,u_installed,w_installed,"
           "material_open,rho_open,u_open,w_open\n";
    for (int z = 0; z < g.nz; ++z)
        for (int x = 0; x < g.nx; ++x) {
            out << x << ',' << z;
            writeSample(out, installed, a, x, z);
            writeSample(out, open, b, x, z);
            out << '\n';
        }
    std::cout << overlap << " shared fluid cells in 3D wake; relative density L1 = " << absSum << " / "
              << baseline << " = " << absSum / baseline << '\n';
}
}  // namespace
int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: sample_section output.csv\n";
        return 2;
    }
    try {
        capture(argv[1]);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
