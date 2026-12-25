// Regression test of the solver: stability, impermeable walls, pressure projection and the baffle experiment.

#include "scene.hpp"
#include "sim.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

// Standalone from flow/: c++ -std=c++17 -O3 -fopenmp -I. tests/sim_regression.cpp scene.cpp sim_cpu.cpp -o
// flow_sim_tests
namespace {

// Fails the test with a message.
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

// Solver settings for a scene.
flow::Params parameters(const flow::Scene& scene) {
    flow::Params p;
    p.wind = scene.wind;
    for (int j = 0; j < 3; ++j) {
        const auto& v = scene.jetVelocity[j + 1];
        p.jets[j] = {v[0], v[1], v[2], scene.jetDensity[j + 1], scene.jetTemperature[j + 1]};
    }
    return p;
}

// Root mean square of the divergence over all cells.
double divergenceRMS(flow::Grid g, const std::vector<uint8_t>& solid, const std::vector<flow::Cell>& cells,
                     float wind) {
    double sum = 0;
    for (int i = 0; i < g.size(); ++i) {
        double d = flow::divergenceCell(g, i, solid.data(), cells.data(), wind);
        sum += d * d;
    }
    return std::sqrt(sum / g.size());
}

// Simulates a scene, checks the result and optionally returns its density field.
std::vector<float> run(const flow::Scene& s, int steps, bool retainDensity) {
    flow::Grid g{s.nx, s.ny, s.nz};
    const flow::Params p = parameters(s);
    flow::CpuSim sim(g, s.solid.data(), s.source.data(), p);
    double before;
    {
        std::vector<flow::Cell> predictor(g.size());
        for (int i = 0; i < g.size(); ++i)
            predictor[i] =
                flow::advectCell(g, i, s.solid.data(), s.source.data(), sim.cells().data(), p, 0.f);
        before = divergenceRMS(g, s.solid, predictor, p.wind);
    }
    sim.step(0.f);
    const double after = divergenceRMS(g, s.solid, sim.cells(), p.wind);
    require(before > 0.f && after < before * .80,
            "Pressure projection failed to reduce first-step divergence.");
    for (int step = 1; step < steps; ++step) sim.step(step * p.dt);

    std::vector<float> density(retainDensity ? g.size() : 0);
    int activeAwayFromInlets = 0;
    float peakHeat = 0, peakDensity = 0;
    for (int z = 0; z < g.nz; ++z)
        for (int y = 0; y < g.ny; ++y)
            for (int x = 0; x < g.nx; ++x) {
                const int i = g.index(x, y, z);
                const auto& c = sim.cells()[i];
                require(std::isfinite(c.u + c.v + c.w + c.density + c.temperature),
                        "Non-finite simulation state.");
                require(c.density >= 0 && c.temperature >= 0, "Negative smoke density or temperature.");
                if (s.solid[i])
                    require(c.u == 0 && c.v == 0 && c.w == 0 && c.density == 0 && c.temperature == 0,
                            "Solid cell acquired fluid state.");
                if (x + 1 < g.nx && s.solid[i + 1]) require(c.u == 0, "Flux through a solid X face.");
                if (y + 1 == g.ny || s.solid[i + g.nx])
                    require(c.v == 0, "Flux through a solid or closed Y face.");
                if (z + 1 < g.nz && s.solid[i + g.nx * g.ny])
                    require(c.w == 0, "Flux through a solid Z face.");
                if (!s.source[i] && c.density > .025f) ++activeAwayFromInlets;
                peakHeat = std::max(peakHeat, c.temperature);
                peakDensity = std::max(peakDensity, c.density);
                if (retainDensity) density[i] = c.density;
            }
    require(activeAwayFromInlets > 500 && peakHeat > .3f && peakDensity > .3f, "A plume failed to form.");
    std::cout << s.name << " | " << steps << " steps | first-step divergence RMS " << before << " -> "
              << after << " | smoke cells away from inlets " << activeAwayFromInlets << " | peak density "
              << peakDensity << " | peak temperature " << peakHeat << '\n';
    return density;
}

// The two halves of the baffle experiment may differ only in the wedge, and the smoke has to react to it.
void deflectorTest() {
    const auto closed = flow::makeScene(0, true), open = flow::makeScene(0, false);
    require(closed.source == open.source && closed.jetVelocity == open.jetVelocity &&
                closed.jetDensity == open.jetDensity && closed.jetTemperature == open.jetTemperature &&
                closed.wind == open.wind,
            "Baffle study changed its source conditions.");
    // Three seconds allows the central jet to strike the suspended deflector.
    constexpr int steps = 120;
    const auto closedDensity = run(closed, steps, true);
    const auto openDensity = run(open, steps, true);
    double difference = 0, baseline = 0, largest = 0;
    int changedSolids = 0, wakeCells = 0;
    for (int z = 0; z < closed.nz; ++z)
        for (int y = 0; y < closed.ny; ++y)
            for (int x = 0; x < closed.nx; ++x) {
                const int i = x + closed.nx * (y + closed.ny * z);
                if (closed.solid[i] != open.solid[i]) ++changedSolids;
                if (closed.solid[i] || open.solid[i] || x < 44 || x > 84 || y < 27 || y > 61 || z < 43 ||
                    z > 70)
                    continue;
                const double delta = std::abs(closedDensity[i] - openDensity[i]);
                difference += delta;
                largest = std::max(largest, delta);
                baseline += openDensity[i];
                ++wakeCells;
            }
    require(changedSolids > 0 && baseline > 10 && difference > .02 * baseline && largest > .05,
            "Flow outside the deflector did not respond to its removal.");
    std::cout << "Keel present vs withdrawn | changed solid cells " << changedSolids
              << " | common-air wake cells " << wakeCells << " | relative density L1 "
              << difference / baseline << " | peak absolute density difference " << largest << '\n';
}
}  // namespace
int main() {
    try {
        std::cout << std::fixed << std::setprecision(5);
        deflectorTest();
        for (int preset = 1; preset < flow::sceneCount; ++preset) run(flow::makeScene(preset), 80, false);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
