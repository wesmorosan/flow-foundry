// Command line of Flow Foundry: live window, image sequences and the comparison of both backends.

#include "scene.hpp"
#include "vox_import.hpp"
#include "gpu.hpp"
#include "render.hpp"
#include "live.hpp"
#include <algorithm>
#include <chrono>
#include <cctype>
#include <cstdlib>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace fs = std::filesystem;
using flowrender::Camera;
using flowrender::Vec3;
using Clock = std::chrono::steady_clock;
constexpr float pi = 3.14159265359f;
const char* modes[] = {"beauty", "thermal", "work", "speed"};

// Settings from the command line.
struct Options {
    std::string backend = "auto", model;
    fs::path directory, executableDirectory;
    int preset = 0, width = 720, height = 440, frames = 1, stride = 1, warmup = 0, iterations = 18,
        threads = 0;
    float orbit = 0, heat = 1, dt = .025f;
    std::optional<float> wind;
    std::vector<int> channels{0};
    bool verify = false, info = false, live = false, installed = true;
};
void usage() {
    std::cout << R"(Flow Foundry
  flow_foundry --live --backend auto
  flow_foundry --backend cuda --verify
  flow_foundry --preset ember --capture renders --frames 60 --stride 2 --mode pair
  flow_foundry --preset kiln --live
  flow_foundry --vox your-model.vox --live
Options
  --backend auto|cuda|cpu       auto prefers an available CUDA device
  --preset ember|crossdraft|counterflow|kiln
  --baffle installed|open        toggle the Ember Loom deflector at initialization
  --mode beauty|thermal|work|speed|pair|all    pair writes beauty and thermal
  --width W --height H --warmup N --frames N --stride N --orbit DEGREES
  --wind CELLS_PER_SECOND --heat MULTIPLIER --dt SECONDS --iterations N --threads N
  --info                        display CUDA availability
Capture writes PPM frames and a measured capture.csv. Run with an empty destination.
Live keys: 1 Ember Loom, 2 Crosswind Flume, 3 Counterflow Iris, 4 Fault Kiln,
space pause, period step, B/T/D/V channels, brackets wind,
minus/plus source heat, G restart with alternate deflector (Ember), H home, R restart, drag orbit and wheel zoom.
)";
}

// Reads and checks the command line.
Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; i++) {
        std::string k = argv[i];
        auto next = [&]() -> std::string {
            if (++i >= argc) throw std::runtime_error("Missing argument for " + k);
            return argv[i];
        };
        auto num = [&](int a, int b) {
            auto v = next();
            size_t p = 0;
            int x = std::stoi(v, &p);
            if (p != v.size() || x < a || x > b) throw std::runtime_error("Invalid " + k);
            return x;
        };
        auto real = [&](float a, float b) {
            auto v = next();
            size_t p = 0;
            float x = std::stof(v, &p);
            if (p != v.size() || !std::isfinite(x) || x < a || x > b)
                throw std::runtime_error("Invalid " + k);
            return x;
        };
        if (k == "--help" || k == "-h") {
            usage();
            std::exit(0);
        } else if (k == "--preset") {
            auto p = next();
            if (p == "ember" || p == "0")
                o.preset = 0;
            else if (p == "crossdraft" || p == "1")
                o.preset = 1;
            else if (p == "counterflow" || p == "2")
                o.preset = 2;
            else if (p == "kiln" || p == "3")
                o.preset = 3;
            else
                throw std::runtime_error("Unknown preset");
        } else if (k == "--baffle") {
            auto v = next();
            if (v != "installed" && v != "open") throw std::runtime_error("Expected installed or open");
            o.installed = v == "installed";
        } else if (k == "--mode") {
            auto m = next();
            if (m == "pair")
                o.channels = {0, 1};
            else if (m == "all")
                o.channels = {0, 1, 2, 3};
            else {
                int j = 0;
                for (; j < 4 && m != modes[j]; j++)
                    ;
                if (j == 4) throw std::runtime_error("Unknown view");
                o.channels = {j};
            }
        } else if (k == "--capture")
            o.directory = next();
        else if (k == "--backend")
            o.backend = next();
        else if (k == "--vox")
            o.model = next();
        else if (k == "--width")
            o.width = num(32, 4096);
        else if (k == "--height")
            o.height = num(32, 4096);
        else if (k == "--frames")
            o.frames = num(1, 100000);
        else if (k == "--stride")
            o.stride = num(1, 1000);
        else if (k == "--warmup")
            o.warmup = num(0, 100000);
        else if (k == "--iterations")
            o.iterations = num(1, 256);
        else if (k == "--threads")
            o.threads = num(1, 256);
        else if (k == "--orbit")
            o.orbit = real(-720, 720);
        else if (k == "--wind")
            o.wind = real(-40, 50);
        else if (k == "--heat")
            o.heat = real(0, 4);
        else if (k == "--dt")
            o.dt = real(.002f, .06f);
        else if (k == "--verify")
            o.verify = true;
        else if (k == "--info")
            o.info = true;
        else if (k == "--live")
            o.live = true;
        else
            throw std::runtime_error("Unknown option " + k);
    }
    if (o.backend != "auto" && o.backend != "cpu" && o.backend != "cuda")
        throw std::runtime_error("Unknown backend");
    if (!o.installed && (o.preset != 0 || !o.model.empty()))
        throw std::runtime_error("The movable deflector belongs to the Ember Loom preset");
    if (o.live && !o.directory.empty()) throw std::runtime_error("Choose live or capture");
    return o;
}

// Folder of the running program, used to find the bundled models.
fs::path executableFolder(const char* argv0) {
    std::error_code ec;
#if defined(_WIN32)
    std::wstring name(32768, L'\0');
    const DWORD n = GetModuleFileNameW(nullptr, name.data(), static_cast<DWORD>(name.size()));
    if (n && n < name.size()) return fs::path(name.substr(0, n)).parent_path();
#elif defined(__linux__)
    const auto self = fs::read_symlink("/proc/self/exe", ec);
    if (!ec) return self.parent_path();
#endif
    return fs::absolute(fs::path(argv0), ec).parent_path();
}

// Loads the chosen experiment or the VOX file named by the user.
flow::Scene sceneFor(const Options& o) {
    if (!o.model.empty()) return flow::loadVoxChamber(o.model);
    if (o.preset != 3) return flow::makeScene(o.preset, o.installed);
    const fs::path relative = fs::path("assets") / "models" / "kiln.vox";
    std::vector<fs::path> candidates{o.executableDirectory / relative};
    if (o.executableDirectory.filename() == "linux" &&
        o.executableDirectory.parent_path().filename() == "bin")
        candidates.push_back(o.executableDirectory.parent_path().parent_path() / relative);
    candidates.push_back(relative);
    for (const auto& file : candidates) {
        std::error_code ec;
        if (fs::is_regular_file(file, ec)) {
            auto scene = flow::loadVoxChamber(file);
            scene.name = "Fault Kiln";
            return scene;
        }
    }
    throw std::runtime_error("Fault Kiln needs assets/models/kiln.vox in the extracted project");
}

// Combines the scene's injectors with the settings from the command line.
flow::Params paramsFor(const Options& o, const flow::Scene& s) {
    flow::Params p;
    p.dt = o.dt;
    p.iterations = o.iterations;
    p.wind = o.wind.value_or(s.wind);
    for (int i = 0; i < 3; i++) {
        auto v = s.jetVelocity[i + 1];
        p.jets[i] = {v[0], v[1], v[2], s.jetDensity[i + 1], s.jetTemperature[i + 1] * o.heat};
    }
    return p;
}

// One simulation with either backend, and what is needed to render it.
struct Engine {
    flow::Scene scene;
    flow::Params params;
    std::unique_ptr<flow::CpuSim> cpu;
    std::unique_ptr<flow::GpuEngine> gpu;
    flowrender::RenderCache cache;
    flowrender::RenderGrid grid;
    Camera camera{};
    std::string backend;
    float time = 0;
    int steps = 0, cached = -1;
    Engine(flow::Scene s, const Options& o, bool useCuda) : scene(std::move(s)), params(paramsFor(o, scene)) {
        if (useCuda) {
            gpu = std::make_unique<flow::GpuEngine>(scene, params);
            backend = gpu->deviceName();
        } else {
            cpu = std::make_unique<flow::CpuSim>(flow::Grid{scene.nx, scene.ny, scene.nz}, scene.solid.data(),
                                                 scene.source.data(), params);
            backend = "CPU reference";
        }
        home();
        camera.mode = o.channels.front();
    }
    void home() {
        auto e = scene.cameraEye, t = scene.cameraTarget;
        camera.eye = {e[0], e[1], e[2]};
        camera.target = {t[0], t[1], t[2]};
        camera.sun = flowrender::unit({-.52f, -.59f, .86f});
        camera.fov = scene.verticalFov;
        camera.exposure = 1;
    }
    void orbit(float az, float el, float zoom) {
        auto v = camera.eye - camera.target;
        float radius = std::sqrt(flowrender::dot(v, v));
        float a = std::atan2(v.y, v.x) + az;
        float e = std::clamp(std::asin(v.z / radius) + el, -1.30f, 1.42f);
        radius = std::clamp(radius * zoom, 15.f, 530.f);
        camera.eye =
            camera.target + Vec3{std::cos(a) * std::cos(e), std::sin(a) * std::cos(e), std::sin(e)} * radius;
    }
    void set() {
        if (cpu)
            cpu->params() = params;
        else
            gpu->setParams(params);
    }
    void step() {
        if (cpu)
            cpu->step(time);
        else
            gpu->step(time);
        steps++;
        time = steps * params.dt;
    }
    void wait() {
        if (gpu) gpu->synchronize();
    }
    std::vector<uint8_t> image(int w, int h) {
        if (gpu) return gpu->render(camera, w, h);
        if (cached != steps) {
            grid = {scene.nx,
                    scene.ny,
                    scene.nz,
                    scene.solid.data(),
                    reinterpret_cast<const uint8_t*>(&scene.colors),
                    cpu->cells().data(),
                    nullptr,
                    nullptr};
            flowrender::buildCache(grid, cache, camera.sun);
            cached = steps;
        }
        std::vector<uint8_t> rgb(size_t(w) * h * 3);
        flowrender::renderCPU(grid, camera, w, h, rgb.data());
        return rgb;
    }
};

// Writes a binary PPM image.
void save(const fs::path& path, int w, int h, const std::vector<uint8_t>& rgb) {
    std::ofstream out(path, std::ios::binary);
    out << "P6\n" << w << " " << h << "\n255\n";
    out.write(reinterpret_cast<const char*>(rgb.data()), rgb.size());
    if (!out) throw std::runtime_error("Cannot write " + path.string());
}

// Milliseconds since start.
double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Renders a sequence of frames and logs the timing of each one.
void capture(const Options& o, Engine& e) {
    if (fs::exists(o.directory) && !fs::is_empty(o.directory))
        throw std::runtime_error("Capture directory must be empty");
    fs::create_directories(o.directory);
    std::ofstream csv(o.directory / "capture.csv");
    csv << "frame,step,sim_seconds,step_ms,render_ms,active_smoke_cells,peak_density,peak_temperature\n";
    for (int i = 0; i < o.warmup; i++) e.step();
    e.wait();
    for (int i = 0; i < o.frames; i++) {
        auto t = Clock::now();
        if (i)
            for (int j = 0; j < o.stride; j++) e.step();
        e.wait();
        double stepMS = ms(t), rt = 0;
        e.home();
        float progress = o.frames > 1 ? float(i) / (o.frames - 1) : .5f;
        e.orbit(o.orbit * (progress - .5f) * pi / 180.f, 0, 1);
        for (int mode : o.channels) {
            e.camera.mode = mode;
            t = Clock::now();
            auto pixels = e.image(o.width, o.height);
            rt += ms(t);
            std::ostringstream name;
            name << modes[mode] << "-" << std::setfill('0') << std::setw(5) << i << ".ppm";
            save(o.directory / name.str(), o.width, o.height, pixels);
        }
        // Capture statistics explicitly read back the state. Live presentation reads only RGB.
        std::vector<flow::Cell> host;
        if (e.gpu) host = e.gpu->readState();
        auto& cells = e.cpu ? e.cpu->cells() : host;
        int active = 0;
        float peak = 0, temp = 0;
        for (const auto& c : cells) {
            active += (c.density > .01f);
            peak = std::max(peak, c.density);
            temp = std::max(temp, c.temperature);
        }
        csv << i << ',' << e.steps << ',' << e.time << ',' << stepMS << ',' << rt << ',' << active << ','
            << peak << ',' << temp << '\n';
        csv.flush();
        if (i % 20 == 0)
            std::cerr << e.scene.name << " frame " << i + 1 << "/" << o.frames << " | " << active
                      << " smoke cells\n";
    }
    if (!csv) throw std::runtime_error("Failed to write capture statistics");
}

// Runs both backends for eight steps and compares every cell and a rendered image.
int verify(const Options& o) {
    std::string reason;
    if (!flow::cudaAvailable(&reason))
        throw std::runtime_error("CUDA verification needs an NVIDIA device: " + reason);
    auto s = sceneFor(o);
    Engine a(s, o, false), b(s, o, true);
    for (int i = 0; i < 8; i++) {
        a.step();
        b.step();
    }
    auto g = b.gpu->readState();
    auto& c = a.cpu->cells();
    double sq = 0;
    float maxErr = 0;
    for (size_t i = 0; i < c.size(); i++) {
        const float u[] = {c[i].u, c[i].v, c[i].w, c[i].density, c[i].temperature},
                    v[] = {g[i].u, g[i].v, g[i].w, g[i].density, g[i].temperature};
        for (int j = 0; j < 5; j++) {
            float x = std::abs(u[j] - v[j]);
            if (!std::isfinite(x)) throw std::runtime_error("Non-finite device difference");
            sq += x * x;
            maxErr = std::max(maxErr, x);
        }
    }
    double rms = std::sqrt(sq / (5 * g.size()));
    auto im = a.image(320, 192), dev = b.image(320, 192);
    double img = 0;
    for (size_t i = 0; i < im.size(); i++) {
        int diff = int(im[i]) - dev[i];
        img += diff * diff;
    }
    img = std::sqrt(img / im.size());
    std::cout << "field RMS " << rms << " | max " << maxErr << " | image RMS " << img << " code values\n";
    if (rms > 0.003 || maxErr > 0.2 || img > 2) throw std::runtime_error("Parity tolerance exceeded");
    return 0;
}
int main(int argc, char** argv) {
    try {
        Options o = parse(argc, argv);
        o.executableDirectory = executableFolder(argv[0]);
#ifdef _OPENMP
        omp_set_num_threads(o.threads ? o.threads : std::max(1, std::min(12, omp_get_max_threads())));
#endif
        std::string reason;
        bool available = false;
        if (o.backend != "cpu" || o.info) available = flow::cudaAvailable(&reason);
        if (o.info) {
            std::cout << (available ? "CUDA device available" : reason) << "\n";
            return 0;
        }
        if (o.verify) return verify(o);
        if (o.backend == "cuda" && !available) throw std::runtime_error(reason);
        bool useCuda = o.backend != "cpu" && available;
        auto create = [&](const Options& options) {
            return std::make_unique<Engine>(sceneFor(options), options, useCuda);
        };
        auto e = create(o);
        std::cerr << e->scene.name << " | " << e->backend << " | " << e->scene.nx << " x " << e->scene.ny
                  << " x " << e->scene.nz << "\n";
        if (!o.directory.empty()) {
            capture(o, *e);
            return 0;
        }
        for (int i = 0; i < o.warmup; i++) e->step();
        LiveSession window{};
        window.width = o.width;
        window.height = o.height;
        window.render = [&](bool advance) {
            if (advance) e->step();
            return e->image(o.width, o.height);
        };
        std::string notice;
        auto switchScene = [&](Options next) {
            try {
                auto replacement = create(next);
                e = std::move(replacement);
                o = std::move(next);
                notice.clear();
            } catch (const std::exception& failure) {
                notice = failure.what();
                std::cerr << notice << '\n';
            }
        };
        window.command = [&](char key) {
            key = char(std::tolower(static_cast<unsigned char>(key)));
            if (key >= '1' && key <= '4') {
                Options next = o;
                next.preset = key - '1';
                next.model.clear();
                next.wind.reset();
                next.heat = 1;
                next.installed = true;
                switchScene(std::move(next));
            } else if (key == 'g' && o.preset == 0 && o.model.empty()) {
                Options next = o;
                next.installed = !o.installed;
                switchScene(std::move(next));
            } else if (key == 'r')
                switchScene(o);
            else if (key == 'h')
                e->home();
            else if (key == '.')
                e->step();
            else if (key == 'b' || key == 't' || key == 'd' || key == 'v')
                e->camera.mode = key == 'b' ? 0 : (key == 't' ? 1 : (key == 'd' ? 2 : 3));
            else if (key == '[' || key == ']') {
                o.wind = std::clamp(e->params.wind + (key == '[' ? -2.f : 2.f), -40.f, 50.f);
                e->params.wind = *o.wind;
                e->set();
            } else if (key == '+' || key == '=' || key == '-') {
                o.heat = std::clamp(o.heat + (key == '-' ? -.2f : .2f), 0.f, 4.f);
                e->params = paramsFor(o, e->scene);
                e->set();
            }
        };
        window.orbit = [&](float a, float b, float z) { e->orbit(a, b, z); };
        window.status = [&]() {
            std::ostringstream s;
            if (!notice.empty()) s << notice << "  |  ";
            s << e->scene.name << "  |  " << e->backend << "  |  " << modes[e->camera.mode]
              << (o.preset == 0 && o.model.empty()
                      ? (o.installed ? "  |  deflector in" : "  |  deflector out")
                      : "")
              << "  |  t " << std::fixed << std::setprecision(2) << e->time << " s  |  wind "
              << e->params.wind << "  |  heat " << o.heat;
            return s.str();
        };
        return liveWindow(window);
    } catch (const std::exception& e) {
        std::cerr << "Flow Foundry: " << e.what() << "\n";
        return 1;
    }
}
