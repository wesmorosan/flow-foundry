// Builds the experiments from simple parts. All measurements are in voxels, with z pointing up.

#include "scene.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace flow {
const FlowPalette& palette() {
    static const FlowPalette p = [] {
        FlowPalette a{};
        const std::uint8_t swatches[][4] = {
            {0, 0, 0, 0},        {24, 33, 38, 0},     {39, 53, 60, 0},      {54, 70, 76, 0},
            {38, 83, 84, 0},     {65, 121, 117, 0},   {88, 102, 105, 0},    {140, 151, 145, 0},
            {175, 170, 146, 0},  {232, 222, 193, 0},  {109, 64, 44, 0},     {181, 108, 61, 0},
            {230, 166, 78, 0},   {140, 58, 43, 0},    {223, 98, 53, 0},     {25, 51, 60, 0},
            {67, 128, 135, 0},   {72, 58, 55, 0},     {124, 87, 68, 0},     {212, 165, 110, 0},
            {220, 183, 95, 0},   {47, 56, 59, 0},     {105, 232, 224, 100}, {255, 114, 39, 170},
            {255, 214, 138, 85}, {255, 179, 93, 130}, {114, 145, 151, 0},   {105, 64, 51, 0}};
        for (size_t i = 0; i < sizeof(swatches) / sizeof(*swatches); ++i)
            std::copy_n(swatches[i], 4, a[i].begin());
        return a;
    }();
    return p;
}

namespace {
using P = std::array<double, 3>;
P add(P a, P b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
P mul(P a, double k) { return {k * a[0], k * a[1], k * a[2]}; }
P sub(P a, P b) { return add(a, mul(b, -1)); }
double dot(P a, P b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
P cross(P a, P b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
P unit(P a) { return mul(a, 1 / std::sqrt(dot(a, a))); }
constexpr double pi = 3.14159265358979323846;

// Paints parts into the solid and source masks. Later parts overwrite earlier ones.
class Builder {
public:
    Scene s;

    Builder() {
        s.solid.resize(size_t(s.nx) * s.ny * s.nz);
        s.source.resize(s.solid.size());
    }
    size_t index(int x, int y, int z) const { return (size_t(z) * s.ny + y) * s.nx + x; }

    // Only visit the bounded region of each authored part. Tests use cell centers.
    template <class F>
    void region(P low, P high, F paint) {
        const int lo[3]{std::max(0, int(std::floor(low[0]))), std::max(0, int(std::floor(low[1]))),
                        std::max(0, int(std::floor(low[2])))};
        const int hi[3]{std::min(s.nx, int(std::ceil(high[0]))), std::min(s.ny, int(std::ceil(high[1]))),
                        std::min(s.nz, int(std::ceil(high[2])))};
        for (int z = lo[2]; z < hi[2]; ++z)
            for (int y = lo[1]; y < hi[1]; ++y)
                for (int x = lo[0]; x < hi[0]; ++x) paint(P{x + .5, y + .5, z + .5}, s.solid[index(x, y, z)]);
    }
    void box(int x0, int y0, int z0, int x1, int y1, int z1, int m) {
        region({double(x0), double(y0), double(z0)}, {double(x1), double(y1), double(z1)},
               [m](P, std::uint8_t& a) { a = std::uint8_t(m); });
    }
    void tube(P a, P b, double radius, int material) {
        P axis = sub(b, a), lo{}, hi{};
        double inv = 1 / dot(axis, axis);
        for (int k = 0; k < 3; ++k) {
            lo[k] = std::min(a[k], b[k]) - radius;
            hi[k] = std::max(a[k], b[k]) + radius;
        }
        region(lo, hi, [&](P v, std::uint8_t& m) {
            P d = sub(v, a);
            double t = std::clamp(dot(d, axis) * inv, 0., 1.);
            P ortho = sub(d, mul(axis, t));
            if (dot(ortho, ortho) <= radius * radius) m = std::uint8_t(material);
        });
    }
    void pipe(P a, P b, double radius, int material, int band, double pitch = 10.0) {
        P dir = unit(sub(b, a));
        tube(a, b, radius, material);
        double length = std::sqrt(dot(sub(b, a), sub(b, a)));
        for (double t = 2; t < length - 1; t += pitch)
            tube(add(a, mul(dir, t)), add(a, mul(dir, t + .8)), radius + .65, band);
    }
    void deck() {
        region({3, 6, 1}, {126, 75, 8}, [&](P p, std::uint8_t& m) {
            auto [x, y, z] = p;
            double chamfer = std::max(0., 8. - std::min(x - 3., 126. - x));
            if (y < 6 + chamfer || y > 75 - chamfer * .6) return;
            if (z < 3.1) {
                m = 2;
                return;
            }
            if (z < 5.4) {
                m = (y < 8.5 || x < 6 || x > 123) ? 11 : 3;
                return;
            }
            int gx = int(x), gy = int(y);
            bool seam = gx % 15 == 0 || gy % 12 == 0;
            m = seam ? 2 : ((gx / 15 + gy / 12) % 3 == 0 ? 6 : 3);
            // Through-slots in the service trench expose the lower copper subdeck.
            if (y >= 15 && y < 20 && x > 17 && x < 111) m = gx % 5 < 2 ? 0 : 7;
            if ((y < 8.7 || y > 71.5) && gx % 14 < 6) m = 12;
        });
        // Service pipes inset below the slotted trench.
        pipe({16, 16, 5.1}, {112, 16, 5.1}, 1.12, 11, 8, 17);
        for (int x = 14; x < 120; x += 16) {
            box(x, 7, 3, x + 4, 10, 5, 8);
            box(x + 1, 7, 3, x + 3, 8, 4, 22);
        }
    }
    void ladder(int x, int y, int z0, int z1) {
        box(x, y, z0, x + 1, y + 1, z1 + 2, 12);
        box(x + 5, y, z0, x + 6, y + 1, z1 + 2, 12);
        for (int z = z0; z < z1; z += 4) box(x, y, z, x + 6, y + 1, z + 1, 7);
    }
    void walk(int x0, int y0, int z, int x1, int y1, bool frontRail) {
        box(x0, y0, z - 2, x1, y1, z, 3);
        for (int x = x0; x < x1; ++x)
            if ((x - x0) % 4 != 2) box(x, y0, z, x + 1, y1, z + 1, 7);
        box(x0, y1 - 1, z, x1, y1, z + 1, 12);
        if (frontRail) box(x0, y0, z, x1, y0 + 1, z + 1, 12);
        for (int y : {y0, y1 - 1}) {
            if (y == y0 && !frontRail) continue;
            box(x0, y, z + 6, x1, y + 1, z + 7, 12);
            for (int x = x0; x < x1; x += 8) box(x, y, z, x + 1, y + 1, z + 7, 6);
        }
        for (int x = x0 + 1; x < x1 - 1; x += 12) {
            tube({double(x), double(y1 - 1), double(z - 8)}, {double(x), double(y0 + 1), double(z - 1)}, 1,
                 10);
        }
    }
    void exchanger(int x, int y, int w, int depth, int zTop, int accent) {
        box(x, y, 7, x + w, y + depth, zTop, 2);
        // An electrically isolated bank of horizontal copper fins on a dark core.
        for (int z = 12; z < zTop - 3; z += 3) {
            box(x - 1, y - 1, z, x + w + 1, y + depth, z + 1, 11);
            box(x, y - 2, z, x + w, y - 1, z + 1, (z % 9 == 0) ? 12 : 10);
        }
        for (int xx : {x, x + w - 2}) {
            box(xx, y - 2, 8, xx + 2, y, zTop, 6);
            box(xx, y - 3, zTop - 4, xx + 2, y - 2, zTop - 1, accent);
        }
        box(x - 1, y - 1, zTop, x + w + 1, y + depth, zTop + 2, 8);
        for (int i = 2; i < w - 1; i += 4) box(x + i, y, zTop + 2, x + i + 2, y + depth - 2, zTop + 3, 3);
    }
    void cabinet(int x, int y, int z, int w, int h, int accent) {
        box(x, y, z, x + w, y + 8, z + h, 4);
        box(x - 1, y - 1, z + h, x + w + 1, y + 9, z + h + 2, 8);
        box(x + 1, y - 1, z + 2, x + w - 1, y, z + h - 2, 3);
        for (int i = 2; i < w - 3; i += 5) {
            box(x + i, y - 2, z + h - 6, x + i + 3, y, z + h - 3, 15);
            box(x + i, y - 2, z + h - 5, x + i + 2, y - 1, z + h - 4, accent);
        }
    }
    void truss(P a, P b, double depth, double height, int segments) {
        P drop{0, 0, -height}, aft{0, depth, 0};
        for (P offset : {P{0, 0, 0}, aft, drop})
            tube(add(a, offset), add(b, offset), 1.2, offset[2] < 0 ? 10 : 7);
        P d = sub(b, a);
        for (int i = 0; i < segments; ++i) {
            P p = add(a, mul(d, double(i) / segments)), q = add(a, mul(d, double(i + 1) / segments));
            tube(i % 2 ? p : add(p, drop), i % 2 ? add(q, drop) : q, .88, 12);
            tube(p, add(p, aft), .94, 3);
        }
    }

    // Stamp an annular, flanged ceramic head around an open bore. Continue the
    // bore past the lip with an independent volumetric inlet mask in free air.
    void nozzle(int id, P lip, P direction, double radius, double length, double speed, float density,
                float heat) {
        P d = unit(direction), end = add(lip, mul(d, -length)), lo{}, hi{};
        for (int k = 0; k < 3; ++k) {
            lo[k] = std::min(end[k], lip[k]) - radius - 3;
            hi[k] = std::max(end[k], lip[k]) + radius + 3;
        }
        P t = unit(cross(d, std::abs(d[2]) > .85 ? P{0, 1, 0} : P{0, 0, 1})), v = cross(d, t);
        region(lo, hi, [&](P p, std::uint8_t& m) {
            P rel = sub(p, lip);
            double z = dot(rel, d);
            if (z > 0 || z < -length) return;
            double x = dot(rel, t), y = dot(rel, v), r = std::hypot(x, y);
            double phase = std::atan2(y, x) + pi;
            double widening = .81 + .19 * (z + length) / length;
            bool flange = z > -2.7 || std::abs(z + length * .68) < 1.25;
            double outer = radius * widening + (flange ? 1.4 : 0);
            if (r > outer) return;
            double inner = radius * .57;
            if (r < inner) {
                m = 0;
                return;
            }
            int tooth = int(phase * 14 / (2 * pi)) % 2;
            if (flange)
                m = z > -2.7 ? (r < inner + 1 ? 25 : (tooth ? 9 : 19)) : 11;
            else if (r < inner + 1.35)
                m = (z > -5.2 ? 23 : 17);
            else if (z < -length * .58)
                m = tooth ? 10 : 6;
            else
                m = (tooth ? 9 : 8);
            if (z < -.8 && z > -2.1 && r > radius - .7 && tooth) m = 11;
        });
        P sourceCenter = add(lip, mul(d, 2.4));
        for (int k = 0; k < 3; ++k) {
            lo[k] = sourceCenter[k] - radius;
            hi[k] = sourceCenter[k] + radius;
        }
        region(lo, hi, [&](P p, std::uint8_t& m) {
            P q = sub(p, lip);
            double z = dot(q, d);
            if (z < .25 || z > 4.65 || m) return;
            P ortho = sub(q, mul(d, z));
            if (dot(ortho, ortho) < radius * radius * .38)
                s.source[index(int(p[0]), int(p[1]), int(p[2]))] = std::uint8_t(id);
        });
        for (int k = 0; k < 3; ++k) s.jetVelocity[id][k] = float(d[k] * speed);
        s.jetDensity[id] = density;
        s.jetTemperature[id] = heat;
    }
    void loom(bool deflector) {
        s.name = "The Ember Loom";
        s.cameraEye = {128, -121, 80};
        s.cameraTarget = {64, 41, 35};
        s.verticalFov = 36;
        s.wind = .7f;
        deck();
        exchanger(10, 55, 14, 12, 39, 22);
        exchanger(98, 58, 16, 10, 44, 22);
        cabinet(8, 51, 31, 20, 13, 24);
        cabinet(92, 56, 37, 26, 12, 24);
        walk(7, 44, 28, 30, 51, true);
        ladder(10, 43, 8, 28);
        walk(90, 49, 32, 120, 56, true);
        ladder(111, 48, 8, 32);
        // A live copper feed header is just visible under the three heads.
        pipe({18, 56, 12}, {113, 56, 12}, 2.4, 11, 7, 11);
        for (int x : {40, 64, 88}) {
            pipe({double(x), 55, 12}, {double(x), 36, 12}, 2.25, 10, 12, 8);
            box(x - 7, 30, 7, x + 7, 44, 12, 3);
            box(x - 6, 31, 12, x + 6, 43, 14, 6);
        }
        // Crown split into two separate ceramic structures. An armored keel
        // hangs in the split, terminating in a V above the middle injector.
        region({13, 34, 11}, {114, 57, 79}, [&](P p, std::uint8_t& m) {
            auto [x, y, z] = p;
            double u = (x - 63.5) / 44., v = (z - 14.) / 55.;
            double r = std::hypot(u, v), a = std::atan2(v, u) * 180 / pi;
            if (a < 3 || a > 177 || std::abs(a - 90) < 9) return;
            double outer = (y < 38 || y > 52) ? 1.07 : 1.04, inner = (y < 37 || y > 53) ? .93 : .895;
            if (r < inner || r > outer) return;
            double seg = std::fmod(a + 2., 13.);
            m = (seg < 1.6) ? 3 : ((r < .95) ? 19 : 9);
            if (y > 48 && y < 51) m = 10;
            if (r > 1.005 && seg > 2 && seg < 4.2) m = 11;
            if (y < 36 && r > .97 && r < 1.025 && seg > 4.8 && seg < 9.5) m = 4;
            if (y < 36 && r > .97 && r < 1.025 && seg > 5.6 && seg < 7.4) m = 22;
        });
        for (int x : {20, 107}) {
            box(x - 5, 34, 8, x + 6, 57, 16, 3);
            box(x - 4, 33, 15, x + 5, 57, 18, 11);
        }
        // Midstream deflector spans the center inlet's Y range. Its sloped
        // underside parts the jet; it is suspended from the upper rear gantry.
        if (deflector) {
            region({51, 37, 43}, {77, 53, 58}, [&](P p, std::uint8_t& m) {
                auto [x, y, z] = p;
                double half = std::min(12., (z - 43) * .94);
                if (std::abs(x - 64) > half || z > 56.5) return;
                m = (std::abs(x - 64) > half - 1.6) ? 19 : ((y < 39 || y > 51) ? 8 : 17);
                if (z > 54) m = 11;
            });
        }
        truss({18, 58, 61}, {106, 58, 61}, 4, 5, 10);
        for (int x : {18, 105}) {
            pipe({double(x), 61, 38}, {double(x), 61, 63}, 1.6, 4, 7, 9);
        }
        for (int x : {56, 72}) {
            pipe({double(x), 41, 56}, {double(x), 42, 66}, 1.15, 10, 7, 5);
            tube({double(x), 42, 65}, {double(x), 51, 68}, 1.15, 6);
        }
        for (int x : {55, 72}) tube({double(x), 50, 55}, {double(x), 60, 60}, 1.5, 6);
        nozzle(1, {40, 35, 19}, {-.16, .11, 1}, 6.6, 9, 25, 1.02f, 1.02f);
        nozzle(2, {64, 43, 19}, {.02, .04, 1}, 7.4, 10, 31, 1.12f, 1.17f);
        nozzle(3, {88, 36, 19}, {.14, .075, 1}, 6.4, 9, 26, 1.03f, 1.08f);
    }

    void flume() {
        s.name = "Crosswind Flume";
        s.cameraEye = {94, -121, 77};
        s.cameraTarget = {64, 40, 32};
        s.verticalFov = 34;
        s.wind = 3.3f;
        deck();
        // Left inlet bank is the pressure vessel; its ceramic heads point across
        // X. Pipework behind the chamber keeps the forward opening unobstructed.
        box(10, 23, 8, 19, 58, 44, 4);
        for (int z = 12; z < 43; z += 6) box(9, 24, z, 11, 57, z + 2, 7);
        box(9, 23, 43, 20, 59, 46, 8);
        pipe({14, 62, 11}, {14, 62, 47}, 2.7, 11, 7, 8);
        pipe({14, 62, 46}, {31, 62, 46}, 2.2, 11, 7, 8);
        cabinet(8, 48, 35, 22, 12, 22);
        walk(7, 19, 13, 27, 24, true);
        ladder(13, 18, 7, 13);
        // A flat transparent test section is represented by its frame, leaving
        // warm gas and the two staggered turning vanes visible side-on.
        for (int x : {39, 58, 81}) {
            box(x - 1, 55, 8, x + 2, 59, 50, 5);
            box(x - 3, 53, 8, x + 4, 61, 11, 11);
            box(x - 1, 53, 43, x + 2, 55, 47, 22);
        }
        truss({28, 53, 51}, {104, 53, 51}, 5, 8, 9);
        walk(30, 54, 51, 101, 60, false);
        ladder(98, 53, 17, 51);
        // Three thin arched turning vanes span different portions of the test
        // channel. Hot flow can pass between them or be diverted over each tip.
        for (int blade = 0; blade < 3; ++blade) {
            const int x0 = 45 + 14 * blade, y0 = 23 + 4 * blade, top = 43 + 3 * blade;
            region({double(x0 - 4), double(y0), 14.}, {double(x0 + 10), 53., double(top)},
                   [&](P p, std::uint8_t& m) {
                       auto [x, y, z] = p;
                       double t = (z - 14) / (top - 14);
                       double center = x0 + 7 * t * t;
                       if (std::abs(x - center) > 1.65 || (y < y0 + 5 && z > top - 4)) return;
                       m = (z > top - 2) ? 12 : (y < y0 + 2 ? 9 : 19);
                       if (int(y - y0) % 9 < 2 && z > 16 && z < top - 2) m = 8;
                   });
            tube({double(x0), double(y0 - 1), 14}, {double(x0), 59, 14}, 2.1, 10);
            box(x0 - 3, 53, 8, x0 + 4, 59, 16, 6);
        }
        // Ribbed extraction hood and stack, with a large cavity in the front side.
        exchanger(102, 50, 15, 12, 38, 24);
        region({95, 20, 10}, {118, 58, 43}, [&](P p, std::uint8_t& m) {
            auto [x, y, z] = p;
            double r = std::hypot((y - 39) / 17., (z - 26) / 14.);
            if (r < .78 || r > 1.04 || (y < 32 && x > 103 && z > 23)) return;
            m = int(x) % 5 < 2 ? 11 : (x < 98 ? 8 : 4);
        });
        pipe({111, 56, 35}, {111, 56, 57}, 4, 3, 11, 6);
        box(105, 50, 56, 117, 62, 59, 8);
        for (int y = 51; y < 61; y += 3) box(105, y, 59, 117, y + 1, 60, 3);
        nozzle(1, {28, 31, 20}, {1, .075, .05}, 5.7, 12, 29, 1.02f, 1.06f);
        nozzle(2, {27, 47, 29}, {1, -.11, .03}, 5.6, 12, 25, .89f, 1.04f);
        nozzle(3, {28, 34, 38}, {1, .065, -.12}, 5.15, 12, 27, 1.04f, 1.18f);
    }

    void iris() {
        s.name = "Counterflow Iris";
        s.cameraEye = {151, -111, 79};
        s.cameraTarget = {64, 40, 33};
        s.verticalFov = 35;
        s.wind = 0;
        deck();
        P center{64, 41, 40}, n = unit({.86, -.51, .06}), tangent = unit(cross({0, 0, 1}, n)),
                              up = cross(n, tangent);
        exchanger(9, 53, 15, 12, 30, 22);
        exchanger(103, 46, 12, 14, 28, 24);
        cabinet(9, 49, 27, 19, 10, 22);
        cabinet(99, 55, 26, 21, 9, 24);
        for (int sign : {-1, 1}) {
            P foot = add(center, mul(tangent, sign * 25.)), a = foot;
            a[2] = 8;
            P c = add(foot, mul(n, -2.8));
            c[2] = 38;
            tube(a, c, 2.35, 6);
            P b = add(a, mul(tangent, sign * 8.5));
            b[2] = 8;
            tube(b, c, 1.7, 11);
            box(int(b[0]) - 4, int(b[1]) - 4, 7, int(b[0]) + 4, int(b[1]) + 4, 11, 3);
        }
        region({30, 7, 10}, {99, 76, 70}, [&](P p, std::uint8_t& m) {
            P v = sub(p, center);
            double x = dot(v, tangent), y = dot(v, up), d = dot(v, n), r = std::hypot(x, y);
            double a = std::atan2(y, x) * 180 / pi + 180, seg = std::fmod(a + 3., 30.);
            // Short radial breaks form distinct replaceable blocks. Conductors
            // bridge them at the back, leaving windows through the front face.
            if (r < 18.5 || r > 27.5 || std::abs(d) > 4.4) return;
            if (seg < 2.8 && d > -.7) return;
            m = 8;
            if (r > 25.4 || r < 20.1)
                m = (std::abs(d) > 2.7) ? 12 : 10;
            else if (std::abs(d) < 2)
                m = 3;
            else
                m = seg < 7 ? 5 : 9;
            if (r > 20.2 && r < 22.5 && d > 3 && seg > 9 && seg < 22) m = 22;
            if (r > 22.4 && r < 24.7 && d > 3.9 && seg > 13 && seg < 17) m = 6;
        });
        // Symmetric thrust modules sit on independent sleds pointed along the
        // ring axis. Both are inclined up from the deck toward the same free space.
        for (int sign : {-1, 1}) {
            P pos = add(center, mul(n, sign * 33.));
            pos[2] = 24;
            P dir = unit({-sign * n[0], -sign * n[1], .34});
            P heel = sub(pos, mul(dir, 12));
            int x = int(heel[0]), y = int(heel[1]);
            box(x - 6, y - 6, 8, x + 7, y + 7, 13, 3);
            box(x - 4, y - 4, 13, x + 5, y + 5, 21, 4);
            P connection{heel[0], heel[1], 12};
            pipe(connection, {heel[0], 65, 12}, 2.15, 11, 7, 7);
            nozzle(sign < 0 ? 1 : 2, pos, dir, 6.6, 13, sign < 0 ? 28 : 27, 1.02f, sign < 0 ? 1.16f : 1.03f);
        }
        pipe({17, 65, 12}, {112, 65, 12}, 2.0, 10, 7, 10);
        box(68, 32, 8, 78, 42, 12, 6);
        nozzle(3, {73, 37, 16}, {-.15, .08, 1}, 4.75, 7, 17, .75f, .92f);
        walk(11, 44, 21, 29, 49, true);
        ladder(13, 43, 8, 21);
        walk(102, 38, 18, 117, 45, true);
        ladder(108, 37, 8, 18);
    }
};
}  // namespace

// Builds experiment 0, 1 or 2 and removes emission from cells covered by solid parts.
Scene makeScene(int preset, bool deflector) {
    Builder b;
    switch (preset) {
        case 0: b.loom(deflector); break;
        case 1: b.flume(); break;
        case 2: b.iris(); break;
        default: throw std::out_of_range("Unknown flow scene");
    }
    for (size_t i = 0; i < b.s.solid.size(); ++i)
        if (b.s.solid[i]) b.s.source[i] = 0;
    return std::move(b.s);
}
}  // namespace flow
