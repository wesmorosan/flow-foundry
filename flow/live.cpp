// The interactive window, with a Win32 and an SDL2 implementation.

#include "live.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <stdexcept>
#include <string>
#include <thread>

#if defined(_WIN32) || defined(FLOW_WITH_SDL)
namespace {

// Handles the keys the window owns and forwards the others to the session.
void handleKey(LiveSession& s, char key) {
    if (key == ' ')
        s.paused = !s.paused;
    else if (key == '.') {
        s.paused = true;
        s.command('.');
    } else
        s.command(key);
    s.dirty = true;
}
}  // namespace
#endif
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <windowsx.h>
namespace {

// Window state that the message handler needs.
struct Screen {
    LiveSession* sim{};
    std::vector<uint8_t> bgra;
    bool dragging = false, closed = false;
    std::exception_ptr error;
    int x = 0, y = 0;
};

// Win32 message handler: painting, orbiting, zooming and keys.
LRESULT CALLBACK events(HWND window, UINT message, WPARAM wp, LPARAM lp) {
    auto* a = reinterpret_cast<Screen*>(GetWindowLongPtrW(window, GWLP_USERDATA));
    switch (message) {
        case WM_NCCREATE: {
            auto* create = reinterpret_cast<CREATESTRUCT*>(lp);
            SetWindowLongPtrW(window, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(create->lpCreateParams));
            return TRUE;
        }
        case WM_CLOSE:
            if (a) a->closed = true;
            return 0;
        case WM_ERASEBKGND: return 1;
        case WM_PAINT: {
            PAINTSTRUCT ps{};
            HDC dc = BeginPaint(window, &ps);
            RECT r;
            GetClientRect(window, &r);
            FillRect(dc, &r, static_cast<HBRUSH>(GetStockObject(BLACK_BRUSH)));
            if (a && !a->bgra.empty()) {
                LiveSession& s = *a->sim;
                int h = std::max(1, int(r.bottom) - 54);
                float scale = std::min(float(r.right) / s.width, float(h) / s.height);
                int dw = int(s.width * scale), dh = int(s.height * scale);
                BITMAPINFO info{};
                info.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
                info.bmiHeader.biWidth = s.width;
                info.bmiHeader.biHeight = -s.height;
                info.bmiHeader.biPlanes = 1;
                info.bmiHeader.biBitCount = 32;
                info.bmiHeader.biCompression = BI_RGB;
                SetStretchBltMode(dc, COLORONCOLOR);
                StretchDIBits(dc, (r.right - dw) / 2, (h - dh) / 2, dw, dh, 0, 0, s.width, s.height,
                              a->bgra.data(), &info, DIB_RGB_COLORS, SRCCOPY);
                SetBkMode(dc, TRANSPARENT);
                SetTextColor(dc, RGB(227, 234, 225));
                auto status = s.status() + (s.paused ? "  |  paused" : "");
                TextOutA(dc, 12, h + 3, status.c_str(), int(status.size()));
                SetTextColor(dc, RGB(178, 195, 195));
                const std::string help =
                    "1-3 rigs   4 Fault Kiln   B beauty   T heat   D work   V speed   G baffle   Space pause   . step   [ ] wind   - + heat   R restart   Drag orbit   Wheel zoom";
                TextOutA(dc, 12, h + 27, help.c_str(), int(help.size()));
            }
            EndPaint(window, &ps);
            return 0;
        }
        case WM_LBUTTONDOWN:
            if (a) {
                a->dragging = true;
                a->x = GET_X_LPARAM(lp);
                a->y = GET_Y_LPARAM(lp);
                SetCapture(window);
            }
            return 0;
        case WM_LBUTTONUP:
            if (a) a->dragging = false;
            ReleaseCapture();
            return 0;
        case WM_CAPTURECHANGED:
            if (a) a->dragging = false;
            return 0;
        case WM_MOUSEMOVE:
            if (a && a->dragging) {
                int x = GET_X_LPARAM(lp), y = GET_Y_LPARAM(lp);
                a->sim->orbit((x - a->x) * .008f, (y - a->y) * .006f, 1.f);
                a->x = x;
                a->y = y;
                a->sim->dirty = true;
            }
            return 0;
        case WM_MOUSEWHEEL:
            if (a) {
                a->sim->orbit(0, 0, GET_WHEEL_DELTA_WPARAM(wp) > 0 ? .92f : 1.09f);
                a->sim->dirty = true;
            }
            return 0;
        case WM_CHAR:
            if (a) {
                try {
                    if (wp == 27)
                        a->closed = true;
                    else
                        handleKey(*a->sim, char(wp));
                } catch (...) {
                    a->error = std::current_exception();
                    a->closed = true;
                }
            }
            return 0;
    }
    return DefWindowProcW(window, message, wp, lp);
}
}  // namespace
int liveWindow(LiveSession& s) {
    HINSTANCE inst = GetModuleHandleW(nullptr);
    WNDCLASSW cls{};
    cls.hInstance = inst;
    cls.lpfnWndProc = events;
    cls.lpszClassName = L"FlowFoundryWindow";
    cls.hCursor = LoadCursor(nullptr, IDC_ARROW);
    if (!RegisterClassW(&cls) && GetLastError() != ERROR_CLASS_ALREADY_EXISTS)
        throw std::runtime_error("Cannot register Flow Foundry window");
    Screen a;
    a.sim = &s;
    HWND w = CreateWindowW(cls.lpszClassName, L"Flow Foundry", WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                           CW_USEDEFAULT, CW_USEDEFAULT, 1040, 700, nullptr, nullptr, inst, &a);
    if (!w) throw std::runtime_error("Cannot create desktop window");
    try {
        while (!a.closed) {
            MSG msg;
            while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            if (a.error) std::rethrow_exception(a.error);
            if (a.closed) break;
            if (IsIconic(w) || (s.paused && !s.dirty)) {
                WaitMessage();
                continue;
            }
            auto rgb = s.render(!s.paused);
            a.bgra.resize(size_t(s.width) * s.height * 4);
            for (size_t i = 0; i < rgb.size() / 3; i++) {
                a.bgra[4 * i] = rgb[3 * i + 2];
                a.bgra[4 * i + 1] = rgb[3 * i + 1];
                a.bgra[4 * i + 2] = rgb[3 * i];
            }
            s.dirty = false;
            InvalidateRect(w, nullptr, FALSE);
            UpdateWindow(w);
        }
    } catch (...) {
        DestroyWindow(w);
        throw;
    }
    DestroyWindow(w);
    return 0;
}
#elif defined(FLOW_WITH_SDL)
#include <SDL.h>
int liveWindow(LiveSession& s) {
    if (SDL_Init(SDL_INIT_VIDEO) < 0) throw std::runtime_error(SDL_GetError());
    auto* w = SDL_CreateWindow("Flow Foundry", SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED, 960, 600,
                               SDL_WINDOW_RESIZABLE);
    auto* r = w ? SDL_CreateRenderer(w, -1, 0) : nullptr;
    auto* texture =
        r ? SDL_CreateTexture(r, SDL_PIXELFORMAT_RGB24, SDL_TEXTUREACCESS_STREAMING, s.width, s.height)
          : nullptr;
    if (!texture) {
        std::string err = SDL_GetError();
        SDL_Quit();
        throw std::runtime_error(err);
    }
    SDL_RenderSetLogicalSize(r, s.width, s.height);
    bool run = true;
    while (run) {
        SDL_Event e;
        while (SDL_PollEvent(&e)) {
            if (e.type == SDL_QUIT) run = false;
            if (e.type == SDL_KEYDOWN) {
                auto k = e.key.keysym.sym;
                if (k == SDLK_ESCAPE)
                    run = false;
                else if (k < 128)
                    handleKey(s, char(k));
            }
            if (e.type == SDL_MOUSEMOTION && (e.motion.state & SDL_BUTTON_LMASK)) {
                s.orbit(e.motion.xrel * .008f, e.motion.yrel * .006f, 1);
                s.dirty = true;
            }
            if (e.type == SDL_MOUSEWHEEL) {
                s.orbit(0, 0, e.wheel.y > 0 ? .92f : 1.09f);
                s.dirty = true;
            }
            if (e.type == SDL_WINDOWEVENT) s.dirty = true;
        }
        if (!run) break;
        if (!s.paused || s.dirty) {
            auto rgb = s.render(!s.paused);
            SDL_UpdateTexture(texture, nullptr, rgb.data(), s.width * 3);
            s.dirty = false;
            SDL_SetWindowTitle(
                w, (s.status() + (s.paused ? " | paused" : "") + " | 1-3 rigs, 4 Fault Kiln").c_str());
            SDL_RenderClear(r);
            SDL_RenderCopy(r, texture, nullptr, nullptr);
            SDL_RenderPresent(r);
        } else
            SDL_Delay(12);
    }
    SDL_DestroyTexture(texture);
    SDL_DestroyRenderer(r);
    SDL_DestroyWindow(w);
    SDL_Quit();
    return 0;
}
#else
int liveWindow(LiveSession&) {
    throw std::runtime_error(
        "This Linux build has no SDL2 live window. Use --capture or rebuild with SDL2 development files.");
}
#endif
