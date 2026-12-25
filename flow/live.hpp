#pragma once
// The interactive window. The caller supplies the simulation through callbacks.

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

// The platform layer handles display and input. Both platforms feed the same session.
struct LiveSession {
    int width, height;
    bool paused = false;
    bool dirty = true;
    std::function<std::vector<uint8_t>(bool advance)> render;
    std::function<void(char key)> command;
    std::function<void(float azimuth, float elevation, float zoom)> orbit;
    std::function<std::string()> status;
};
int liveWindow(LiveSession& session);
