#pragma once
#include "scene.hpp"
#include <filesystem>
namespace flow {
Scene loadVoxChamber(const std::filesystem::path& path);
}
