#pragma once
// Loads a MagicaVoxel model as an obstacle for the simulation.

#include "scene.hpp"
#include <filesystem>
namespace flow {
Scene loadVoxChamber(const std::filesystem::path& path);
}
