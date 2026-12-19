#pragma once

#include <filesystem>
#include <string>

namespace scaluq::internal {
std::string default_backend();
std::filesystem::path profile_cache_path();
}  // namespace scaluq::internal
