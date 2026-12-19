#include "profile.hpp"

#include <Kokkos_Core.hpp>
#include <atomic>
#include <charconv>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <scaluq/kokkos.hpp>
#include <string_view>

namespace scaluq {
namespace {
constexpr std::uint64_t default_threshold = 64 * 1024;
std::atomic<std::uint64_t> threshold{default_threshold};

// Only the threshold is read by kernels. Serialize changes with metadata snapshots.
std::mutex profile_mutex;
struct Profile {
    const char* source = "default";
    std::string path;
    const char* threshold_source = "default";
};
Profile active;
bool discovered = false;

std::uint64_t host_threads() { return Kokkos::DefaultHostExecutionSpace().concurrency(); }

std::optional<std::uint64_t> threshold_override() {
    if (const char* value = std::getenv("SCALUQ_HOST_PARALLEL_THRESHOLD")) {
        const auto end = value + std::string_view(value).size();
        std::uint64_t bytes;
        const auto [ptr, ec] = std::from_chars(value, end, bytes);
        if (ec != std::errc{} || ptr != end) {
            throw std::invalid_argument("SCALUQ_HOST_PARALLEL_THRESHOLD expects unsigned bytes");
        }
        return bytes;
    }
    return std::nullopt;
}

std::uint64_t read_threshold(const std::filesystem::path& path) try {
    std::ifstream file(path, std::ios::binary);
    if (!file || std::filesystem::is_directory(path)) {
        throw std::runtime_error("Cannot read profile");
    }
    const auto data = nlohmann::json::parse(file);
    const auto& version = data.at("schema_version");
    if (!version.is_number_unsigned() || version != 1) {
        throw std::invalid_argument("Unsupported profile schema_version");
    }
    const auto& env = data.at("environment");
    if (env.at("default_backend") != internal::default_backend()) {
        throw std::invalid_argument("Profile default_backend mismatch");
    }
    const auto& threads = env.at("omp_threads");
    if (!threads.is_number_unsigned() || threads != host_threads()) {
        throw std::invalid_argument("Profile omp_threads mismatch");
    }
    const auto& bytes = data.at("host_parallel_threshold_bytes");
    if (!bytes.is_number_unsigned()) {
        throw std::invalid_argument("Expected unsigned host_parallel_threshold_bytes");
    }
    return bytes.get<std::uint64_t>();
} catch (const nlohmann::json::exception&) {
    throw std::invalid_argument("Invalid or incomplete profile JSON");
}

void activate(Profile profile, std::uint64_t bytes, std::optional<std::uint64_t> override_bytes) {
    if (override_bytes) profile.threshold_source = "env";
    std::lock_guard lock(profile_mutex);
    active = std::move(profile);
    threshold.store(override_bytes.value_or(bytes), std::memory_order_relaxed);
}

void activate_file(const std::filesystem::path& path,
                   const char* source,
                   std::optional<std::uint64_t> override_bytes) {
    // ProfileInfo strings cross the Python boundary as UTF-8, including on Windows.
    const auto text = path.u8string();
    activate({source, {text.begin(), text.end()}, "profile"}, read_threshold(path), override_bytes);
}
}  // namespace

void initialize() {
    if (is_finalized()) throw std::runtime_error("Kokkos has already been finalized");
    if (discovered) return;
    const auto bytes = threshold_override();
    if (!is_initialized()) Kokkos::initialize();
    const char* configured = std::getenv("SCALUQ_PROFILE");
    if (configured && std::string_view(configured) == "none") {
        activate({"disabled", ""}, default_threshold, bytes);
    } else {
        const auto path =
            configured ? std::filesystem::path(configured) : internal::profile_cache_path();
        try {
            if (configured || (!path.empty() && std::filesystem::exists(path))) {
                activate_file(path, configured ? "env" : "cache", bytes);
            } else {
                activate({}, default_threshold, bytes);
            }
        } catch (const std::exception& e) {
            std::cerr << "Scaluq: ignoring profile " << path << " (" << e.what()
                      << "). Using defaults.\n";
            activate({}, default_threshold, bytes);
        }
    }
    discovered = true;
}

void load_profile(const std::filesystem::path& path) {
    if (!is_initialized() || is_finalized())
        throw std::runtime_error("Initialize Scaluq before loading a profile");
    activate_file(path, "explicit", threshold_override());
}

void reset_profile() { activate({}, default_threshold, std::nullopt); }

ProfileInfo get_profile_info() {
    std::lock_guard lock(profile_mutex);
    return {active.source,
            active.path,
            internal::default_backend(),
            is_initialized() && !is_finalized() ? host_threads() : 0,
            get_host_parallel_threshold_bytes(),
            active.threshold_source};
}

std::uint64_t get_host_parallel_threshold_bytes() {
    return threshold.load(std::memory_order_relaxed);
}

void set_host_parallel_threshold_bytes(std::uint64_t bytes) {
    std::lock_guard lock(profile_mutex);
    active.threshold_source = "manual";
    threshold.store(bytes, std::memory_order_relaxed);
}

void finalize() {
    reset_profile();
    discovered = false;
    Kokkos::finalize();
}

namespace internal {
std::string default_backend() {
#if defined(SCALUQ_USE_CUDA)
    return "cuda";
#elif defined(SCALUQ_USE_HIP)
    return "hip";
#elif defined(SCALUQ_USE_SYCL)
    return "sycl";
#else
    return "host";
#endif
}

std::filesystem::path profile_cache_path() {
    std::filesystem::path root;
#ifdef _WIN32
    if (const auto* dir = _wgetenv(L"LOCALAPPDATA")) root = dir;
#else
    if (const auto* dir = std::getenv("XDG_CACHE_HOME"); dir && *dir)
        root = dir;
    else if (const auto* home = std::getenv("HOME"); home && *home)
        root = std::filesystem::path(home) / ".cache";
#endif
    if (root.empty()) return {};
    return root / "scaluq" / "profiles" / "v1" / SCALUQ_VERSION /
           (default_backend() + "-omp" + std::to_string(host_threads()) + ".json");
}
}  // namespace internal
}  // namespace scaluq
