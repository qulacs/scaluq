#pragma once

#include <cstdint>
#include <filesystem>
#include <string>

namespace scaluq {
// Discover a profile once, before concurrent work. SCALUQ_PROFILE=none skips discovery.
void initialize();
void finalize();
bool is_initialized();
bool is_finalized();
void synchronize();

// A snapshot of the process-wide host dispatch settings.
struct ProfileInfo {
    const std::string source;
    const std::string path;
    const std::string default_backend;
    const std::uint64_t omp_threads;
    const std::uint64_t host_parallel_threshold_bytes;
    const std::string threshold_source;
};

// After initialization, load a compatible profile atomically. The environment
// threshold takes precedence on each load. Failure leaves the settings intact.
void load_profile(const std::filesystem::path& path);
// Restore 64 KiB, ignoring environment variables until the next load.
void reset_profile();
ProfileInfo get_profile_info();

// Flat Host kernels run serially below this many active state bytes. Zero forces OpenMP.
std::uint64_t get_host_parallel_threshold_bytes();
void set_host_parallel_threshold_bytes(std::uint64_t bytes);
}  // namespace scaluq

#ifdef SCALUQ_USE_NANOBIND
#include "../python/docstring.hpp"
namespace scaluq::internal {
void bind_kokkos_hpp(nb::module_& m) {
    m.def("get_host_parallel_threshold_bytes",
          &get_host_parallel_threshold_bytes,
          "Return the process-wide OpenMP crossover in active state bytes.")
        .def("set_host_parallel_threshold_bytes",
             &set_host_parallel_threshold_bytes,
             nb::arg("bytes"),
             "Run flat host gate kernels serially below this byte count. Zero forces OpenMP.");
    m.def("initialize",
          &initialize,
          "Initialize Scaluq and discover a profile once. Called automatically on import.")
        .def("load_profile",
             &load_profile,
             nb::arg("path"),
             "Load a host profile. SCALUQ_HOST_PARALLEL_THRESHOLD overrides the file.")
        .def("reset_profile", &reset_profile, "Restore the built-in 65536-byte threshold.")
        .def(
            "get_profile_info",
            [] {
                const auto info = get_profile_info();
                nb::dict result;
                result["source"] = info.source;
                result["path"] = info.path;
                result["default_backend"] = info.default_backend;
                result["omp_threads"] = info.omp_threads;
                result["host_parallel_threshold_bytes"] = info.host_parallel_threshold_bytes;
                result["threshold_source"] = info.threshold_source;
                return result;
            },
            "Return a snapshot of the active profile and effective host threshold.")
        .def(
            "finalize",
            &finalize,
            DocString()
                .desc("Terminate the Kokkos execution environment. Release the resources.")
                .note(
                    "Finalization fails if there exists `StateVector` allocated. You must use "
                    "`StateVector` only inside inner scopes than the usage of `finalize` or delete "
                    "all of existing `StateVector`.")
                .note("This is automatically called when the program exits. If you call this "
                      "manually, "
                      "you cannot use most of scaluq's functions until the program exits.")
                .build_as_google_style()
                .c_str())
        .def("is_initialized",
             &is_initialized,
             "Return true if :func:`~scaluq.initialize()` is already called.")
        .def("is_finalized",
             &is_finalized,
             "Return true if :func:`~scaluq.finalize()` is already called.")
        .def("synchronize",
             &synchronize,
             DocString()
                 .desc("Synchronize the device if the execution space is not host.")
                 .note("This function is required to ensure that all operations on device are "
                       "finished when you measure the elapsed time of some operations on device.")
                 .build_as_google_style()
                 .c_str());
}
}  // namespace scaluq::internal
#endif
