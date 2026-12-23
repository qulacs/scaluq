#pragma once

#include <cstdint>

namespace scaluq {
// Minimum accessed amplitude bytes before OpenMP is used for standard and <=3-target dense matrix
// gate updates on Host (default: 32 KiB).
inline constexpr std::uint64_t default_host_parallel_threshold_bytes = 32 * 1024;
std::uint64_t get_host_parallel_threshold_bytes();
void set_host_parallel_threshold_bytes(std::uint64_t bytes);

void initialize();
void finalize();
bool is_initialized();
bool is_finalized();
void synchronize();
}  // namespace scaluq

#ifdef SCALUQ_USE_NANOBIND
#include "../python/docstring.hpp"
namespace scaluq::internal {
void bind_kokkos_hpp(nb::module_& m) {
    m.def("initialize",
          &initialize,
          DocString()
              .desc("Initialize the Kokkos execution environment.")
              .note("This is automatically called when the program starts. You do not have to call "
                    "this manually unless you have called `finalize` before.")
              .build_as_google_style()
              .c_str())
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
        .def("get_host_parallel_threshold_bytes",
             &get_host_parallel_threshold_bytes,
             DocString()
                 .desc("Get the minimum data size in bytes for parallelizing gate updates with "
                       "OpenMP on CPU.")
                 .ret("int", "Threshold in bytes (default: `32768`, i.e., 32 KiB).")
                 .ex(DocString::Code{">>> get_host_parallel_threshold_bytes()", "32768"})
                 .note("See :func:`~scaluq.set_host_parallel_threshold_bytes` for affected "
                       "operations and behavior.")
                 .build_as_google_style()
                 .c_str())
        .def("set_host_parallel_threshold_bytes",
             &set_host_parallel_threshold_bytes,
             "bytes"_a,
             DocString()
                 .desc("Set the minimum data size in bytes for parallelizing gate updates with "
                       "OpenMP on CPU.")
                 .arg("bytes",
                      "int",
                      "Threshold in bytes. Gate updates accessing fewer amplitude bytes than this "
                      "value run on a single thread; updates at or above this value use OpenMP "
                      "when multiple threads and work blocks are available. Pass `0` to disable "
                      "the size threshold, or `2**64 - 1` to always run affected gates on a "
                      "single thread.")
                 .ex(DocString::Code{">>> default_bytes = get_host_parallel_threshold_bytes()",
                                     ">>> set_host_parallel_threshold_bytes(65536)",
                                     ">>> get_host_parallel_threshold_bytes()",
                                     "65536",
                                     ">>> set_host_parallel_threshold_bytes(default_bytes)"})
                 .note("Applies to CPU execution with OpenMP (`space='host'`, or "
                       "`space='default'` in CPU builds) for standard gates (including `Swap`, "
                       "`Ecr`, and `Permutation`) and `DenseMatrix` gates with up to 3 target "
                       "qubits on `StateVector` and `StateVectorBatched`. Batched parametric "
                       "rotations, `Pauli` and multi-qubit `PauliRotation` gates, `SparseMatrix` "
                       "gates, and `DensityMatrix` are not affected. The data size counts only "
                       "the amplitude bytes actually read and written by the gate.")
                 .note("To run all CPU operations sequentially, create states with "
                       "`space='host_serial'` instead. Gate updates that run directly on a single "
                       "thread bypass Kokkos parallel execution and are not recorded by Kokkos "
                       "Tools (including when only one OpenMP thread or a single work block is "
                       "used, even if `bytes` is `0`).")
                 .build_as_google_style()
                 .c_str())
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
