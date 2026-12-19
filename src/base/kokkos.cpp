#include <Kokkos_Core.hpp>
#include <scaluq/kokkos.hpp>

namespace scaluq {
bool is_initialized() { return Kokkos::is_initialized(); }
bool is_finalized() { return Kokkos::is_finalized(); }
void synchronize() { Kokkos::fence(); }
}  // namespace scaluq
