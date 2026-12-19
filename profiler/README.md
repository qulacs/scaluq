# Tune host parallelism

For small state vectors, starting OpenMP work can cost more than running the
loop on the calling thread. Scaluq uses a 64 KiB crossover by default. To
measure one for your machine, use the same thread count and affinity as your
simulation and keep other CPU activity low.

```sh
export OMP_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES=cores OMP_DYNAMIC=false
python -m scaluq.profile
python -m scaluq.profile --show
```

Calibration measures host gate updates and atomically replaces the cache
file. The next Scaluq process picks it up automatically. `--show` prints the
backend, effective host thread count, profile source and path, active threshold
and its source, and cache path. `--clear` removes only that environment's cache
file and succeeds if it is already absent. Both commands skip calibration.

## Profile discovery

Scaluq discovers a profile once during `initialize()`, which Python calls on import.

1. Set `SCALUQ_PROFILE=none` (lowercase) to skip discovery, or set
   `SCALUQ_PROFILE` to a file path to select that file.
2. With the variable unset, Scaluq looks under `${XDG_CACHE_HOME:-$HOME/.cache}`
   on Unix or `%LOCALAPPDATA%` on Windows. The relative path is
   `scaluq/profiles/v1/<SCALUQ_VERSION>/<backend>-omp<threads>.json`.
3. An absent cache silently selects 65536 bytes. An unreadable or incompatible
   selected file, including a missing environment-specified file, produces one
   warning and selects the same default.

`SCALUQ_HOST_PARALLEL_THRESHOLD` accepts an unsigned decimal byte count. It
overrides the threshold at initialization (even with discovery disabled) and on
each explicit load. Invalid values raise `std::invalid_argument` in C++ or
`ValueError` on explicit Python loads. At Python startup the import fails with
the diagnostic. A manual setter takes effect immediately. A reset always
restores 65536 bytes and clears the active path.
Repeated initialization preserves the settings. Finalization resets them.

## Inspect or replace a profile

Use `python -m scaluq.profile --output tuning.json` to save a separate profile.
The C++ and Python interfaces apply the same process-wide settings.

```python
import scaluq as sq

sq.load_profile("tuning.json")
print(sq.get_profile_info())
sq.set_host_parallel_threshold_bytes(0)
print(sq.get_host_parallel_threshold_bytes())
sq.reset_profile()
```

```cpp
#include <iostream>
#include <scaluq/all.hpp>

int main() {
    scaluq::initialize();
    scaluq::load_profile("tuning.json");
    const auto info = scaluq::get_profile_info();
    std::cout << info.host_parallel_threshold_bytes << " bytes from "
              << info.threshold_source << '\n';
    scaluq::reset_profile();
    scaluq::finalize();
}
```

`get_profile_info()` returns a read-only C++ `ProfileInfo` snapshot or a Python
dictionary. `source` is `default`, `cache`, `env`, `explicit` or `disabled`. `path`
is empty without an active file. `default_backend` and `omp_threads` identify
the runtime. `host_parallel_threshold_bytes` is the effective value and
`threshold_source` is `default`, `profile`, `env` or `manual`.

A profile requires integer `schema_version` 1, matching `environment.default_backend`
and `environment.omp_threads`, and an unsigned 64-bit `host_parallel_threshold_bytes`.
The CLI also records measurement settings and raw timings. Explicit loading
raises `std::runtime_error` / `RuntimeError` for unreadable files and
`std::invalid_argument` / `ValueError` for invalid data. A failed load preserves
the previous settings.

## What is measured

* The default workload uses a StateVector at the package's default precision,
  from 4 to 20 qubits. Use `--kind StateVector StateVectorBatched --batch-size 8`
  and `--precision` with one or more available precisions to pool workloads.
  Adjust `--min-nqubits`, `--max-nqubits` and `--max-state-mib` (128 by default)
  to limit logical state size. Allow extra memory for padding and scratch.
* The circuit applies RX, RZ and Ecr around a ring. Both candidates update the
  same resident host state. `host_fallback` forces the calling-thread loop and
  `host` requests OpenMP. Each sample includes Python dispatch and a final fence.
  Setup, warmup, pilots and the initial fence are outside the timed region.
* `--cache-mode warm` repeats circuits per sample. In `cold` mode the profiler
  scans a buffer before each separately timed and synchronized circuit. Choose
  `--scratch-mib` larger than the last-level cache. Eviction is best effort.
* Pilots adapt each candidate's iteration count to `--target-ms 25`, capped at
  100,000 iterations and five times the target in estimated wall time including
  eviction. A single circuit may exceed that budget. `--samples 9` alternates
  the starting candidate each round. Choose an odd count of at least seven.
* Timings include samples in ns per circuit, median, inclusive quartiles and
  relative IQR. Use `--plot timing.png` with matplotlib to plot the medians.
  The fit pools median time ratios at identical byte counts, then minimizes
  summed log time with a 5% penalty on OpenMP. If OpenMP wins throughout, the
  threshold is zero. If it never wins, the threshold is one byte above the
  largest measured size.

## Kernel coverage

Eligible host loops run on the calling thread strictly below the threshold.
At or above it, OpenMP workers get contiguous ranges. Zero always requests
OpenMP. The comparison counts active state bytes once, excluding inactive
controls. A complex amplitude uses 16 bytes for F64, 8 for F32 and 4 for F16
or BF16. Batches multiply the count by batch size.

This applies to flat packetized 1x1 and fixed 2x2 through 8x8 matrix updates,
swap and permutation on vectors and batches. Density matrix kernels, HostSerial
and device execution keep their existing policies. State construction and
execution space remain under caller control.
