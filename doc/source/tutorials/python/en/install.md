# Install Scaluq Python package

## Install from PyPI
The most simple way to install Scaluq is running below.

```
pip install scaluq
```

The configuration of distributed package is below.

- Use OpenMP for parallel processing.
- All of the simulation is run on CPU.
    - Do not use GPU.
    - Execution Space `default` and `host` is same.
- Precision `f32` and `f64` is enabled.

## Build from source
If you want to install on the specific commit or with non-default option, you can install Scaluq from source.

The build requirements are below.

- Ninja ≥ 1.10
- GCC ≥ 13 or LLVM Clang ≥ 18
  - if you enable CUDA, GCC ≥ 11 is OK, but you cannot use Clang.
- CMake ≥ 3.25.2
- CUDA ≥ 12.8 (only when using CUDA)
- HIP (only when using HIP)
  - HIP version: 7.15
  - libamdhip64.so.7
  - libomp.so
- IntelLLVM (only when using SYCL)
  - Intel oneAPI DPC++/C++ Compiler (CC=icx/CXX=icpx)
- Python ≥ 3.10 (only when using Python)

When using CUDA, use a host compiler version supported by your CUDA toolkit (see the CUDA Installation Guide Host Compiler Support Policy).

Note: It may work with lower versions, but this has not been verified.

The build options are below.

| Variable Name           | Default     | Description |
|------------------------|-------------|-------------|
| `CMAKE_C_COMPILER`     | -           | See [CMake Documentation](https://cmake.org/cmake/help/latest/variable/CMAKE_LANG_COMPILER.html) |
| `CMAKE_CXX_COMPILER`   | -           | See [CMake Documentation](https://cmake.org/cmake/help/latest/variable/CMAKE_LANG_COMPILER.html) |
| `CMAKE_BUILD_TYPE`     | -           | See [CMake Documentation](https://cmake.org/cmake/help/latest/variable/CMAKE_BUILD_TYPE.html) |
| `CMAKE_INSTALL_PREFIX` | -           | See [CMake Documentation](https://cmake.org/cmake/help/latest/variable/CMAKE_INSTALL_PREFIX.html) |
| `SCALUQ_COMPILE_JOBS`  | -           | Maximum number of concurrent compile jobs with Ninja (positive integer; unset: no limit, e.g., `SCALUQ_COMPILE_JOBS=2`) |
| `SCALUQ_USE_OMP`       | `ON`        | Use OpenMP for parallel computation on CPU |
| `SCALUQ_USE_CUDA`      | `OFF`       | Enable parallel computation using GPU (CUDA) |
| `SCALUQ_USE_HIP`       | `OFF`       | `Experimental` Enable parallel computation using GPU (HIP) |
| `SCALUQ_USE_SYCL`      | `OFF`       | `Experimental` Enable parallel computation using GPU (SYCL) |
| `SCALUQ_CPU_NATIVE`    | `ON`        | Build for native CPU architecture of builder's |
| `SCALUQ_CPU_ARCH`      | -           | Target CPU architecture (see [Kokkos CMake Keywords](https://kokkos.org/kokkos-core-wiki/get-started/configuration-guide.html), e.g., `SCALUQ_CPU_ARCH=SKX`) |
| `SCALUQ_CUDA_ARCH`     | (auto)      | Target Nvidia GPU architecture (see [Kokkos CMake Keywords](https://kokkos.org/kokkos-core-wiki/get-started/configuration-guide.html), e.g., `SCALUQ_CUDA_ARCH=AMPERE80`) |
| `SCALUQ_HIP_ARCH`      | -           | Target AMD GPU architecture (see [Kokkos CMake Keywords](https://kokkos.org/kokkos-core-wiki/get-started/configuration-guide.html), e.g., `SCALUQ_HIP_ARCH=AMD_GFX942`) |
| `SCALUQ_SYCL_ARCH`     | -           | Target SYCL device architecture (see [Kokkos CMake Keywords](https://kokkos.org/kokkos-core-wiki/get-started/configuration-guide.html), e.g., `SCALUQ_SYCL_ARCH=INTEL_GEN` for Intel GPUs) |
| `SCALUQ_USE_TEST`      | `OFF`        | Include `test/` in build targets. You can build and run tests with `ctest --test-dir build/` |
| `SCALUQ_USE_EXE`       | `OFF`        | Include `exe/` in build targets. You can try running without installing by building with `ninja -C build` and running `build/exe/main` |
| `SCALUQ_FLOAT16`       | `OFF`       | Enable `f16` precision |
| `SCALUQ_FLOAT32`       | `ON`        | Enable `f32` precision |
| `SCALUQ_FLOAT64`       | `ON`        | Enable `f64` precision |
| `SCALUQ_BFLOAT16`      | `OFF`       | Enable `bf16` precision |

To install Scaluq, clone the git repository first and enter.

```
git clone https://github.com/qulacs/scaluq
cd scaluq
```

Then, install Scaluq with passing configuration by environment variable.

```
SCALUQ_USE_CUDA=ON SCALUQ_FLOAT32=OFF pip install .
```

### Building for an AMD GPU (HIP)

Install ROCm (Validated with ROCm 10.0.0).  
Set `LD_LIBRARY_PATH` to
- `libamdhip64.so.7`
- `libomp.so`

as in the example below before Python package installation.  

```sh
export LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib:$LD_LIBRARY_PATH
export LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib/llvm/lib:$LD_LIBRARY_PATH
```

Configure Scaluq with hipcc and select Kokkos's AMD GPU target.

```sh
CMAKE_C_COMPILER=hipcc \
CMAKE_CXX_COMPILER=hipcc \
SCALUQ_USE_HIP=ON \
SCALUQ_HIP_ARCH=AMD_GFX942 \
pip install .
```

### Intel GPU (SYCL)

Install the Intel oneAPI DPC++/C++ Compiler and an Intel GPU runtime such as Level Zero. Initialize
the oneAPI environment, then enable SYCL and explicitly select Kokkos's generic Intel GPU target:

```
source /opt/intel/oneapi/setvars.sh
CMAKE_C_COMPILER=icx \
CMAKE_CXX_COMPILER=icpx \
SCALUQ_USE_SYCL=ON \
SCALUQ_SYCL_ARCH=INTEL_GEN \
pip install .
```

The architecture is explicit because a SYCL build may instead target a CPU. If the machine has
multiple SYCL devices, select the Intel GPU at runtime with
`ONEAPI_DEVICE_SELECTOR=level_zero:gpu`.
