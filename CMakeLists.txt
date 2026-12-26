cmake_minimum_required(VERSION 3.25.2)

project(scaluq)

include(FetchContent)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_SOURCE_DIR}/cmake")
include(ScaluqUtility)

### Define variables ###
if(NOT DEFINED SCALUQ_USE_OMP)
    set(SCALUQ_USE_OMP ON)
endif(NOT DEFINED SCALUQ_USE_OMP)
if(NOT DEFINED SCALUQ_USE_CUDA)
    set(SCALUQ_USE_CUDA OFF)
endif(NOT DEFINED SCALUQ_USE_CUDA)
option(SCALUQ_CUDA_F32_FAST_REDUCTIONS "Use FP32 accumulators for single-state CUDA F32 reductions" OFF)
if(NOT DEFINED SCALUQ_USE_HIP)
    set(SCALUQ_USE_HIP OFF)
endif(NOT DEFINED SCALUQ_USE_HIP)
if(NOT DEFINED SCALUQ_USE_SYCL)
    set(SCALUQ_USE_SYCL OFF)
endif(NOT DEFINED SCALUQ_USE_SYCL)
if(NOT DEFINED SCALUQ_USE_DEVICE)
    set(SCALUQ_USE_DEVICE OFF)
endif(NOT DEFINED SCALUQ_USE_DEVICE)
if(NOT DEFINED SCALUQ_CPU_NATIVE)
    set(SCALUQ_CPU_NATIVE ON)
endif(NOT DEFINED SCALUQ_CPU_NATIVE)
if(NOT DEFINED SCALUQ_USE_TEST)
    set(SCALUQ_USE_TEST OFF)
endif(NOT DEFINED SCALUQ_USE_TEST)
if(NOT DEFINED SCALUQ_USE_EXE)
    set(SCALUQ_USE_EXE OFF)
endif(NOT DEFINED SCALUQ_USE_EXE)
if(NOT DEFINED SCALUQ_FLOAT16)
    set(SCALUQ_FLOAT16 OFF)
endif(NOT DEFINED SCALUQ_FLOAT16)
if(NOT DEFINED SCALUQ_FLOAT32)
    set(SCALUQ_FLOAT32 ON)
endif(NOT DEFINED SCALUQ_FLOAT32)
if(NOT DEFINED SCALUQ_FLOAT64)
    set(SCALUQ_FLOAT64 ON)
endif(NOT DEFINED SCALUQ_FLOAT64)
if(NOT DEFINED SCALUQ_BFLOAT16)
    set(SCALUQ_BFLOAT16 OFF)
endif(NOT DEFINED SCALUQ_BFLOAT16)
if(NOT DEFINED SCALUQ_STATIC_ANALYSIS)
    set(SCALUQ_STATIC_ANALYSIS OFF)
endif(NOT DEFINED SCALUQ_STATIC_ANALYSIS)
if(NOT DEFINED SCALUQ_USE_MOLD)
    set(SCALUQ_USE_MOLD ON)
endif(NOT DEFINED SCALUQ_USE_MOLD)

if((SCALUQ_USE_CUDA AND SCALUQ_USE_HIP) OR (SCALUQ_USE_CUDA AND SCALUQ_USE_SYCL) OR (SCALUQ_USE_HIP AND SCALUQ_USE_SYCL))
    message(FATAL_ERROR "Device must be one")
endif((SCALUQ_USE_CUDA AND SCALUQ_USE_HIP) OR (SCALUQ_USE_CUDA AND SCALUQ_USE_SYCL) OR (SCALUQ_USE_HIP AND SCALUQ_USE_SYCL))
if(SCALUQ_USE_CUDA OR SCALUQ_USE_HIP OR SCALUQ_USE_SYCL)
    set(SCALUQ_USE_DEVICE ON)
endif(SCALUQ_USE_CUDA OR SCALUQ_USE_HIP OR SCALUQ_USE_SYCL)

if((NOT SCALUQ_FLOAT16) AND (NOT SCALUQ_FLOAT32) AND (NOT SCALUQ_FLOAT64) AND (NOT SCALUQ_BFLOAT16))
    message(FATAL_ERROR "Precision must be one or more")
endif((NOT SCALUQ_FLOAT16) AND (NOT SCALUQ_FLOAT32) AND (NOT SCALUQ_FLOAT64) AND (NOT SCALUQ_BFLOAT16))

message(STATUS "CMAKE_C_COMPILER = ${CMAKE_C_COMPILER}")
message(STATUS "CMAKE_CXX_COMPILER = ${CMAKE_CXX_COMPILER}")
message(STATUS "CMAKE_BUILD_TYPE = ${CMAKE_BUILD_TYPE}")
message(STATUS "CMAKE_INSTALL_PREFIX = ${CMAKE_INSTALL_PREFIX}")
message(STATUS "CMAKE_EXPORT_COMPILE_COMMANDS = ${CMAKE_EXPORT_COMPILE_COMMANDS}")
message(STATUS "SCALUQ_USE_OMP = ${SCALUQ_USE_OMP}")
message(STATUS "SCALUQ_USE_CUDA = ${SCALUQ_USE_CUDA}")
message(STATUS "SCALUQ_USE_HIP = ${SCALUQ_USE_HIP}")
message(STATUS "SCALUQ_USE_SYCL = ${SCALUQ_USE_SYCL}")
message(STATUS "SCALUQ_USE_DEVICE = ${SCALUQ_USE_DEVICE}")
message(STATUS "SCALUQ_CPU_NATIVE = ${SCALUQ_CPU_NATIVE}")
message(STATUS "SCALUQ_CPU_ARCH = ${SCALUQ_CPU_ARCH}")
message(STATUS "SCALUQ_CUDA_ARCH = ${SCALUQ_CUDA_ARCH}")
message(STATUS "SCALUQ_HIP_ARCH = ${SCALUQ_HIP_ARCH}")
message(STATUS "SCALUQ_SYCL_ARCH = ${SCALUQ_SYCL_ARCH}")
message(STATUS "SCALUQ_FLOAT16 = ${SCALUQ_FLOAT16}")
message(STATUS "SCALUQ_FLOAT32 = ${SCALUQ_FLOAT32}")
message(STATUS "SCALUQ_FLOAT64 = ${SCALUQ_FLOAT64}")
message(STATUS "SCALUQ_BFLOAT16 = ${SCALUQ_BFLOAT16}")
message(STATUS "SCALUQ_USE_TEST = ${SCALUQ_USE_TEST}")
message(STATUS "SCALUQ_USE_EXE = ${SCALUQ_USE_EXE}")
message(STATUS "SCALUQ_STATIC_ANALYSIS = ${SCALUQ_STATIC_ANALYSIS}")
message(STATUS "SCALUQ_USE_MOLD = ${SCALUQ_USE_MOLD}")

set(SCALUQ_COMPILE_JOBS "" CACHE STRING "Maximum concurrent compile jobs with Ninja")
if(NOT SCALUQ_COMPILE_JOBS STREQUAL "")
    if(NOT SCALUQ_COMPILE_JOBS MATCHES "^[1-9][0-9]*$")
        message(FATAL_ERROR "SCALUQ_COMPILE_JOBS must be a positive integer")
    endif()
    if(CMAKE_GENERATOR MATCHES "^Ninja")
        # CMake only reads CMAKE_JOB_POOLS when the global property is unset.
        get_property(job_pools_set GLOBAL PROPERTY JOB_POOLS SET)
        if(CMAKE_JOB_POOLS AND NOT job_pools_set)
            set_property(GLOBAL PROPERTY JOB_POOLS "${CMAKE_JOB_POOLS}")
        endif()
        set_property(GLOBAL APPEND PROPERTY JOB_POOLS scaluq_compile=${SCALUQ_COMPILE_JOBS})
        set(CMAKE_JOB_POOL_COMPILE scaluq_compile)
        message(STATUS "SCALUQ_COMPILE_JOBS = ${SCALUQ_COMPILE_JOBS}")
    else()
        message(WARNING "SCALUQ_COMPILE_JOBS only applies to Ninja generators")
    endif()
endif()

### Check compiler compatibility ###
if(NOT CMAKE_C_COMPILER_ID STREQUAL CMAKE_CXX_COMPILER_ID)
    message(FATAL_ERROR "C compiler and CXX compiler must be same")
endif()

set(SUPPORTED_COMPILERS "GNU" "Clang" "IntelLLVM")
if(NOT CMAKE_C_COMPILER_ID IN_LIST SUPPORTED_COMPILERS)
    message(FATAL_ERROR "Only GCC, LLVM Clang and IntelLLVM is supported")
endif()

### Kokkos options ###
set(Kokkos_ENABLE_SERIAL ON CACHE BOOL "Enable Kokkos Serial backend")
include(ScaluqCPU)
if(SCALUQ_USE_OMP)
    set(Kokkos_ENABLE_OPENMP ON CACHE BOOL "Enable Kokkos OpenMP backend")
endif(SCALUQ_USE_OMP)
if(SCALUQ_USE_CUDA)
    # nvcc does not consume GCC precompiled headers; scope to this directory so parent projects
    # and subsequent non-CUDA reconfigures are unaffected.
    if(NOT DEFINED CMAKE_DISABLE_PRECOMPILE_HEADERS)
        set(CMAKE_DISABLE_PRECOMPILE_HEADERS ON)
    endif()
    set(Kokkos_ENABLE_CUDA ON CACHE BOOL "Enable Kokkos CUDA backend")
    if(DEFINED SCALUQ_CUDA_ARCH)
        set(Kokkos_ARCH_${SCALUQ_CUDA_ARCH} ON)
    endif(DEFINED SCALUQ_CUDA_ARCH)
    find_program(CUDA_NVCC_EXECUTABLE nvcc)
    if(CUDA_NVCC_EXECUTABLE)
        set(CMAKE_CUDA_COMPILER_WRAPPER ${CUDA_NVCC_EXECUTABLE})
        message(STATUS "Using nvcc_wrapper for CUDA compilation")
    else()
        message(SEND_ERROR "nvcc not found")
    endif()
endif(SCALUQ_USE_CUDA)
if(SCALUQ_USE_HIP)
    set(CMAKE_DISABLE_PRECOMPILE_HEADERS ON CACHE BOOL "Disable PCH to avoid error")
    set(Kokkos_ENABLE_HIP ON CACHE BOOL "Enable Kokkos HIP backend")
    if(DEFINED SCALUQ_HIP_ARCH)
        set(Kokkos_ARCH_${SCALUQ_HIP_ARCH} ON)
    endif(DEFINED SCALUQ_HIP_ARCH)
endif(SCALUQ_USE_HIP)
if(SCALUQ_USE_SYCL)
    set(CMAKE_DISABLE_PRECOMPILE_HEADERS ON CACHE BOOL "Disable PCH to avoid icpx offload bundler error")
    set(Kokkos_ENABLE_SYCL ON CACHE BOOL "Enable Kokkos SYCL backend")
    if(SCALUQ_SYCL_ACPP)
        # Experimental: AdaptiveCpp (acpp) instead of Intel oneAPI, e.g. for Apple Metal
        set(Kokkos_IMPL_SYCL_ACPP ON CACHE BOOL "Kokkos SYCL backend built with AdaptiveCpp")
        set(Kokkos_ENABLE_ONEDPL OFF CACHE BOOL "oneDPL is not available with AdaptiveCpp")
    endif()
    if(DEFINED SCALUQ_SYCL_ARCH)
        set(Kokkos_ARCH_${SCALUQ_SYCL_ARCH} ON)
    endif(DEFINED SCALUQ_SYCL_ARCH)
endif(SCALUQ_USE_SYCL)

### Fetch dependencies ###
option(SCALUQ_USE_INSTALLED_KOKKOS "Use an independently installed Kokkos package" OFF)
if(SCALUQ_USE_INSTALLED_KOKKOS)
    find_package(Kokkos CONFIG REQUIRED)
    set(EIGEN_BUILD_CMAKE_PACKAGE ON)
    set(JSON_Install ON)
else()
    FetchContent_Declare(
        kokkos
        GIT_REPOSITORY https://github.com/kokkos/kokkos
        GIT_TAG d9397f95a04a0334d327647e64ab7f1882ca0664 # 5.2.0
    )
    FetchContent_MakeAvailable(kokkos)
    set_property(TARGET kokkoscore PROPERTY POSITION_INDEPENDENT_CODE ON)
endif()

# Eigen
FetchContent_Declare(
    eigen
    GIT_REPOSITORY https://gitlab.com/libeigen/eigen
    GIT_TAG b396a6fbb2e173f52edb3360485dedf3389ef830 # Since Eigen has not released since 3.4.0(3 years ago), a commit hash is directly specified.
)
FetchContent_MakeAvailable(eigen)

# nlohmann_json
FetchContent_Declare(
    json
    # The official tagged source archive provides a fallback if release assets are unavailable.
    URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
        https://codeload.github.com/nlohmann/json/tar.gz/refs/tags/v3.11.3
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(json)
install(DIRECTORY ${json_SOURCE_DIR}/single_include/nlohmann DESTINATION include)

# nanobind
if(SKBUILD)
    find_package(Python 3.9
        REQUIRED COMPONENTS Interpreter Development.Module
        OPTIONAL_COMPONENTS Development.SABIModule)
    if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
        set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build." FORCE)
        set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "MinSizeRel" "RelWithDebInfo")
    endif()
    
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE NB_DIR)
    list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}")
    find_package(nanobind CONFIG REQUIRED)
endif(SKBUILD)

# Google test
if(SCALUQ_USE_TEST)
    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest
        GIT_TAG release-1.12.1
    )
    FetchContent_MakeAvailable(googletest)
else()
    message(STATUS "Skip downloading googletest")
endif(SCALUQ_USE_TEST)

### Static analysis options ###
if(SCALUQ_STATIC_ANALYSIS)
    add_compile_definitions(SCALUQ_STATIC_ANALYSIS)
    set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
endif()

set(SCALUQ_LIBRARIES)
list(APPEND SCALUQ_LIBRARIES scaluq_base)
add_library(scaluq_base)

set(SCALUQ_PRECISION_DEFINITIONS)
set(SCALUQ_PRECISION_VALUES)
set(SCALUQ_PRECISION_NAMES)
if(SCALUQ_FLOAT16)
    list(APPEND SCALUQ_PRECISION_DEFINITIONS SCALUQ_FLOAT16)
    list(APPEND SCALUQ_PRECISION_VALUES F16)
    list(APPEND SCALUQ_PRECISION_NAMES f16)
endif()
if(SCALUQ_FLOAT32)
    list(APPEND SCALUQ_PRECISION_DEFINITIONS SCALUQ_FLOAT32)
    list(APPEND SCALUQ_PRECISION_VALUES F32)
    list(APPEND SCALUQ_PRECISION_NAMES f32)
endif()
if(SCALUQ_FLOAT64)
    list(APPEND SCALUQ_PRECISION_DEFINITIONS SCALUQ_FLOAT64)
    list(APPEND SCALUQ_PRECISION_VALUES F64)
    list(APPEND SCALUQ_PRECISION_NAMES f64)
endif()
if(SCALUQ_BFLOAT16)
    list(APPEND SCALUQ_PRECISION_DEFINITIONS SCALUQ_BFLOAT16)
    list(APPEND SCALUQ_PRECISION_VALUES BF16)
    list(APPEND SCALUQ_PRECISION_NAMES bf16)
endif()
list_max_idx(SCALUQ_PRECISION_VALUES precision_max_idx)

set(SCALUQ_SPACE_NAMES)
set(SCALUQ_SPACE_VALUES)
list(APPEND SCALUQ_SPACE_NAMES default)
list(APPEND SCALUQ_SPACE_VALUES Default)
if(SCALUQ_USE_CUDA OR SCALUQ_USE_HIP OR SCALUQ_USE_SYCL)
    list(APPEND SCALUQ_SPACE_NAMES host)
    list(APPEND SCALUQ_SPACE_VALUES Host)
endif()
list(APPEND SCALUQ_SPACE_NAMES host_serial)
list(APPEND SCALUQ_SPACE_VALUES HostSerial)
list_max_idx(SCALUQ_SPACE_VALUES space_max_idx)

foreach(space_idx RANGE 0 ${space_max_idx})
    list(GET SCALUQ_SPACE_NAMES ${space_idx} SPACE)
    list(GET SCALUQ_SPACE_VALUES ${space_idx} SPACE_VALUE)

    if(SCALUQ_STATIC_ANALYSIS AND NOT SPACE_VALUE STREQUAL "Default")
        continue()
    endif()

    foreach(precision_idx RANGE 0 ${precision_max_idx})
        list(GET SCALUQ_PRECISION_DEFINITIONS ${precision_idx} DEF)
        list(GET SCALUQ_PRECISION_NAMES ${precision_idx} PRECISION)
        list(GET SCALUQ_PRECISION_VALUES ${precision_idx} PRECISION_VALUE)

        set(LIBRARY scaluq_${SPACE}_${PRECISION})
        list(APPEND SCALUQ_LIBRARIES ${LIBRARY})
        add_library(${LIBRARY})
        target_compile_definitions(${LIBRARY} PUBLIC ${DEF})
        target_compile_definitions(${LIBRARY} PRIVATE SCALUQ_INTERNAL_PREC=${PRECISION_VALUE} SCALUQ_INTERNAL_SPACE=${SPACE_VALUE})
    endforeach()
endforeach()

foreach(LIBRARY IN LISTS SCALUQ_LIBRARIES)
    target_compile_definitions(${LIBRARY} PRIVATE ${SCALUQ_PRECISION_DEFINITIONS})
    set_property(TARGET ${LIBRARY} PROPERTY POSITION_INDEPENDENT_CODE ON)
endforeach()

add_library(scaluq INTERFACE)
target_link_libraries(scaluq INTERFACE ${SCALUQ_LIBRARIES})

### Compiler options ###
# Standard
if(SCALUQ_USE_CUDA)
    target_compile_features(scaluq_base PUBLIC cxx_std_20)
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_features(scaluq_base PUBLIC cxx_std_23)
else()
    target_compile_features(scaluq_base PUBLIC cxx_std_20)
endif()

# Warning
target_compile_options(scaluq_base PUBLIC
    -Wall
    -Wextra
    -Wunused-parameter
    # -Wshadow
    # -pedantic
    -Wsign-compare
    -Wtype-limits
    -Wuninitialized
)

if(SCALUQ_USE_CUDA)
    target_compile_definitions(scaluq_base PUBLIC SCALUQ_USE_CUDA)
    if(SCALUQ_CUDA_F32_FAST_REDUCTIONS)
        target_compile_definitions(scaluq_base PUBLIC SCALUQ_CUDA_F32_FAST_REDUCTIONS)
    endif()
    target_compile_definitions(scaluq_base PUBLIC JSON_HAS_RANGES=0) # cite: https://github.com/nlohmann/json/issues/3907
    # to remove tremendous warnings of Eigen
    target_compile_options(scaluq_base PUBLIC
        -Wno-unknown-pragmas
        -Wno-deprecated-enum-enum-conversion
        --expt-relaxed-constexpr
        -Werror=cross-execution-space-call # prevent call of non __device__ function in device call
        -DEIGEN_NO_CUDA
        "SHELL:-Xcudafe --diag_suppress=1675" # for suppressing warning of Eigen
        "SHELL:-Xcudafe --diag_suppress=186"
    ) 
endif()

if(SCALUQ_USE_HIP)
    enable_language(HIP)
    target_compile_definitions(scaluq_base PUBLIC SCALUQ_USE_HIP)
    target_compile_options(scaluq_base PUBLIC
        -Wno-deprecated-attributes
    )
endif()

if(SCALUQ_USE_SYCL)
    target_compile_definitions(scaluq_base PUBLIC SCALUQ_USE_SYCL)
    if(SCALUQ_SYCL_ACPP)
        # Apple GPUs (AdaptiveCpp Metal backend) cannot run double in kernels
        target_compile_definitions(scaluq_base PUBLIC SCALUQ_SYCL_ACPP SCALUQ_NO_DEVICE_DOUBLE)
    else()
        target_compile_options(scaluq_base PUBLIC -fsycl)
        target_link_options(scaluq_base PUBLIC -fsycl)
    endif()
endif()

if(SCALUQ_USE_DEVICE)
    target_compile_definitions(scaluq_base PUBLIC SCALUQ_USE_DEVICE)
endif()

# Enable pthread
target_compile_options(scaluq_base PUBLIC -pthread)

# Enable openmp
if(SCALUQ_USE_OMP)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        target_compile_options(scaluq_base PUBLIC -qopenmp)
    else()
        target_compile_options(scaluq_base PUBLIC -fopenmp)
    endif()
endif()

# Debug options
if ((${CMAKE_SYSTEM_NAME} MATCHES "Darwin") OR CMAKE_CUDA_COMPILER)
target_compile_options(scaluq_base PUBLIC $<IF:$<CONFIG:Debug>,-O0 -g,-O3>)
else()
target_compile_options(scaluq_base PUBLIC $<IF:$<CONFIG:Debug>,-O0 -g -fsanitize=address$<COMMA>undefined,-O3>)
target_link_options(scaluq_base PUBLIC $<$<CONFIG:Debug>:-fsanitize=address$<COMMA>undefined>)
endif()

### Linker option ###
if (SCALUQ_USE_MOLD AND UNIX AND NOT APPLE)
    find_program(MOLD_PATH mold)
    if (MOLD_PATH)
        message(STATUS "mold linker found at ${MOLD_PATH}. Enabling for faster builds.")
        add_link_options("-fuse-ld=mold")
    else()
        message(STATUS "mold linker not found. Falling back to default linker.")
    endif (MOLD_PATH)
endif()

### Add subdirectories ###
add_subdirectory(src)
if(SKBUILD)
    add_subdirectory(python)
endif(SKBUILD)
if(SCALUQ_USE_TEST)
    enable_testing()
    add_subdirectory(tests)
endif(SCALUQ_USE_TEST)
if(SCALUQ_USE_EXE)
    add_subdirectory(exe)
endif(SCALUQ_USE_EXE)

# python
if(SKBUILD)
    add_custom_target(
        python
        DEPENDS scaluq_core
    )
endif(SKBUILD)

# clang-tidy
find_program(CLANG_TIDY "clang-tidy")
if(CLANG_TIDY)
    file(GLOB_RECURSE ALL_CXX_TIDY_SOURCE_FILES
        ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp
    )
    # clang-tidy may not use the same default header search paths as the
    # configured compiler. Pass the paths detected by CMake explicitly so that
    # clang-tidy can find the toolchain's C++ standard library headers.
    set(_tidy_args -p=${CMAKE_BINARY_DIR})
    foreach(_include_dir IN LISTS CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES)
        list(APPEND _tidy_args "--extra-arg=-isystem${_include_dir}")
    endforeach()
    set(_tidy_commands "")
    foreach(_src ${ALL_CXX_TIDY_SOURCE_FILES})
        list(APPEND _tidy_commands
            COMMAND ${CMAKE_COMMAND} -E echo "[clang-tidy] ${_src}"
            COMMAND ${CLANG_TIDY} ${_tidy_args} ${_src}
        )
    endforeach()
    add_custom_target(
        clang-tidy
        # workaround for https://gitlab.kitware.com/cmake/cmake/-/work_items/25657 : remove unintentionally inserted modmap
        COMMAND sed -i 's/@[^ ]*\\.modmap//g' ${CMAKE_BINARY_DIR}/compile_commands.json
        ${_tidy_commands}
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        USES_TERMINAL
    )
endif()

# format
find_program(CLANG_FORMAT "clang-format")
if(CLANG_FORMAT)
    file(GLOB_RECURSE ALL_CXX_SOURCE_FILES
        ${CMAKE_CURRENT_SOURCE_DIR}/scaluq/*.[ch]pp
        ${CMAKE_CURRENT_SOURCE_DIR}/scaluq/*.[ch]
        ${CMAKE_CURRENT_SOURCE_DIR}/test/*.[ch]pp
        ${CMAKE_CURRENT_SOURCE_DIR}/test/*.[ch]
        ${CMAKE_CURRENT_SOURCE_DIR}/python/*.[ch]pp
        ${CMAKE_CURRENT_SOURCE_DIR}/python/*.[ch]
    )
    add_custom_target(
        format
        COMMAND clang-format
		-style=file
        -i
        ${ALL_CXX_SOURCE_FILES}
    )
endif()
