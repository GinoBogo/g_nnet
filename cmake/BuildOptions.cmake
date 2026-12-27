# BuildOptions.cmake
# Shared build settings for g_nnet.
#
# Include once per directory scope, e.g. from the root:
#   include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/BuildOptions.cmake)
# or from a standalone example:
#   include(${CMAKE_CURRENT_LIST_DIR}/../../cmake/BuildOptions.cmake)
#
# Cache options:
#   G_NNET_NATIVE_ARCH     Use native architecture flags (default OFF)
#   G_NNET_MARCH           Override architecture flag (default: baseline)
#   G_NNET_OPTIMIZATION    Override optimization level (GCC/Clang, e.g. -O2)
#   G_NNET_FAST_MATH       Enable -ffast-math / /fp:fast (default OFF)
#   G_NNET_WERROR          Treat warnings as errors (default OFF)
#   G_NNET_VECTOR_REPORT   Emit vectorization reports (default OFF)

# Explicit dialect for GCC/Clang so builds are identical across CMake
# versions (CMake 4.x no longer honors CMAKE_C_EXTENSION). Change to
# -std=c11 here if strict conformance is required.
if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    set(G_NNET_STD_FLAGS -std=gnu11)
else()
    set(G_NNET_STD_FLAGS "")
endif()

if(G_NNET_BUILD_OPTIONS_LOADED)
    return()
endif()
set(G_NNET_BUILD_OPTIONS_LOADED ON)

include(CheckCCompilerFlag)

set(G_NNET_NATIVE_ARCH OFF CACHE BOOL "Use native architecture flags")
set(G_NNET_MARCH "" CACHE STRING "Override architecture flag")
set(G_NNET_OPTIMIZATION "" CACHE STRING "Override optimization level (GCC/Clang)")
set(G_NNET_FAST_MATH OFF CACHE BOOL "Enable fast-math")
set(G_NNET_WERROR OFF CACHE BOOL "Treat warnings as errors")
set(G_NNET_VECTOR_REPORT OFF CACHE BOOL "Emit vectorization reports")
set_property(CACHE G_NNET_OPTIMIZATION PROPERTY STRINGS "" "-O0" "-O1" "-O2" "-O3")

# Optimization level.
if(MSVC)
    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
        set(G_NNET_OPT_FLAGS /Od)
    else()
        set(G_NNET_OPT_FLAGS /O2)
    endif()
else()
    if(G_NNET_OPTIMIZATION)
        set(G_NNET_OPT_FLAGS ${G_NNET_OPTIMIZATION})
    elseif(CMAKE_BUILD_TYPE STREQUAL "Debug")
        set(G_NNET_OPT_FLAGS -O0)
    else()
        set(G_NNET_OPT_FLAGS -O3)
    endif()
endif()

# Architecture flags.
set(G_NNET_ARCH_FLAGS "")
if(G_NNET_MARCH)
    set(G_NNET_ARCH_FLAGS ${G_NNET_MARCH})
elseif(MSVC)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "ARM64")
        set(G_NNET_ARCH_FLAGS /arch:ARM64)
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|x86)$")
        set(G_NNET_ARCH_FLAGS /arch:AVX2)
    endif()
elseif(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    if(G_NNET_NATIVE_ARCH)
        set(G_NNET_ARCH_FLAGS -march=native)
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|x86)$")
        # x86-64-v2 (SSE4.2/POPCNT) is a safe baseline. v3 requires AVX2 and
        # will SIGILL on CPUs without it, so it is opt-in via G_NNET_MARCH.
        check_c_compiler_flag(-march=x86-64-v2 G_NNET_HAS_X86_64_V2)
        if(G_NNET_HAS_X86_64_V2)
            set(G_NNET_ARCH_FLAGS -march=x86-64-v2)
        else()
            check_c_compiler_flag(-march=x86-64 G_NNET_HAS_X86_64)
            if(G_NNET_HAS_X86_64)
                set(G_NNET_ARCH_FLAGS -march=x86-64)
            endif()
        endif()
    endif()
endif()

# Floating-point flags.
set(G_NNET_FP_FLAGS "")
if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    if(G_NNET_FAST_MATH)
        set(G_NNET_FP_FLAGS -ffast-math)
    else()
        set(G_NNET_FP_FLAGS -fno-math-errno -fno-trapping-math)
    endif()
elseif(MSVC)
    if(G_NNET_FAST_MATH)
        set(G_NNET_FP_FLAGS /fp:fast)
    else()
        set(G_NNET_FP_FLAGS /fp:precise)
    endif()
endif()

# Vectorization.
set(G_NNET_VECTOR_FLAGS "")
if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang" AND NOT G_NNET_OPT_FLAGS MATCHES "^-O[01]$")
    set(G_NNET_VECTOR_FLAGS -ftree-vectorize)
    if(G_NNET_VECTOR_REPORT)
        if(CMAKE_C_COMPILER_ID MATCHES "Clang")
            set(G_NNET_VECTOR_FLAGS ${G_NNET_VECTOR_FLAGS}
                -Rpass=loop-vectorize -Rpass-missed=loop-vectorize)
        else()
            set(G_NNET_VECTOR_FLAGS ${G_NNET_VECTOR_FLAGS} -fopt-info-vec-optimized)
        endif()
    endif()
endif()

# Warnings.
set(G_NNET_WARNING_FLAGS "")
if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    set(G_NNET_WARNING_FLAGS -Wall -Wextra -pedantic)
elseif(MSVC)
    set(G_NNET_WARNING_FLAGS /W4)
endif()
if(G_NNET_WERROR)
    if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
        set(G_NNET_WARNING_FLAGS ${G_NNET_WARNING_FLAGS} -Werror)
    elseif(MSVC)
        set(G_NNET_WARNING_FLAGS ${G_NNET_WARNING_FLAGS} /WX)
    endif()
endif()

add_compile_options(
    ${G_NNET_OPT_FLAGS}
    ${G_NNET_ARCH_FLAGS}
    ${G_NNET_FP_FLAGS}
    ${G_NNET_VECTOR_FLAGS}
    ${G_NNET_WARNING_FLAGS}
    ${G_NNET_STD_FLAGS}
)
