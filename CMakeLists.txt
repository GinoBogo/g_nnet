cmake_minimum_required(VERSION 3.10)

# Fallback to gcc/g++ if clang/clang++ are not available.
find_program(CMAKE_C_COMPILER NAMES clang gcc)
find_program(CMAKE_CXX_COMPILER NAMES clang++ g++)

project(g_nnet VERSION 1.0)

# SIMD / vectorization-friendly build flags.
if(MSVC)
    add_compile_options(/O2 /fp:fast /arch:AVX2)
elseif(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-O3 -march=native -fno-math-errno -fno-trapping-math)
endif()

enable_testing()

# Add examples
add_subdirectory(examples/g_mlp_7segment_led)
add_subdirectory(examples/g_mlp_iris)
add_subdirectory(examples/g_mlp_wave_surface)
add_subdirectory(examples/g_cnn_shapes)

# Add tests
add_subdirectory(tests)
