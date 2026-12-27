cmake_minimum_required(VERSION 3.10)

# Fallback to gcc/g++ if clang/clang++ are not available.
find_program(CMAKE_C_COMPILER NAMES clang gcc)
find_program(CMAKE_CXX_COMPILER NAMES clang++ g++)

project(g_nnet VERSION 1.0)

# Shared compiler/optimization/vectorization settings.
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/BuildOptions.cmake)

enable_testing()

# Add examples
add_subdirectory(examples/g_mlp_7segment_led)
add_subdirectory(examples/g_mlp_iris)
add_subdirectory(examples/g_mlp_wave_surface)
add_subdirectory(examples/g_rnn_sine_forecast)
add_subdirectory(examples/g_cnn_shapes)

# Add tests
add_subdirectory(tests)
