cmake_minimum_required(VERSION 3.10)

project(g_mlp_wave_surface VERSION 1.0)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)

# set(CMAKE_BUILD_TYPE Debug)

# set(CMAKE_BUILD_TYPE Release)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_compile_options(-Wall -Wextra -pedantic)

include_directories(
    ../
    ../../src
)

add_executable(
    "g_mlp_wave_surface"
    "../../src/g_act_func.c"
    "../../src/g_container.c"
    "../../src/g_layer.c"
    "../../src/g_mlp.c"
    "../../src/g_neuron.c"
    "../../src/g_page.c"
    "../../src/g_random.c"
    "../data_reader.c"
    "../data_writer.c"
    "mlp_layout.c"
    "main.c"
)

target_link_libraries("g_mlp_wave_surface" m)

# target_compile_definitions(g_mlp_wave_surface PUBLIC MY_MACRO=1)
