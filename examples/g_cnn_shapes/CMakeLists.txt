cmake_minimum_required(VERSION 3.10)

project(g_cnn_shapes VERSION 1.0)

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
    "g_cnn_shapes"
    "../../src/g_act_func.c"
    "../../src/g_cnn.c"
    "../../src/g_container.c"
    "../../src/g_conv.c"
    "../../src/g_layer.c"
    "../../src/g_mlp.c"
    "../../src/g_neuron.c"
    "../../src/g_page.c"
    "../../src/g_pool.c"
    "../../src/g_random.c"
    "../data_reader.c"
    "../data_writer.c"
    "cnn_layout.c"
    "main.c"
)

target_link_libraries("g_cnn_shapes" m)

# target_compile_definitions(g_cnn_shapes PUBLIC MY_MACRO=1)
