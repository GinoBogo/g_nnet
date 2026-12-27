cmake_minimum_required(VERSION 3.10)

project(g_mlp_7segment_led VERSION 1.0)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(${CMAKE_CURRENT_LIST_DIR}/../../cmake/BuildOptions.cmake)

include_directories(
    ../
    ../../src
)

add_executable(
    "g_mlp_7segment_led"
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

target_link_libraries("g_mlp_7segment_led" m)

# target_compile_definitions(g_mlp_7segment_led PUBLIC MY_MACRO=1)
