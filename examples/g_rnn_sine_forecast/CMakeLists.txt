cmake_minimum_required(VERSION 3.10)

project(g_rnn_sine_forecast VERSION 1.0)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(${CMAKE_CURRENT_LIST_DIR}/../../cmake/BuildOptions.cmake)

include_directories(
    ../
    ../../src
)

add_executable(
    "g_rnn_sine_forecast"
    "../../src/g_act_func.c"
    "../../src/g_container.c"
    "../../src/g_elman.c"
    "../../src/g_layer.c"
    "../../src/g_mlp.c"
    "../../src/g_neuron.c"
    "../../src/g_page.c"
    "../../src/g_random.c"
    "../../src/g_rnn.c"
    "../data_reader.c"
    "../data_writer.c"
    "rnn_layout.c"
    "main.c"
)

target_link_libraries("g_rnn_sine_forecast" m)

# target_compile_definitions(g_rnn_sine_forecast PUBLIC MY_MACRO=1)
