cmake_minimum_required(VERSION 3.10)

project(test_g_mlp VERSION 1.0)

set(CMAKE_C_STANDARD 11)

add_compile_options(-Wall -Wextra -pedantic)

include_directories(
    ../src
)

option(G_MLP_TEST_SANITIZERS "Build test_g_mlp with ASan/UBSan" ON)

add_executable(
    "test_g_mlp"
    "../src/g_act_func.c"
    "../src/g_container.c"
    "../src/g_layer.c"
    "../src/g_mlp.c"
    "../src/g_neuron.c"
    "../src/g_page.c"
    "../src/g_random.c"
    "test_g_mlp.c"
)

target_link_libraries("test_g_mlp" PRIVATE m)

if(G_MLP_TEST_SANITIZERS)
    target_compile_options("test_g_mlp" PRIVATE -fsanitize=address,undefined)
    target_link_libraries("test_g_mlp" PRIVATE -fsanitize=address,undefined)
endif()

add_test(NAME test_g_mlp COMMAND test_g_mlp)

add_executable(
    "test_g_cnn"
    "../src/g_act_func.c"
    "../src/g_cnn.c"
    "../src/g_container.c"
    "../src/g_conv.c"
    "../src/g_layer.c"
    "../src/g_mlp.c"
    "../src/g_neuron.c"
    "../src/g_page.c"
    "../src/g_pool.c"
    "../src/g_random.c"
    "test_g_cnn.c"
)

target_link_libraries("test_g_cnn" PRIVATE m)

if(G_MLP_TEST_SANITIZERS)
    target_compile_options("test_g_cnn" PRIVATE -fsanitize=address,undefined)
    target_link_libraries("test_g_cnn" PRIVATE -fsanitize=address,undefined)
endif()

add_test(NAME test_g_cnn COMMAND test_g_cnn)

add_executable(
    "test_g_elman"
    "../src/g_act_func.c"
    "../src/g_container.c"
    "../src/g_elman.c"
    "../src/g_page.c"
    "../src/g_random.c"
    "test_g_elman.c"
)

target_link_libraries("test_g_elman" PRIVATE m)

if(G_MLP_TEST_SANITIZERS)
    target_compile_options("test_g_elman" PRIVATE -fsanitize=address,undefined)
    target_link_libraries("test_g_elman" PRIVATE -fsanitize=address,undefined)
endif()

add_test(NAME test_g_elman COMMAND test_g_elman)

add_executable(
    "test_g_rnn"
    "../src/g_act_func.c"
    "../src/g_container.c"
    "../src/g_elman.c"
    "../src/g_layer.c"
    "../src/g_mlp.c"
    "../src/g_neuron.c"
    "../src/g_page.c"
    "../src/g_random.c"
    "../src/g_rnn.c"
    "test_g_rnn.c"
)

target_link_libraries("test_g_rnn" PRIVATE m)

if(G_MLP_TEST_SANITIZERS)
    target_compile_options("test_g_rnn" PRIVATE -fsanitize=address,undefined)
    target_link_libraries("test_g_rnn" PRIVATE -fsanitize=address,undefined)
endif()

add_test(NAME test_g_rnn COMMAND test_g_rnn)

# -----------------------------------------------------------------------------
# No-allocation contract check: link src/ with --wrap on the allocation
# symbols and run a smoke test that uses only caller-owned static buffers.
# Any library malloc/calloc/realloc/free traps.
# -----------------------------------------------------------------------------

add_executable(
    no_alloc_check
    "../src/g_act_func.c"
    "../src/g_cnn.c"
    "../src/g_container.c"
    "../src/g_conv.c"
    "../src/g_elman.c"
    "../src/g_layer.c"
    "../src/g_mlp.c"
    "../src/g_neuron.c"
    "../src/g_page.c"
    "../src/g_pool.c"
    "../src/g_random.c"
    "../src/g_rnn.c"
    "no_alloc_check.c"
)

target_link_libraries(no_alloc_check PRIVATE m)
target_link_options(
    no_alloc_check
    PRIVATE "-Wl,--wrap=malloc" "-Wl,--wrap=calloc" "-Wl,--wrap=realloc" "-Wl,--wrap=free"
)

add_test(NAME no_alloc_check COMMAND no_alloc_check)
