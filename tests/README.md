# Tests

CMake tests for the `g_nnet` source. Run them with `ctest --output-on-failure`.

All tests use the same output style: failures print `FAIL [file:line] msg`, and every run ends with `N checks, M failures`.

## `test_g_mlp.c`

Tests the MLP layer and network. It checks:

- Random numbers and repeated initialization give the same results.
- Bad or unsafe setups are rejected.
- Activation functions work at normal and extreme values.
- Training steps run in the right order, and wrong orders do nothing.
- Loss functions and gradients are correct.
- Momentum and learning-rate changes behave as expected.
- Weights can be read and written safely.
- Edge cases such as bad shapes, aliasing, NaN/Inf, and tiny networks are handled.

## `test_g_cnn.c`

Tests convolution, pooling, and the hybrid CNN. It checks:

- Basic tensor and convolution operations.
- Convolution gradients against finite differences.
- Bad or unsafe setups are rejected.
- Pooling forward/backward and gradients.
- The full conv+pool+dense network, including momentum, learning rates, and seeded runs.

## `test_g_elman.c`

Tests the Elman recurrent layer. It checks:

- Setup and safety, including sizes, aliases, and required buffers.
- Seeded initialization and repeated runs.
- Forward passes and softmax.
- Step order and split steps.
- Gradients, including `de_dx`, against finite differences.
- Training with and without momentum.
- Weight get/set and velocity clearing.

## `test_g_rnn.c`

Tests the composite RNN. It checks:

- Setup and safety, including layer counts, sizes, aliases, and dense-mode rules.
- Seeded initialization and repeated runs.
- Step order, learning rates, and active-length sync.
- Single-layer MSE and cross-entropy behavior.
- Stacked forward/backward and gradients.
- Dense head training, lifecycle, and weight get/set.

## `test_no_alloc.c`

Checks that the library never allocates or frees memory. It uses static caller-owned buffers and traps any call to `malloc`, `calloc`, `realloc`, or `free`. It runs MLP, standalone layer, CNN, and RNN paths.