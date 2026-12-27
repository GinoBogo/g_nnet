# Examples

Example applications for the `g_nnet` library in `../src/`, including
feed-forward (`g_mlp`), convolutional (`g_cnn`), and recurrent (`g_rnn`)
networks. Each example lives in its own subdirectory with its own build target
and assets. Data IO helpers shared between examples live at this level; Python
tooling lives in [`../tools/`](../tools/).

## Contents

Shared utilities:

| Path | Description |
|---|---|
| `data_reader.{c,h}`, `data_writer.{c,h}` | Float vector/matrix text IO. Reader skips `#` comment lines; writer emits `#` remark lines and `%14.6e` comma-separated values. |
| [`../tools/generate_mlp_layout.py`](../tools/generate_mlp_layout.py) | Generates `mlp_layout.h/.c` for a feed-forward network (buffers + page wiring). Beginner-friendly interactive wizard (task/size/complexity) or manual/CLI (`--layers/--activations/--learning-rates/--lr-bases/--momentums/--loss/...`); also emits `mlp_layout_apply_training_defaults()`. |
| [`../tools/generate_cnn_layout.py`](../tools/generate_cnn_layout.py) | Generates `cnn_layout.h/.c` for a CNN (conv/pool stages + dense head). Flet UI (image size/type, tree stage/dense editors where clicking a layer expands or collapses its editable per-layer LR, LR base, momentum, and conv per-stage schedule, plus global momentum/LR decay/LR multiplier and a horizontally scrolling live preview) with non-interactive `--preset shapes`, easy text wizard (`--cli`/`--wizard`), detailed prompts (`--manual`), scoped CLI lists (`--conv-*`, `--dense-*`), JSON `--load`/`--save` overrides, and overwrite protection (`--overwrite`); falls back to the `shapes` preset when not interactive. Also emits training defaults (`cnn_layout_apply_training_defaults()`). |
| [`../tools/generate_rnn_layout.py`](../tools/generate_rnn_layout.py) | Generates `rnn_layout.h/.c` for an Elman RNN (`g_rnn_t` + `g_elman_t`, optional MLP head). Supports Flet UI, presets (`--preset simple`, `--preset stacked`, `--preset dense`), text wizards (`--cli`/`--wizard`), manual prompts (`--manual`), JSON `--load`/`--save`, and `--overwrite`; also emits `rnn_layout_apply_training_defaults()`. |
| [`../tools/copy_file_lines.py`](../tools/copy_file_lines.py) | Copy the first *N* lines of a file (`-i/-o/-n`). |
| [`../tools/split_file_lines.py`](../tools/split_file_lines.py) | Split a file into its first *N* lines and the remainder (`-i/-o1/-o2/-n`). |

Examples:

| Example | Description |
|---|---|
| [`g_mlp_7segment_led`](g_mlp_7segment_led/README.md) | 7-segment LED digit recognition: train, infer, and validate. |
| [`g_mlp_iris`](g_mlp_iris/README.md) | Iris flower classification: train, infer, and validate. |
| [`g_mlp_wave_surface`](g_mlp_wave_surface/README.md) | 2D damped wave-surface regression: train, infer, and validate. |
| [`g_rnn_sine_forecast`](g_rnn_sine_forecast/README.md) | 1D sine-wave sequence forecasting with stacked Elman RNN layers: train, infer, and validate. |
| [`g_cnn_shapes`](g_cnn_shapes/README.md) | Synthetic 8×8 shape classification with Conv2D/MaxPool2D layers: train, infer, and validate. |

## Prerequisites

- Clang or GCC and CMake ≥ 3.10 (examples and the library are C11).
- Python 3 (scripts only).

## Build

From the repository root:

```sh
./build.sh            # or: cmake -S . -B build && cmake --build build
```

This builds the library tests and every example. Each example binary lands
at `build/examples/<name>/<name>`.

Every C example is then run from inside `build/`:

```sh
cd build
```

Its data lives in the repository's `examples/<name>/`, so commands use
`./examples/<name>/<name>` for the binary and `../examples/<name>/...` for
the files. Paths are relative to the working directory, not to the binary:
from `build/examples/<name>/` one more `../` level is needed.

## Build flags and vectorization

All targets share `cmake/BuildOptions.cmake` (included by the root and by each
example, including standalone builds). Defaults:

- C11 with GNU extensions (`-std=gnu11`) for GCC/Clang, applied explicitly so
  the dialect is identical across CMake versions; `-pedantic` is enabled. Use
  `-std=c11` instead if strict conformance is required.
- Optimization: `-O3` for Release/RelWithDebInfo/MinSizeRel and for an empty
  build type, `-O0` for Debug. Override with `-DG_NNET_OPTIMIZATION=-O2`.
- Architecture: `x86-64-v2` (SSE4.2/POPCNT) on x86-64 when the compiler
  supports it, falling back to plain `x86-64`; no override on other
  architectures. `x86-64-v3`/AVX2 is opt-in (`-DG_NNET_MARCH=-march=x86-64-v3`
  or `-DG_NNET_NATIVE_ARCH=ON`) because not every x86-64 CPU supports AVX2.
  MSVC uses `/arch:AVX2` on x86/x64 and `/arch:ARM64` on ARM64.
- Floating point: `-fno-math-errno -fno-trapping-math` (GCC/Clang) or
  `/fp:precise` (MSVC). `-ffast-math` is **not** enabled by default; set
  `-DG_NNET_FAST_MATH=ON` to opt in.
- Vectorization: explicit `-ftree-vectorize` with `-O2`/`-O3` on GCC/Clang.
  Elementwise/AXPY loops are expected to vectorize; FP reductions may not
  vectorize under strict floating point (notably Clang).
- Warnings: `-Wall -Wextra -pedantic` (GCC/Clang) or `/W4` (MSVC);
  `-DG_NNET_WERROR=ON` makes them errors.

Standalone example builds work (`cmake -S examples/g_mlp_iris -B ...`) but compile
`src/` separately per build, so they do not share object files with other
examples; building from the root is preferred.

To check vectorization, configure with `-DG_NNET_VECTOR_REPORT=ON` and inspect
the build log, or run the compiler directly, e.g.:

```sh
clang -O3 -march=x86-64-v2 -fno-math-errno -fno-trapping-math \
    -Rpass=loop-vectorize -Rpass-missed=loop-vectorize -c src/g_conv.c
gcc -O3 -march=x86-64-v2 -fno-math-errno -fno-trapping-math \
    -fopt-info-vec-optimized -c src/g_conv.c
```

## License

See [`../LICENSE`](../LICENSE).
