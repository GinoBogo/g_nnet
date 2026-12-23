# Examples

Example applications for the `g_nnet` library in `../src/`, including
feed-forward (`g_mlp`) and convolutional (`g_cnn`) networks. Each example
lives in its own subdirectory with its own build target and assets. Data IO
helpers shared between examples live at this level; Python tooling lives in
[`../tools/`](../tools/).

![MLP layout generator](./docs/images/generator_mlp_layout.png)
![CNN layout generator](./docs/images/generator_cnn_layout.png)

## Contents

Shared utilities:

| Path | Description |
|---|---|
| `data_reader.{c,h}`, `data_writer.{c,h}` | Float vector/matrix text IO. Reader skips `#` comment lines; writer emits `#` remark lines and `%14.6e` comma-separated values. |
| [`../tools/generate_mlp_layout.py`](../tools/generate_mlp_layout.py) | Generates `mlp_layout.h/.c` for a feed-forward network (buffers + page wiring). Beginner-friendly interactive wizard (task/size/complexity) or manual/CLI (`--layers/--activations/--learning-rates/--lr-bases/--momentums/--loss/...`); also emits `mlp_layout_apply_training_defaults()`. |
| [`../tools/generate_cnn_layout.py`](../tools/generate_cnn_layout.py) | Generates `cnn_layout.h/.c` for a CNN (conv/pool stages + dense head). Flet UI (image size/type, tree stage/dense editors where clicking a layer expands or collapses its editable per-layer LR, LR base, momentum, and conv per-stage schedule, plus global momentum/LR decay/LR multiplier and a horizontally scrolling live preview) with non-interactive `--preset shapes`, easy text wizard (`--cli`/`--wizard`), detailed prompts (`--manual`), scoped CLI lists (`--conv-*`, `--dense-*`), JSON `--load`/`--save` overrides, and overwrite protection (`--overwrite`); falls back to the `shapes` preset when not interactive. Also emits training defaults (`cnn_layout_apply_training_defaults()`). |
| [`../tools/copy_file_lines.py`](../tools/copy_file_lines.py) | Copy the first *N* lines of a file (`-i/-o/-n`). |
| [`../tools/split_file_lines.py`](../tools/split_file_lines.py) | Split a file into its first *N* lines and the remainder (`-i/-o1/-o2/-n`). |

Examples:

| Example | Description |
|---|---|
| [`g_mlp_7segment_led`](g_mlp_7segment_led/README.md) | 7-segment LED digit recognition: train, infer, and validate. |
| [`g_mlp_iris`](g_mlp_iris/README.md) | Iris flower classification: train, infer, and validate. |
| [`g_mlp_wave_surface`](g_mlp_wave_surface/README.md) | 2D damped wave-surface regression: train, infer, and validate. |
| [`g_cnn_shapes`](g_cnn_shapes/README.md) | Synthetic 8×8 shape classification with Conv2D/MaxPool2D layers: train, infer, and validate. |

## Prerequisites

- Clang and CMake ≥ 3.10 (examples and the library are C11).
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

## License

See [`../LICENSE`](../LICENSE).
