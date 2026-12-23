# CNN shape classification

Example for the `g_nnet` library. For prerequisites, build instructions, and shared utilities, see [`../README.md`](../README.md).

A hybrid (`g_cnn`) network that recognizes simple shapes in small 8×8 grayscale
images: `square`, `circle`, or `cross`.

## Network

The network combines a convolutional front end (`Conv2D` + `MaxPool2D`) with
a dense classifier:

1. **Input** — 1 grayscale image of 8×8 pixels (64 input values).
2. **Convolution layer 1** — 4 filters of size 3×3, GELU activation. Each
   filter learns a small pattern and produces one 8×8 feature map, so this
   stage outputs 4 maps (4×8×8).
3. **Max-pooling 1** — 2×2 pooling (stride 2). Shrinks each map from 8×8 to
   4×4 by keeping the strongest signal (4×4×4).
4. **Convolution layer 2** — 8 filters of size 3×3, GELU activation. Produces
   8 feature maps of 4×4 (8×4×4).
5. **Max-pooling 2** — 2×2 pooling (stride 2). Shrinks each map from 4×4 to
   2×2, giving 8×2×2 = **32** values in total.
6. **Dense hidden layer** — 16 neurons, GELU activation. Takes those 32 values
   and combines them.
7. **Dense output layer** — 3 neurons, SOFTMAX activation (one score per class:
   `square`, `circle`, `cross`).

In short: **8×8 image → 4 conv filters → pool → 8 conv filters → pool → 16 neurons → 3 outputs**.

Layout lives in `cnn_layout.{h,c}` (`cnn_layout_t` bundles the `g_cnn_t`,
stage objects, dense pages, and input/target vector views; generated with
[`../../tools/generate_cnn_layout.py`](../../tools/generate_cnn_layout.py)).

## Data

`shapes_dataset.py` renders synthetic 8×8 images analytically (no downloads):
balanced classes with center jitter, size variation, and additive pixel noise
clipped to `[0.0, 1.0]`. Inputs are flattened to 64 floats; targets are
one-hot vectors of 3 values. The `.set*` files are generated artifacts
(git-ignored); create them with the tooling below if absent.

| File | Content |
|---|---|
| `cnn_dataset.set1`, `cnn_outputs.set1` | 2400 noisy training samples (`--noise-max 0.08`). |
| `cnn_dataset.set2`, `cnn_outputs.set2` | 300 validation samples (noise 0.05). |

## Modes

Modes are explicit (one of `-t`, `-i`, `-v` is required):

| Mode | Behavior |
|---|---|
| `-t`, `--train` | Train online, one sample at a time; save outputs and final weights. |
| `-i`, `--infer` | Forward-only; save outputs. |
| `-v`, `--valid` | Forward, binarize outputs, compare with targets, print accuracy. |

## Options

File options (defaults are filenames resolved in the current directory):

| Option | Default | Purpose |
|---|---|---|
| `-w`, `--weights-cfg` | `cnn_weights.cfg` | Input weights. If missing, random weights are created and saved here first. |
| `-d`, `--dataset-set` | `cnn_dataset.set1` | Input samples. |
| `-s`, `--outputs-set` | `cnn_outputs.set1` | Target outputs (train/validate). |
| `-x`, `--weights-out` | `cnn_weights.out` | Trained weights written after training. |
| `-o`, `--outputs-out` | `cnn_outputs.out` | Network outputs written per sample. |
| `-e`, `--epochs` | `1` | Number of training epochs. |
| `-h`, `--help` | — | Usage summary. |

## Run

From the repository root (after building; see [`../README.md`](../README.md)):

```sh
cd build

./examples/g_cnn_shapes/g_cnn_shapes -t \
    -w cnn_weights_init.cfg \
    -d ../examples/g_cnn_shapes/cnn_dataset.set1 \
    -s ../examples/g_cnn_shapes/cnn_outputs.set1 \
    -x cnn_weights_trained.cfg

./examples/g_cnn_shapes/g_cnn_shapes -v \
    -w cnn_weights_trained.cfg \
    -d ../examples/g_cnn_shapes/cnn_dataset.set2 \
    -s ../examples/g_cnn_shapes/cnn_outputs.set2
```

Training is required first: `-w` holds the starting weights (created randomly
if missing), and `-x` stores the trained weights that validation reads back
through `-w`. On a fresh build, validating without training would use newly
created random weights. Training runs online one sample at a time and writes
the conv and dense weights; validation prints overall and per-class accuracy.
One epoch (the default; set with `-e, --epochs <n>`) typically reaches 98 % or
better on the validation set.

## Data formats

Datasets (`.set`) hold one sample per line, comma-separated floats: 64
flattened pixel inputs and 3 one-hot target outputs. Weight files use the same
comma-separated text format and `#` remarks as the dense examples, extended
for convolution stages:

- `# Conv k weights`: matrix of `out_c` rows by `in_c × kh × kw` columns
  (`W[o][i][ky][kx]` order).
- `# Conv k bias`: matrix of `out_c` rows by 1 column.
- `# Layer k weights`: dense page matrices (`fan_in + 1` columns, bias last).

The reader skips `#` lines anywhere, so remarks are optional on input.
Generated dataset (`.set*`) files are git-ignored, and trained weights should
not be committed.

## Python tools

Regenerate the layout from this directory with:

```sh
python3 ../../tools/generate_cnn_layout.py --preset shapes --output-dir .
```

Add `--overwrite` to replace existing files; otherwise the generator refuses
to overwrite them.

Generate both dataset sets from this directory (missing size or noise options
are prompted interactively):

```sh
python3 shapes_dataset.py --size 2400 --noise-max 0.08 --seed 42
```
