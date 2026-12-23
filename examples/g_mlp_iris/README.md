# Iris flower classification

Example for the `g_nnet` library. For prerequisites, build instructions, and shared utilities, see [`../README.md`](../README.md).

A feed-forward (`g_mlp`) network that classifies an Iris flower into
`setosa`, `versicolor`, or `virginica` from sepal and petal measurements.

## Network

The network has **3 layers** (2 weight layers):

1. **Input layer** — 4 neurons (the four measurements in cm, normalized).
2. **Hidden layer** — 16 neurons, LEAKY_RELU activation.
3. **Output layer** — 3 neurons (one per species), SOFTMAX activation.

In short: **4 → 16 → 3**.

Layout lives in `mlp_layout.{h,c}` (generated with
[`../../tools/generate_mlp_layout.py`](../../tools/generate_mlp_layout.py)).

## Data

The dataset script embeds the canonical 150-record Iris dataset, so nothing is
downloaded. Inputs are the four measurements in cm, min-max normalized to
`[0.0, 1.0]`; targets are one-hot vectors of 3 values. `iris_dataset.py` writes
both sets in one run:

| File | Content |
|---|---|
| `mlp_dataset.set1`, `mlp_outputs.set1` | 2500 training samples, class-balanced and jittered (±0.02 by default) |
| `mlp_dataset.set2`, `mlp_outputs.set2` | The 150 clean canonical samples, used for validation |

The `.set*` files are generated artifacts (git-ignored); create them with the
tooling below if absent.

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
| `-w`, `--weights-cfg` | `mlp_weights.cfg` | Input weights. If missing, random weights are created and saved here first. |
| `-d`, `--dataset-set` | `mlp_dataset.set1` | Input samples. |
| `-s`, `--outputs-set` | `mlp_outputs.set1` | Target outputs (train/validate). |
| `-x`, `--weights-out` | `mlp_weights.out` | Trained weights written after training. |
| `-o`, `--outputs-out` | `mlp_outputs.out` | Network outputs written per sample. |
| `-h`, `--help` | — | Usage summary. |

## Run

From the repository root (after building; see [`../README.md`](../README.md)):

```sh
cd build

./examples/g_mlp_iris/g_mlp_iris -t \
    -w mlp_weights_init.cfg \
    -d ../examples/g_mlp_iris/mlp_dataset.set1 \
    -s ../examples/g_mlp_iris/mlp_outputs.set1 \
    -x mlp_weights_trained.cfg

./examples/g_mlp_iris/g_mlp_iris -v \
    -w mlp_weights_trained.cfg \
    -d ../examples/g_mlp_iris/mlp_dataset.set2 \
    -s ../examples/g_mlp_iris/mlp_outputs.set2
```

Training is required first: `-w` holds the starting weights (created randomly
if missing), and `-x` stores the trained weights that validation reads back
through `-w`. On a fresh build, validating without training would use newly
created random weights (about 20–35 % accuracy). One training pass typically
reaches 96–97 % on the 150-row validation set.

## Data formats

Datasets (`.set`) hold one sample per line, comma-separated floats: 4 input
measurements and 3 one-hot target outputs. Trained weight files (`.cfg`)
consist of `# Layer k weights` remark lines followed by one matrix row per
neuron: `fan_in + 1` floats each (bias in the last column). The reader skips
`#` lines anywhere, so remarks are optional on input. Generated dataset
(`.set*`) files are git-ignored, and trained weights should not be committed.

## Python tools

Regenerate the layout from this directory with:

```sh
python3 ../../tools/generate_mlp_layout.py \
    --layers 4,16,3 --activations LEAKY_RELU,SOFTMAX --output-dir .
```

Add `--overwrite` to replace existing files; otherwise the generator refuses
to overwrite them.

Generate both dataset sets from this directory (missing options are prompted
interactively):

```sh
python3 iris_dataset.py --size 2500 --noise-max 0.02 --seed 42
```
