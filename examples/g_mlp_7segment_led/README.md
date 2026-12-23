# 7-segment LED digit recognition

Example for the `g_nnet` library. For prerequisites, build instructions, and shared utilities, see [`../README.md`](../README.md).

A feed-forward (`g_mlp`) network that recognizes digits from noisy 7-segment
display patterns.

## Network

The network has **4 layers** (3 weight layers):

1. **Input layer** — 7 neurons (the 7 segments, on/off).
2. **Hidden layer 1** — 20 neurons, LEAKY_RELU activation.
3. **Hidden layer 2** — 20 neurons, LEAKY_RELU activation.
4. **Output layer** — 10 neurons (one per digit 0–9), SIGMOID activation.

In short: **7 → 20 → 20 → 10**.

Layout lives in `mlp_layout.{h,c}` (generated with
[`../../tools/generate_mlp_layout.py`](../../tools/generate_mlp_layout.py)).

## Data

`dataset_7segment_led.py` synthesizes noisy 7-segment patterns (no downloads):
7 binary segments per sample plus uniform noise clipped to `[0.0, 1.0]`;
targets are one-hot vectors of 10 values. The `.set*` files are generated
artifacts (git-ignored); create them with the tooling below if absent.

| File | Content |
|---|---|
| `mlp_dataset.set1`, `mlp_outputs.set1` | Training samples (noisy 7-segment patterns). |
| `mlp_dataset.set2`, `mlp_outputs.set2` | Validation samples. |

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

./examples/g_mlp_7segment_led/g_mlp_7segment_led -t \
    -w mlp_weights_init.cfg \
    -d ../examples/g_mlp_7segment_led/mlp_dataset.set1 \
    -s ../examples/g_mlp_7segment_led/mlp_outputs.set1 \
    -x mlp_weights_trained.cfg

./examples/g_mlp_7segment_led/g_mlp_7segment_led -v \
    -w cnn_weights_trained.cfg \
    -d ../examples/g_mlp_7segment_led/mlp_dataset.set2 \
    -s ../examples/g_mlp_7segment_led/mlp_outputs.set2
```

Training is required first: `-w` holds the starting weights (created randomly
if missing), and `-x` stores the trained weights that validation reads back
through `-w`. On a fresh build, validating without training would use newly
created random weights (about 20 % accuracy).

## Data formats

Datasets (`.set`) hold one sample per line, comma-separated floats: 7 segment
inputs and 10 one-hot target outputs. Trained weight files (`.cfg`) consist of
`# Layer k weights` remark lines followed by one matrix row per neuron:
`fan_in + 1` floats each (bias in the last column). The reader skips `#` lines
anywhere, so remarks are optional on input. Generated dataset (`.set*`) files
are git-ignored, and trained weights should not be committed.

## Python tools

Regenerate the layout from this directory with:

```sh
python3 ../../tools/generate_mlp_layout.py \
    --layers 7,20,20,10 \
    --activations LEAKY_RELU,LEAKY_RELU,SIGMOID --output-dir .
```

Add `--overwrite` to replace existing files; otherwise the generator refuses
to overwrite them.

Generate a dataset pair from this directory (missing options are prompted
interactively):

```sh
python3 dataset_7segment_led.py \
    --size 2500 --error-max 0.1 --seed 42 \
    --dataset-file mlp_dataset.set --outputs-file mlp_outputs.set
```

Split an existing combined input/output pair into train and validation sets
with [`../../tools/split_file_lines.py`](../../tools/split_file_lines.py) (see
[shared utilities](../README.md#contents)); run it once for the inputs and once
for the outputs. Convert exact or noisy pattern CSVs to one-hot targets with:

```sh
python3 convert_7segment_to_digits.py \
    -i mlp_outputs.csv -o mlp_outputs.set
```

Typical pipeline: generate → split into sets → (optionally) regenerate the
layout → build → train → validate.
