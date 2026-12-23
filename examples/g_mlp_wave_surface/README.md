# 2D wave surface approximation

Example for the `g_nnet` library. For prerequisites, build instructions, and shared utilities, see [`../README.md`](../README.md).

A feed-forward (`g_mlp`) regression network that approximates a continuous
scalar wave surface from 2D coordinates.

## Network

The network has **4 layers** (3 weight layers):

1. **Input layer** — 2 neurons (`x` and `y` in `[-1, 1]`).
2. **Hidden layer 1** — 32 neurons, TANH activation.
3. **Hidden layer 2** — 32 neurons, TANH activation.
4. **Output layer** — 1 neuron, LINEAR activation.

In short: **2 → 32 → 32 → 1**.

The target function is:

```text
f(x, y) = sin(3x) * cos(3y) * exp(-0.5 * (x^2 + y^2))
```

Training uses mean squared error (`LOSS_MSE`). Layout lives in
`mlp_layout.{h,c}` (generated with
[`../../tools/generate_mlp_layout.py`](../../tools/generate_mlp_layout.py)).

## Data

`wave_surface_dataset.py` samples the target analytically (no downloads).
Inputs are `(x, y)` coordinates; targets are one continuous scalar value.
The `.set*` files are generated artifacts (git-ignored); create them with the
tooling below if absent.

| File | Content |
|---|---|
| `mlp_dataset.set1`, `mlp_outputs.set1` | 5000 random training points with optional uniform target noise. |
| `mlp_dataset.set2`, `mlp_outputs.set2` | The clean `41 × 41` validation grid (1681 samples). |

## Modes

Modes are explicit (one of `-t`, `-i`, `-v` is required):

| Mode | Behavior |
|---|---|
| `-t`, `--train` | Train online, one sample at a time; save outputs and final weights. |
| `-i`, `--infer` | Forward-only; save outputs. |
| `-v`, `--valid` | Forward, compute regression metrics against targets, and print them. |

## Options

File options (defaults are filenames resolved in the current directory):

| Option | Default | Purpose |
|---|---|---|
| `-w`, `--weights-cfg` | `mlp_weights.cfg` | Input weights. If missing, random weights are created and saved here first. |
| `-d`, `--dataset-set` | `mlp_dataset.set1` | Input samples. |
| `-s`, `--outputs-set` | `mlp_outputs.set1` | Target outputs (train/validate). |
| `-x`, `--weights-out` | `mlp_weights.out` | Trained weights written after training. |
| `-o`, `--outputs-out` | `mlp_outputs.out` | Network outputs written per sample. |
| `-e`, `--epochs` | `50` | Number of training epochs. |
| `-h`, `--help` | — | Usage summary. |

## Run

From the repository root (after building; see [`../README.md`](../README.md)):

```sh
cd build

./examples/g_mlp_wave_surface/g_mlp_wave_surface -t \
    -w wave_weights_init.cfg \
    -d ../examples/g_mlp_wave_surface/mlp_dataset.set1 \
    -s ../examples/g_mlp_wave_surface/mlp_outputs.set1 \
    -x wave_weights_trained.cfg

./examples/g_mlp_wave_surface/g_mlp_wave_surface -v \
    -w wave_weights_trained.cfg \
    -d ../examples/g_mlp_wave_surface/mlp_dataset.set2 \
    -s ../examples/g_mlp_wave_surface/mlp_outputs.set2
```

Training is required first: `-w` holds the starting weights (created randomly
if missing), and `-x` stores the trained weights that validation reads back
through `-w`.

Validation reports these metrics on the clean grid:

| Metric | Meaning | Better |
|---|---|---|
| Mean squared error (MSE) | Average squared prediction error; large mistakes are penalized strongly. | Lower; `0` is perfect. |
| Root mean squared error (RMSE) | Square root of MSE; approximates the typical error magnitude. | Lower; `0` is perfect. |
| Mean absolute error (MAE) | Average absolute difference between predictions and targets. | Lower; `0` is perfect. |
| Maximum absolute error | Largest absolute error on any single validation sample. | Lower; `0` is perfect. |
| R² score | Fraction of target variation explained by the network: `1` is perfect, `0` matches predicting the mean, and negative is worse than predicting the mean. | Higher; `1` is perfect. |

The target values have no physical units and lie in `[-1, 1]`, so RMSE, MAE,
and maximum absolute error are expressed on that same numeric scale. MSE uses
squared target units, and R² is dimensionless.

The default 50 epochs produced:

```text
Mean squared error (MSE): 0.000989
Root mean squared error (RMSE): 0.031450
Mean absolute error (MAE): 0.023723
Maximum absolute error: 0.163245
R² score: 0.992715
```

## Data formats

Datasets (`.set`) hold one sample per line, comma-separated floats: 2 input
coordinates and 1 continuous target output. Trained weight files (`.cfg`)
consist of `# Layer k weights` remark lines followed by one matrix row per
neuron: `fan_in + 1` floats each (bias in the last column). The reader skips
`#` lines anywhere, so remarks are optional on input. Generated dataset
(`.set*`) files are git-ignored, and trained weights should not be committed.

## Python tools

Regenerate the layout from this directory with:

```sh
python3 ../../tools/generate_mlp_layout.py --task regression \
    --layers 2,32,32,1 --activations TANH,TANH,LINEAR \
    --loss LOSS_MSE --output-dir .
```

Add `--overwrite` to replace existing files; otherwise the generator refuses
to overwrite them.

Generate both dataset sets from this directory (a missing size is prompted
interactively):

```sh
python3 wave_surface_dataset.py --size 5000 --noise-max 0.0 --seed 42
```
