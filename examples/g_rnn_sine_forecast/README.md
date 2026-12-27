# Sine-wave sequence forecasting

Example for the `g_nnet` library. For prerequisites, build instructions, and shared utilities, see [`../README.md`](../README.md).

A recurrent (`g_rnn`) regression network that predicts a sine wave one step
ahead across a 16-step window.

## Network

The network stacks **2 Elman layers** (no dense head):

1. **Layer 0** — 1 → 16 → 16 per time step, TANH hidden and TANH output
   activation.
2. **Layer 1** — 16 → 8 → 1 per time step, TANH hidden and LINEAR output
   activation.

In short: **1 → 16 → 16 → 8 → 1** per step over `seq_len = active_len = 16`
time steps, for 769 weights in total. Layer 1's input chain-aliases layer 0's
output, so the stack runs zero-copy.

Each sample is **teacher-forced**: the input is the observed window
`x[t..t+15]` and the target is the shifted window `x[t+1..t+16]`. At step `s`
the network sees `x[t+s]` and predicts `x[t+s+1]`, so one sample produces 16
one-step-ahead predictions, not a single autoregressive 16-step rollout.

Training uses mean squared error (`LOSS_MSE`). Layout lives in
`rnn_layout.{h,c}` (generated with
[`../../tools/generate_rnn_layout.py`](../../tools/generate_rnn_layout.py));
`rnn_layout.json` is an informational copy of the layout parameters used by
the generator.

## Data

`sine_forecast_dataset.py` synthesizes a continuous sine wave
`x[n] = sin(2 * pi * n / period)` analytically (no downloads). Training windows
come from the first segment of the waveform (with optional uniform noise);
validation windows come from the disjoint later segment and are always clean.
Consecutive windows overlap by 15 samples (stride 1) to preserve phase
diversity. The `.set*` files are generated artifacts (git-ignored); create
them with the tooling below if absent.

| File | Content |
|---|---|
| `sine_dataset.set1`, `sine_outputs.set1` | 512 training windows: input `x[t..t+15]`, target `x[t+1..t+16]`. |
| `sine_dataset.set2`, `sine_outputs.set2` | 128 clean validation windows from a disjoint waveform segment. |

## Modes

Modes are explicit (one of `-t`, `-i`, `-v` is required):

| Mode | Behavior |
|---|---|
| `-t`, `--train` | Train online, one sample at a time; save final-epoch outputs and the trained weights. |
| `-i`, `--infer` | Forward-only; save the predicted 16-step outputs. |
| `-v`, `--valid` | Forward, compute regression metrics against targets over all sample-by-step values, and print them. |

## Options

File options (defaults are filenames resolved in the current directory):

| Option | Default | Purpose |
|---|---|---|
| `-w`, `--weights-cfg` | `rnn_weights.cfg` | Input weights. If missing, seeded random weights are created and saved here first. |
| `-d`, `--dataset-set` | `sine_dataset.set1` | Input samples. |
| `-s`, `--outputs-set` | `sine_outputs.set1` | Target outputs (train/validate). |
| `-x`, `--weights-out` | `rnn_weights.out` | Trained weights written after training. |
| `-o`, `--outputs-out` | `rnn_outputs.out` | Network outputs written per sample. |
| `-e`, `--epochs` | `200` | Number of training epochs. |
| `-h`, `--help` | — | Usage summary. |

## Run

From the repository root (after building; see [`../README.md`](../README.md)):

```sh
cd build

./examples/g_rnn_sine_forecast/g_rnn_sine_forecast -t \
    -w rnn_weights_init.cfg \
    -d ../examples/g_rnn_sine_forecast/sine_dataset.set1 \
    -s ../examples/g_rnn_sine_forecast/sine_outputs.set1 \
    -x rnn_weights_trained.cfg

./examples/g_rnn_sine_forecast/g_rnn_sine_forecast -v \
    -w rnn_weights_trained.cfg \
    -d ../examples/g_rnn_sine_forecast/sine_dataset.set2 \
    -s ../examples/g_rnn_sine_forecast/sine_outputs.set2
```

Training is required first: `-w` holds the starting weights (created from a
fixed seed if missing, so runs are reproducible), and `-x` stores the trained
weights that validation reads back through `-w`. Each Elman step resets its
hidden state to zeros, so windows are independent samples.

Validation reports these metrics over all 128 × 16 predicted values:

| Metric | Meaning | Better |
|---|---|---|
| Mean squared error (MSE) | Average squared prediction error; large mistakes are penalized strongly. | Lower; `0` is perfect. |
| Root mean squared error (RMSE) | Square root of MSE; approximates the typical error magnitude. | Lower; `0` is perfect. |
| Mean absolute error (MAE) | Average absolute difference between predictions and targets. | Lower; `0` is perfect. |
| Maximum absolute error | Largest absolute error on any single predicted value. | Lower; `0` is perfect. |
| R² score | Fraction of target variation explained by the network: `1` is perfect, `0` matches predicting the mean, and negative is worse than predicting the mean. | Higher; `1` is perfect. |

The sine values lie in `[-1, 1]`, so RMSE, MAE, and maximum absolute error
are expressed on that same numeric scale. MSE uses squared target units, and
R² is dimensionless.

The default 200 epochs (seed 42) produced:

```text
Before training (seeded random weights):
Root mean squared error: 0.720487
R2 score: -0.038203

After training:
Mean squared error: 0.002262
Root mean squared error: 0.047563
Mean absolute error: 0.026547
Maximum absolute error: 0.228057
R2 score: 0.995475
```

Higher learning rates than the generated `0.01` destabilize this 16-step BPTT
setup (no gradient clipping), and 50 epochs plateau near RMSE `0.053`; the
200-epoch default lands comfortably below the RMSE `0.05` target.

## Data formats

Datasets (`.set`) hold one sample per line, comma-separated floats: 16 input
values `x[t..t+15]` and 16 target values `x[t+1..t+16]`. Weight files (`.cfg`)
hold one flat vector of 769 comma-separated floats under a `# RNN weights`
remark, laid out per layer in the order `W_ih, b_h, W_hh, W_hy, b_y` (layer 0
first, then layer 1; matrices row-major, biases separate). The reader skips
`#` lines anywhere, so remarks are optional on input. Generated dataset
(`.set*`) files are git-ignored, and trained weights should not be committed.

## Python tools

Regenerate the layout from this directory. The generator's direct list flags
do not yet parse comma-separated lists for multi-layer topologies, so the
reliable non-UI path is the text wizard:

```sh
printf '%s\n' \
    regression auto 16 16 0.0 1.0 1.0 \
    1 16 16 TANH TANH 0 0 0.01 0.01 1.0 1.0 0.0 \
    8 1 TANH LINEAR 0 0 0.01 0.01 1.0 1.0 0.0 \
    no | python3 ../../tools/generate_rnn_layout.py --preset stacked --cli \
        --output-dir . --overwrite --save rnn_layout.json
```

Each line answers one wizard prompt (task, loss, lengths, per-layer sizes,
activations, learning rates, and the dense-head question). Add `--overwrite`
to replace existing files; otherwise the generator refuses to overwrite them.
Regenerating on a different day updates the generated `@date` header line.

Generate both dataset sets from this directory:

```sh
python3 sine_forecast_dataset.py --train-windows 512 --valid-windows 128 \
    --stride 1 --period 32 --noise-max 0.0 --seed 42
```
