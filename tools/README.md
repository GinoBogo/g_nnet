# Tools

Helper scripts for `g_nnet` development: layout generators for MLP/CNN examples and small dataset text utilities.

![MLP layout generator](./docs/images/generator_mlp_layout.png)
![CNN layout generator](./docs/images/generator_cnn_layout.png)

## Contents

| Path | Description |
|---|---|
| `generate_mlp_layout.py` | Generates `mlp_layout.h/.c` for a feed-forward (MLP) network (buffers + page wiring). Supports interactive Flet UI, text wizards (`--cli`/`--wizard`), manual prompts (`--manual`), and direct CLI args (`--layers/--activations/--learning-rates/--lr-bases/--momentums/--loss/...`). Also emits `mlp_layout_apply_training_defaults()`. |
| `generate_mlp_layout.sh` | Wrapper for `generate_mlp_layout.py`. Creates/uses a local `./venv`, ensures `flet` is installed, then runs the generator (background UI launch when no args are passed). |
| `generate_cnn_layout.py` | Generates `cnn_layout.h/.c` for a CNN (conv/pool stages + dense head). Supports Flet UI, `--preset shapes`, text wizards (`--cli`/`--wizard`), manual prompts (`--manual`), scoped CLI args (`--conv-*`, `--dense-*`), JSON `--load`/`--save`, and `--overwrite`. Also emits `cnn_layout_apply_training_defaults()`. |
| `generate_cnn_layout.sh` | Wrapper for `generate_cnn_layout.py`. Creates/uses a local `./venv`, ensures `flet` is installed, then runs the generator (background UI launch when no args are passed). |
| `generate_rnn_layout.py` | Generates `rnn_layout.h/.c` for an Elman RNN (`g_rnn_t` + `g_elman_t`, optional MLP head). Supports Flet UI, presets (`--preset simple|stacked|dense`), text wizards (`--cli`/`--wizard`), manual prompts (`--manual`), JSON `--load`/`--save`, and `--overwrite`. Also emits `rnn_layout_apply_training_defaults()`. |
| `generate_rnn_layout.sh` | Wrapper for `generate_rnn_layout.py`. Creates/uses a local `./venv`, ensures `flet` is installed, then runs the generator (background UI launch when no args are passed). |
| `copy_file_lines.py` | Copies the first *N* lines from one text file to another (`-i/--input`, `-o/--output`, `-n/--lines`). |
| `split_file_lines.py` | Splits a text file into the first *N* lines and the remainder (`-i/--input`, `-o1/--output1`, `-o2/--output2`, `-n/--lines`). |
| `requirements.txt` | Python dependency for the interactive UI (`flet>=1.0,<2`). |

## Requirements

- Python 3.
- `flet>=1.0,<2` for the interactive layout-generator UI (see `requirements.txt`).

The CLI modes (`--cli`, `--wizard`, `--manual`, and direct argument-driven generation) work without Flet.

## Usage

Run from this directory (or pass paths as needed):

```sh
# MLP layout generator (UI / CLI)
./generate_mlp_layout.sh
python3 generate_mlp_layout.py --cli

# CNN layout generator (UI / preset / CLI)
./generate_cnn_layout.sh
python3 generate_cnn_layout.py --preset shapes --output-dir ../examples/g_cnn_shapes

# RNN layout generator (UI / preset / CLI)
./generate_rnn_layout.sh
python3 generate_rnn_layout.py --preset simple --output-dir /tmp/opencode/rnn_simple --overwrite

# Dataset helpers
python3 copy_file_lines.py -i input.txt -o first_100.txt -n 100
python3 split_file_lines.py -i data.txt -o1 train.txt -o2 valid.txt -n 800
```

The `.sh` wrappers create/use `tools/venv` and install `flet` if missing. To manage the environment manually:

```sh
python3 -m venv venv
./venv/bin/pip install -r requirements.txt
```
