# Training parameters (simple guide)

This page explains the main training settings used by `g_nnet`.

## Two kinds of numbers

- **Training settings (knobs):** values you choose before or during training. They control *how* the network learns.
- **Weights and biases:** numbers the network learns by itself during training.

This guide is about the first kind.

## Quick guide

### Learning settings (MLP and CNN)

| Setting | In plain words | What to remember |
|---|---|---|
| `lr` (learning rate) | Size of each weight change. | Too big: training jumps or gets worse. Too small: very slow. Start small (e.g. `0.01`). |
| `lr_base` | Starting step size for automatic decay. | `0` turns the schedule off; set `> 0` to use it. |
| `lr_decay` | How fast the step size shrinks. | `1.0` = no decay; `0.999` = slow decay. |
| `lr_multiplier` | Current shrink factor. | Starts at `1.0`; updated during training. Do not tune by hand. |
| `momentum` | How much of the previous step is kept. | `0` = plain SGD. Range `[0, 1)`, common up to `0.9`. |
| `velocity` | Buffer that stores the previous step. | Needed when `momentum > 0`; same size/shape as `w`. |
| `mse` | Internal error signal used to adjust `lr`. | Not the training loss. Usually leave it alone. |

### MLP network settings (also the CNN dense head)

| Setting | In plain words | What to remember |
|---|---|---|
| `loss_type` | Error formula used by `Step_Errors`. | `LOSS_MSE` for number prediction; `LOSS_CROSS_ENTROPY` with `SOFTMAX` output for classes. |
| `samples_trained` | Samples processed by `Step_Adjust`. | Progress counter; not a tuning knob. |

### Weight initialization (MLP and CNN)

| Setting | In plain words | What to remember |
|---|---|---|
| `bias` | Starting bias value. | `0.0` is common. |
| `seed` | Starting number for random weights. | Same seed + same setup = same starting weights. Use it for repeatable runs. |

### CNN-only settings

None. A CNN uses the same training settings as an MLP. Each convolution stage
keeps its own `lr`, `lr_base`, `lr_decay`, `lr_multiplier`, `momentum`,
`velocity`, and `mse`; the dense head uses the MLP network settings.

## Where you see them

- **`g_page` (MLP layers):** `lr`, `lr_base`, `momentum`, `velocity`, `mse`.
- **`g_mlp` (MLP network, and CNN dense head):** `loss_type`, `lr_decay`,
  `lr_multiplier`, `samples_trained` (network-level).
- **`g_conv` (CNN convolution stages):** `lr`, `lr_base`, `lr_decay`,
  `lr_multiplier`, `momentum`, `velocity`, `mse` (per stage; `g_cnn.Step_Adjust`
  applies the schedule when `lr_base > 0`).
- **`g_cnn` (CNN network):** runs the steps in order; the dense head is an
  embedded `g_mlp`, and each conv stage keeps its own settings.
- **Weight init functions:** `Init_Weights(..., bias)` and
  `Init_Weights_Seeded(..., bias, seed)`.

## Simple examples

### Dense network (MLP)

Set the training settings before `Create()`. This example uses a small fixed learning rate, no schedule, and no momentum.

```c
#include "g_mlp.h"

g_mlp_t net;
g_mlp_vtable(&net);

/* page = one layer's settings/buffers (already prepared) */
page.lr = 0.01f;        /* step size */
page.lr_base = 0.0f;    /* 0 = no LR schedule */
page.momentum = 0.0f;   /* 0 = plain SGD (no momentum) */
page.velocity.ptr = NULL;

net.loss_type = LOSS_MSE; /* measure mistake for number prediction */
net.lr_decay = 1.0f;      /* no decay */
net.lr_multiplier = 1.0f;

/* after net.Create(...): set repeatable starting weights */
net.Init_Weights_Seeded(&net, 0.0f, 1234u);
```

To use momentum and a shrinking learning rate, add a velocity buffer (same size as `w`) and enable the schedule:

```c
/* velocity buffer is caller-owned and must stay valid */
page.velocity.ptr = vel_buf;
page.velocity.row = page.w.row;
page.velocity.col = page.w.col;
page.momentum = 0.9f;    /* remember part of the previous step */

page.lr_base = 0.01f;    /* starting LR for schedule */
net.lr_decay = 0.999f;   /* slowly shrink each sample */
net.lr_multiplier = 1.0f;
```

### Convolution layer

```c
#include "g_conv.h"

g_conv_t conv;
g_conv_vtable(&conv);

conv.lr = 0.01f;        /* step size */
conv.lr_base = 0.0f;    /* no LR schedule */
conv.lr_decay = 1.0f;
conv.lr_multiplier = 1.0f;

conv.momentum = 0.0f;   /* plain SGD */
conv.velocity.ptr = NULL;
conv.velocity.len = 0;

/* set shapes/buffers/weights, then Create() and Init_Weights() */
```

## Notes

- **Learning rate schedule:** when `lr_base > 0`, training can use `lr_base * lr_multiplier` and then shrink `lr_multiplier` by `lr_decay`. When `lr_base == 0`, that schedule is off.
- **Momentum:** when `momentum` is `0` (or no velocity buffer is used), updates are plain SGD (simple step-by-step learning).
- **`mse` name warning:** in `g_page`/`g_conv` this field means a mean squared gradient signal for the learning-rate heuristic, not the loss you are trying to minimize.
- **Weights vs. settings:** weights/biases are learned values; settings like `lr` and `momentum` control the learning process.
