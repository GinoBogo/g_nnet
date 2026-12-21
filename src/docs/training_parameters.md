# Training parameters (simple guide)

This page explains the main training settings used by `g_nnet`.

## Two kinds of numbers

- **Training settings (knobs):** values you choose before or during training. They control *how* the network learns.
- **Weights and biases:** numbers the network learns by itself during training.

This guide is about the first kind.

## Quick guide

| Setting | Plain meaning | What it does | Simple tip |
|---|---|---|---|
| `lr` (learning rate) | Step size | How big each learning change is. | Too big: learning can jump around or get worse. Too small: learning is very slow. Start small (for example `0.01`). |
| `lr_base` | Starting step size for a schedule | A base learning rate used by the schedule formula. If it is `0`, this schedule is off. | Set `lr_base > 0` only when you want automatic step-size decay. |
| `lr_decay` | Step-size shrink amount | How much the schedule multiplier shrinks after each sample. Values near `1.0` shrink slowly. | Use `1.0` for no decay. Use a little less than `1.0` (like `0.999`) for slow decay. |
| `lr_multiplier` | Current shrink factor | The running number multiplied by `lr_base` during the schedule. It changes as training goes on. | Usually starts at `1.0`. You normally do not tune this by hand every step. |
| `samples_trained` | Training sample counter | How many training samples have been processed by `Step_Adjust`. | Useful to track progress; it is not a tuning knob. |
| `momentum` | Memory of the last step | How much of the previous weight change is kept. This can help learning move more smoothly. | Must be from `0` up to less than `1`. `0` means no momentum (plain SGD). Common values are `0.0` to `0.9`. |
| `velocity` | Stored previous change | A buffer that stores the previous update used by momentum. | Only needed when `momentum > 0`. It must have the same size as `w` (weights). |
| `mse` (gradient signal) | Size of recent error signal | An internal number used to adjust `lr`. In this code, it is **not** the training loss value. | You usually do not set this yourself. |
| `loss_type` | How mistakes are measured | Chooses the error formula used by `Step_Errors` in MLP networks (`g_mlp`). | Use `LOSS_MSE` for normal number prediction. Use `LOSS_CROSS_ENTROPY` with a `SOFTMAX` output for class choice problems. |
| `bias` (init input) | Starting bias value | The bias value given when weights are initialized. | `0.0` is a common start. |
| `seed` (init input) | Random start number | Makes random starting weights repeatable. Same seed + same setup = same starting weights. | Use a fixed seed when you want repeatable tests/debugging. |

## Where you see them

- **`g_mlp` / `g_page` (MLP networks):** `lr`, `lr_base`, `momentum`, `velocity`, `mse`, `loss_type`, `lr_decay`, `lr_multiplier`, `samples_trained`.
- **`g_conv` (convolution layer):** `lr`, `lr_base`, `lr_decay`, `lr_multiplier`, `momentum`, `velocity`, `mse`.
- **`g_cnn` / training flow:** runs the steps in order; it uses the layer/network settings above.
- **Weight init functions:** `Init_Weights(..., bias)` and `Init_Weights_Seeded(..., bias, seed)`.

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
