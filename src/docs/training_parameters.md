# Training parameters (simple guide)

This page gives simple starting values for `g_nnet` training.

## Two kinds of numbers

- **Training settings (knobs):** numbers you choose. They control how learning happens.
- **Weights and biases:** numbers the model learns by itself.

## First epoch: values to start with

If you are not sure what to use, start with these values (starting points, not guarantees).

| Setting | First value to try | Why |
|---|---|---|
| `lr` | `0.01` | Small, safe learning step. |
| `lr_base` | `0.0` | Auto-shrink off (fixed `lr`). |
| `lr_decay` | `1.0` | No shrink. |
| `lr_multiplier` | `1.0` | Start value (used only when auto-shrink is on). |
| `momentum` | `0.0` | Plain SGD (no memory of previous step). |
| `velocity` | `NULL` | Not needed when `momentum` is `0.0`. |
| `bias` (init) | `0.0` | Common starting bias. |
| `seed` (init) | fixed number (e.g. `1234`) | Makes runs easier to compare. |

`lr` (i.e. learning rate) is the step size. If it is too big, training can overshoot and get worse. If it is too small, training learns very slowly.

Pick the loss by task:

- **Predicting a number:** `loss_type = LOSS_MSE`. MSE measures how far the output number is from the expected number.
- **Picking a class:** `loss_type = LOSS_CROSS_ENTROPY` and use a `SOFTMAX` output layer. This measures how wrong the class choice is.

Use `Init_Weights_Seeded(..., 0.0f, 1234u)` so you can repeat the same run.

Run training steps in this order for each sample: `Step_Forward` -> `Step_Errors` -> `Step_Adjust` -> `Step_Backward`.

## After the first run: what to change

Look at the result, then change **one setting at a time**.

| What you see | What to try next |
|---|---|
| Loss goes down slowly, but steadily | Try `momentum = 0.9` and add a `velocity` buffer. Keep `lr = 0.01` first. If it becomes unstable, try `lr = 0.001` with `momentum = 0.9`. |
| Loss jumps up/down or gets worse fast | Lower `lr` to `0.001`. Keep `momentum = 0.0` and `lr_base = 0.0`. |
| Good at first, then becomes unstable/worse later | Turn on auto-shrink: set `lr_base = 0.01` (same as starting `lr`), `lr_decay = 0.999`, `lr_multiplier = 1.0`. |
| Stops improving too early | Try a slightly bigger `lr` (`0.05`) *or* try `momentum = 0.9`. If it becomes unstable, go back and use a smaller `lr`. |
| Results are hard to compare | Keep the same seed and change only one setting at a time. |

These changes often help learning, but they do not guarantee better convergence for every problem.

## Auto-shrink (`lr_base`)

**What problem it solves:** one fixed `lr` can be good at the beginning, but too big later. When the model is close to a good answer, big steps can overshoot and make training unstable.

**What it does:** auto-shrink starts with normal steps, then makes steps smaller over time.

The three values work together:

- `lr_base` = the starting step size when auto-shrink is enabled.
- `lr_decay` = how much to shrink after each sample (`0.999` = small shrink, `0.99` = faster shrink).
- `lr_multiplier` = the current shrink value. It starts at `1.0`, and training updates it.

When auto-shrink is on (`lr_base > 0`), the effective step size is `lr_base * lr_multiplier`.

- **Default (start here):** `lr_base = 0.0` (auto-shrink off). Your fixed `lr` is used.
- **When to turn it on:** training is good at first, but later it jumps around, overshoots, or becomes unstable.
- **Good first try:**
  - `lr_base = 0.01` (same as your starting `lr`)
  - `lr_multiplier = 1.0`
  - `lr_decay = 0.999` (slow shrink)
- **If shrink is too slow:** try `lr_decay = 0.99`.
- **Turn off:** set `lr_base = 0.0`.

**Rule:** auto-shrink is active only when `lr_base > 0`.

## Momentum

**What problem it solves:** with plain SGD, each step uses only the current mistake. That can make learning slow or make the steps zig-zag left and right.

**What it does:** momentum keeps part of the previous update direction. Think of a rolling ball: it keeps moving in the same general direction. Steady directions build speed, and small noisy zig-zags are smoothed out.

- **Default (start here):** `momentum = 0.0`, `velocity = NULL` (plain SGD).
- **When to turn it on:** learning is stable but slow, or the loss zig-zags.
- **Good first try:** `momentum = 0.9`, keep `lr = 0.01`. If training becomes unstable, lower `lr` to `0.001` or go back to `momentum = 0.0`.
- **Common range:** `0.8` to `0.9`. Do not use `1.0` or higher.

**`velocity` (the memory):** `velocity` is the buffer where the previous-step memory is stored. It must have the same shape/size as `w` (matrix for an MLP page, vector of `w.len` for conv). The buffer must stay valid while training.

**Important rule:** when `momentum > 0`, provide a valid `velocity` buffer. If velocity is missing or the wrong shape, setup is rejected.

## CNN settings (short note)

CNN uses the same knobs as MLP. The difference is where they live:

- Each convolution stage has its own `lr`, `lr_base`, `lr_decay`, `lr_multiplier`, `momentum`, `velocity`, and `mse`.
- The CNN dense head uses the MLP network settings (`loss_type`, `lr_decay`, `lr_multiplier`, `samples_trained`).
- When `lr_base > 0`, the CNN runner applies the conv auto-shrink during `Step_Adjust`.

## Simple examples

Before `Create()`, call the vtable function, prepare buffers/pages, and set the knobs. Caller-owned buffers (like `velocity`) must stay valid while the network/layer is used.

### Dense network (MLP)

This example uses the first-epoch setup (fixed learning rate, no schedule, no momentum).

```c
#include "g_mlp.h"

g_mlp_t net;
g_mlp_vtable(&net);

/* page = one layer's settings/buffers (already prepared) */
page.lr = 0.01f;        /* step size */
page.lr_base = 0.0f;    /* 0 = no auto-shrink schedule */
page.momentum = 0.0f;   /* 0 = plain SGD (no momentum memory) */
page.velocity.ptr = NULL;

net.loss_type = LOSS_MSE; /* number prediction (use LOSS_CROSS_ENTROPY + SOFTMAX for classes) */
net.lr_decay = 1.0f;      /* no shrink */
net.lr_multiplier = 1.0f; /* start value */

/* after net.Create(...): set repeatable starting weights */
net.Init_Weights_Seeded(&net, 0.0f, 1234u);
```

To use auto-shrink and momentum (after the first run shows you need them), enable the schedule and add a velocity buffer:

```c
page.lr_base = 0.01f;    /* starting step size for schedule */
net.lr_decay = 0.999f;   /* slowly shrink each sample */
net.lr_multiplier = 1.0f; /* start value */

/* velocity buffer is caller-owned and must stay valid */
page.velocity.ptr = vel_buf;
page.velocity.row = page.w.row;
page.velocity.col = page.w.col;
page.momentum = 0.9f;    /* reuse part of the previous step */
```

### Convolution layer

```c
#include "g_conv.h"

g_conv_t conv;
g_conv_vtable(&conv);

conv.lr = 0.01f;        /* step size */
conv.lr_base = 0.0f;    /* no auto-shrink schedule */
conv.lr_decay = 1.0f;
conv.lr_multiplier = 1.0f;

conv.momentum = 0.0f;   /* plain SGD */
conv.velocity.ptr = NULL;
conv.velocity.len = 0;

/* set shapes/buffers/weights, then Create() and Init_Weights() */
```
