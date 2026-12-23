# `g_elman` — vanilla Elman recurrent layer

## What it is
`g_elman_t` is one vanilla Elman recurrent layer over a fixed-shape sequence.
It is the reusable primitive behind [`g_rnn`](g_rnn.md), but can also be used
on its own when you supply the upstream output gradient yourself.

At each time step `t`, it updates a hidden state from the current input and
the previous hidden state, then produces a step output from the new hidden
state:

```text
a_t = W_ih * x_t + W_hh * h_(t-1) + b_h
h_t = act_h(a_t)
o_t = W_hy * h_t + b_y
y_t = act_y(o_t)
```

It supports true backpropagation through time (BPTT). The layer owns no
buffers or parameters: every buffer is caller-owned and works in place.

## What it is for
Use `g_elman` as a recurrent building block when you need one Elman layer with
explicit control of the sequence buffers and upstream gradient. Typical uses:

- short time-series or sensor sequences,
- simple forecasting or sequence-to-sequence regression,
- one layer of a larger recurrent model.

For stacked recurrent layers with targets, loss selection, and an optional
dense head, use [`g_rnn`](g_rnn.md). For fixed-size flat data without a time
dimension, use [`g_mlp`](g_mlp.md).

This version is deliberately simple: vanilla Elman only, no LSTM/GRU, no
batching, and no gradient clipping.

## How it works (simple flow)
1. **Bind** the object: `g_elman_vtable(&layer)`.
2. Set dimensions and settings:
   - `in_size`, `hidden_size`, `out_size`, `seq_len`
   - `active_len` (steps to run for the next sample, in `[1, seq_len]`)
   - `act_h_type`, `act_y_type`, activation arguments
   - learning settings (`lr`, `lr_base`, `lr_decay`, `momentum`, etc.)
3. Set caller-owned buffer/parameter views:
   - weights/biases: `W_ih`, `b_h`, `W_hh`, `W_hy`, `b_y`
   - gradient accumulators: `gW_ih`, `gb_h`, `gW_hh`, `gW_hy`, `gb_y`
   - optional velocities: `vW_ih`, `vb_h`, `vW_hh`, `vW_hy`, `vb_y`
   - sequence buffers: `x`, `a`, `h`, `dh_da`, `o`, `y`, `dy_do`, `de_dy`
   - optional input-gradient buffer: `de_dx`
   - working/scratch buffers: `h_init` (optional), `h_prev`, `da`, `dh`
4. **Create** the layer: `layer.Create(&layer)`.
5. Initialize or load weights:
   - `Init_Weights_Seeded(...)` for repeatable initialization, or
   - `Init_Weights(...)`, or
   - `Set_Weights(...)` with your own values.
6. For each sequence sample, run in order:
   - `Step_Forward`
   - fill `de_dy` with the upstream gradient `dE/dy`
   - `Step_Errors` (BPTT gradients and optional `de_dx`)
   - `Step_Adjust` (learning-rate heuristic only)
   - `Step_Backward` (SGD/momentum update)
7. **Destroy** when done: `layer.Destroy(&layer)`.

A network such as [`g_rnn`](g_rnn.md) owns the loss/target seeding and the
`lr_base * lr_multiplier` schedule. This primitive does neither.

## Buffer layout (time-major)
All per-step buffers are flat caller-owned arrays. Step `t` of a vector of
width `N` starts at index `t * N`.

For `T = seq_len`:

- `x`: length `T * in_size` (input at each step)
- `a`: length `T * hidden_size` (hidden pre-activation)
- `h`: length `T * hidden_size` (hidden state)
- `dh_da`: length `T * hidden_size` (hidden activation derivative)
- `o`: length `T * out_size` (output pre-activation)
- `y`: length `T * out_size` (output)
- `dy_do`: length `T * out_size` (output activation derivative)
- `de_dy`: length `T * out_size` (upstream `dE/dy`; caller-provided and read
  only by `Step_Errors`)
- `de_dx`: optional length `T * in_size` (`dE/dx` written by `Step_Errors`;
  NULL skips input-gradient computation)
- `h_init`: optional length `hidden_size` initial hidden state (NULL means
  zeros)
- `h_prev`: length `hidden_size` working previous hidden state
- `da`, `dh`: length `hidden_size` each (BPTT scratch)

Only the first `active_len` steps are used for a sample. `active_len` is
captured by `Step_Forward` and used by the rest of that sample's steps.

### Parameter layout
Weights are row-major matrices; biases are separate vectors:

- `W_ih`: `hidden_size x in_size`
- `b_h`: `hidden_size`
- `W_hh`: `hidden_size x hidden_size`
- `W_hy`: `out_size x hidden_size`
- `b_y`: `out_size`

The gradient accumulators and optional velocity buffers have the same shapes.
Provide either all five velocity buffers or none of them. When `momentum > 0`,
all five are required.

`Get_Weights` / `Set_Weights` use this flat order:

```text
W_ih row-major, b_h, W_hh row-major, W_hy row-major, b_y
```

## Split training steps
The layer separates gradient computation from weight updates:

1. `Step_Forward` computes `a`, `h`, `o`, `y` for the captured `active_len`
   steps and their activation derivatives.
2. `Step_Errors` requires `_fwd_done`, zeroes the five gradient accumulators,
   runs BPTT over the captured steps using `de_dy`, and writes `de_dx` when
   provided. It does **not** overwrite `de_dy` and does **not** modify weights.
   A repeated `Step_Errors` before `Step_Backward` recomputes the same
   gradients from the same `de_dy`.
3. `Step_Adjust` requires `_err_done` and only runs the learning-rate heuristic:
   compare the mean squared upstream `de_dy` values with `mse`; change `lr` by
   `-0.0001` or `+0.0005`, clamp it to `[0.0001, 0.1]`, store the new mean in
   `mse`, and increment `samples_trained`. It does not apply `lr_base`,
   `lr_multiplier`, or `lr_decay`.
4. `Step_Backward` requires `_adj_done`, applies one SGD or momentum update to
   the five parameter blocks, zeroes the gradients, and clears the step flags.

Out-of-order calls are no-ops that leave flags unchanged.

## BPTT math
For each active step `t` from last to first, with the output gradient derived
on the fly instead of overwriting `de_dy`:

- non-softmax: `dE/do_t = de_dy_t * dy_do_t`
- softmax: `s = sum_k(de_dy_t[k] * y_t[k])`,
  `dE/do_t[k] = y_t[k] * (de_dy_t[k] - s)`

Then accumulate `gW_hy` and `gb_y`, compute
`dh_t = W_hy^T * dE/do_t + W_hh^T * da_(t+1)`, `da_t = dh_t * dh_da_t`, and
accumulate `gW_ih`, `gb_h`, `gW_hh`. The recurrent contribution to `gW_hh` is
skipped at `t = 0` when `h_init` is NULL. When `de_dx` is non-NULL,
`de_dx_t = W_ih^T * da_t`.

No gradient clipping is applied; long sequences may suffer vanishing or
exploding gradients.

## Activation rules
- Hidden activation (`act_h_type`) accepts elementwise activations only:
  `LINEAR`, `TANH`, `RELU`, `LEAKY_RELU`, `SWISH`, `ELU`, `SOFTPLUS`, `GELU`,
  `HARD_SWISH`, `SIGMOID`. `PRELU` and `SOFTMAX` are rejected.
- Output activation (`act_y_type`) accepts the same set plus `SOFTMAX`.
  `PRELU` is rejected.
- `LEAKY_RELU` and `ELU` need `act_*_args.ptr != NULL` with `len >= 1`.
- `SOFTMAX` needs `act_y_args.ptr != NULL` with `len >= 2` for internal
  scratch values (`ptr[0]` = sum of exponentials, `ptr[1]` = max logit).

## Step order and safety
- `Set_Weights` is accepted only at a sample boundary, validates size and
  finite values, and clears present velocity buffers on success. On failure
  no weights change. `Get_Weights` is also allowed mid-sample.
- All non-NULL buffers, including optional `h_init`, `de_dx`, and velocity
  buffers, must be pairwise non-overlapping and must outlive the layer.
- The library never allocates, resizes, or frees memory.
- `Destroy` resets configuration/views but frees no caller memory; NULL is
  tolerated. On a failed `Create`, `Destroy` is invoked and the object must be
  reconfigured before retrying.

## Small example (simplified)
```c
#include "g_elman.h"

enum { I = 2, H = 4, O = 2, T = 3 };

/* Caller-owned static storage (one buffer per role in real code). */
static float x[T * I], a[T * H], h[T * H], dh_da[T * H];
static float o[T * O], y[T * O], dy_do[T * O], de_dy[T * O], de_dx[T * I];
static float h_init[H], h_prev[H], da[H], dh[H];
static float af_y[2]; /* SOFTMAX scratch: sum_exp, max */

static float W_ih[H * I], b_h[H], W_hh[H * H], W_hy[O * H], b_y[O];
static float gW_ih[H * I], gb_h[H], gW_hh[H * H], gW_hy[O * H], gb_y[O];

static g_elman_t layer;

g_elman_vtable(&layer);

layer.in_size = I;
layer.hidden_size = H;
layer.out_size = O;
layer.seq_len = T;
layer.active_len = T;

layer.act_h_type = TANH;
layer.act_y_type = SOFTMAX;
layer.act_y_args.ptr = af_y;
layer.act_y_args.len = 2;

layer.lr = 0.01f;
layer.lr_base = 0.0f;
layer.lr_decay = 1.0f;
layer.lr_multiplier = 1.0f;
layer.momentum = 0.0f;

layer.W_ih = (f_matrix_t){W_ih, H, I};
layer.b_h = (f_vector_t){b_h, H};
layer.W_hh = (f_matrix_t){W_hh, H, H};
layer.W_hy = (f_matrix_t){W_hy, O, H};
layer.b_y = (f_vector_t){b_y, O};

layer.gW_ih = (f_matrix_t){gW_ih, H, I};
layer.gb_h = (f_vector_t){gb_h, H};
layer.gW_hh = (f_matrix_t){gW_hh, H, H};
layer.gW_hy = (f_matrix_t){gW_hy, O, H};
layer.gb_y = (f_vector_t){gb_y, O};

layer.h_init = (f_vector_t){h_init, H};
layer.h_prev = (f_vector_t){h_prev, H};

layer.x = (f_vector_t){x, T * I};
layer.a = (f_vector_t){a, T * H};
layer.h = (f_vector_t){h, T * H};
layer.dh_da = (f_vector_t){dh_da, T * H};
layer.o = (f_vector_t){o, T * O};
layer.y = (f_vector_t){y, T * O};
layer.dy_do = (f_vector_t){dy_do, T * O};
layer.de_dy = (f_vector_t){de_dy, T * O};
layer.de_dx = (f_vector_t){de_dx, T * I};
layer.da = (f_vector_t){da, H};
layer.dh = (f_vector_t){dh, H};

if (layer.Create(&layer)) {
    layer.Init_Weights_Seeded(&layer, 0.0f, 1234u);

    /* Fill x, seed de_dy for the active steps (for example from targets). */
    layer.Step_Forward(&layer);
    layer.Step_Errors(&layer);
    layer.Step_Adjust(&layer);
    layer.Step_Backward(&layer);

    layer.Destroy(&layer);
}
```

## Common mistakes / tips
- Seed `de_dy` after upstream layers (or your own target logic) fill it;
  `Step_Errors` never writes `de_dy`.
- Provide `de_dx` when a preceding layer consumes `dE/dx`; NULL is allowed
  only when no input gradient is needed.
- `Step_Adjust` does not apply a learning-rate decay schedule; the calling
  network must set `lr` or use `lr_base`/`lr_multiplier`/`lr_decay` itself.
- All buffers must be pairwise non-overlapping; do not reuse the same array
  for two fields.
- `LOSS_*` enums and target seeding belong to the composite network, not to
  this layer.
- For many-to-one estimation with a composite, use the final step's output
  and arrange for earlier steps to contribute no output gradient.

## See also
- [`g_rnn`](g_rnn.md) — stacked Elman layers with target/loss handling and an
  optional dense head.
- [`g_layer`](g_layer.md) — dense layer primitive (same split-step pattern).
