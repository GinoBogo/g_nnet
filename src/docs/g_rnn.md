# `g_rnn` — vanilla Elman RNN pseudo-class

## What it is
`g_rnn_t` is a small recurrent neural network that processes a fixed-shape
sequence one step at a time.

At each time step `t`, it updates a hidden state from the current input and
the previous hidden state, then produces an output from the new hidden state:

```text
a_t = W_ih * x_t + W_hh * h_(t-1) + b_h
h_t = act_h(a_t)
o_t = W_hy * h_t + b_y
y_t = act_y(o_t)
```

It supports true backpropagation through time (BPTT) for training.

The RNN does not own buffers or parameters. You provide every buffer and
weight array, and the library works on them in place.

## What it is for
Use `g_rnn` when the order of inputs matters and the model needs a memory of
earlier steps, such as:

- short time-series or sensor sequences,
- simple forecasting or sequence-to-sequence regression,
- small classification tasks over ordered data.

For fixed-size flat data, use [`g_mlp`](g_mlp.md). For unordered/grid data
such as images, use [`g_conv`](g_conv.md) or [`g_cnn`](g_cnn.md).

This version is deliberately simple: vanilla Elman RNN only, no LSTM/GRU, no
batching, and no gradient clipping.

## How it works (simple flow)
1. **Bind** the object: `g_rnn_vtable(&rnn)`.
2. Set dimensions and settings:
   - `in_size`, `hidden_size`, `out_size`, `seq_len`
   - `active_len` (steps to run for the next sample, in `[1, seq_len]`)
   - `loss_type`, `act_h_type`, `act_y_type`, activation arguments
   - learning settings (`lr`, `lr_base`, `lr_decay`, `momentum`, etc.)
3. Set caller-owned buffer/parameter views:
   - weights/biases: `W_ih`, `b_h`, `W_hh`, `W_hy`, `b_y`
   - gradient accumulators: `gW_ih`, `gb_h`, `gW_hh`, `gW_hy`, `gb_y`
   - optional velocities: `vW_ih`, `vb_h`, `vW_hh`, `vW_hy`, `vb_y`
   - sequence buffers: `x`, `a`, `h`, `dh_da`, `o`, `y`, `dy_do`, `de_dy`
   - working/scratch buffers: `h_init` (optional), `h_prev`, `da`, `dh`
4. **Create** the RNN: `rnn.Create(&rnn)`.
5. Initialize or load weights:
   - `Init_Weights_Seeded(...)` for repeatable initialization, or
   - `Init_Weights(...)`, or
   - `Set_Weights(...)` with your own values.
6. For each sequence sample, run in order:
   - `Step_Forward`
   - `Step_Errors` (pass targets for the active steps)
   - `Step_Adjust`
   - `Step_Backward`
7. **Destroy** when done: `rnn.Destroy(&rnn)`.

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
- `de_dy`: length `T * out_size` (seeded output gradient; overwritten with
  `dE/do` during backward)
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

## Loss and activation rules
- `LOSS_MSE` is the default and works with any supported output activation.
- `LOSS_CROSS_ENTROPY` requires `act_y_type == SOFTMAX`; otherwise
  `Step_Errors` is a no-op.
- Hidden activation (`act_h_type`) accepts elementwise activations only:
  `LINEAR`, `TANH`, `RELU`, `LEAKY_RELU`, `SWISH`, `ELU`, `SOFTPLUS`, `GELU`,
  `HARD_SWISH`, `SIGMOID`. `PRELU` and `SOFTMAX` are rejected.
- Output activation (`act_y_type`) accepts the same set plus `SOFTMAX`.
  `PRELU` is rejected.
- `LEAKY_RELU` and `ELU` need `act_*_args.ptr != NULL` with `len >= 1`.
- `SOFTMAX` needs `act_y_args.ptr != NULL` with `len >= 2` for internal
  scratch values (`ptr[0]` = sum of exponentials, `ptr[1]` = max logit).

## Step order and safety
Training steps must run in this order:

1. `Step_Forward` — run `active_len` steps.
2. `Step_Errors` — seed per-step gradients from targets.
3. `Step_Adjust` — update the learning rate and decay schedule.
4. `Step_Backward` — run BPTT and apply one SGD (or momentum) update.

Out-of-order calls are ignored. `Set_Weights` is accepted only at a sample
boundary, validates size and finite values, and clears present velocity
buffers on success. `Get_Weights` is also allowed mid-sample.

The library never allocates, resizes or frees memory. All buffers must be
pairwise non-overlapping and must outlive the RNN object.

## Small example (simplified)
```c
#include "g_rnn.h"

enum { I = 2, H = 4, O = 2, T = 3 };

/* Caller-owned static storage (one buffer per role in real code). */
static float x[T * I], a[T * H], h[T * H], dh_da[T * H];
static float o[T * O], y[T * O], dy_do[T * O], de_dy[T * O];
static float h_init[H], h_prev[H], da[H], dh[H];
static float target[T * O];

static float W_ih[H * I], b_h[H], W_hh[H * H], W_hy[O * H], b_y[O];
static float gW_ih[H * I], gb_h[H], gW_hh[H * H], gW_hy[O * H], gb_y[O];
static float af_y[2]; /* SOFTMAX scratch: sum_exp, max */

static g_rnn_t rnn;

g_rnn_vtable(&rnn);

rnn.in_size = I;
rnn.hidden_size = H;
rnn.out_size = O;
rnn.seq_len = T;
rnn.active_len = T;

rnn.loss_type = LOSS_CROSS_ENTROPY;
rnn.act_h_type = TANH;
rnn.act_y_type = SOFTMAX;
rnn.act_y_args.ptr = af_y;
rnn.act_y_args.len = 2;

rnn.lr = 0.01f;
rnn.lr_base = 0.0f;
rnn.lr_decay = 1.0f;
rnn.lr_multiplier = 1.0f;
rnn.momentum = 0.0f;

rnn.W_ih = (f_matrix_t){W_ih, H, I};
rnn.b_h = (f_vector_t){b_h, H};
rnn.W_hh = (f_matrix_t){W_hh, H, H};
rnn.W_hy = (f_matrix_t){W_hy, O, H};
rnn.b_y = (f_vector_t){b_y, O};

rnn.gW_ih = (f_matrix_t){gW_ih, H, I};
rnn.gb_h = (f_vector_t){gb_h, H};
rnn.gW_hh = (f_matrix_t){gW_hh, H, H};
rnn.gW_hy = (f_matrix_t){gW_hy, O, H};
rnn.gb_y = (f_vector_t){gb_y, O};

rnn.h_init = (f_vector_t){h_init, H};
rnn.h_prev = (f_vector_t){h_prev, H};

rnn.x = (f_vector_t){x, T * I};
rnn.a = (f_vector_t){a, T * H};
rnn.h = (f_vector_t){h, T * H};
rnn.dh_da = (f_vector_t){dh_da, T * H};
rnn.o = (f_vector_t){o, T * O};
rnn.y = (f_vector_t){y, T * O};
rnn.dy_do = (f_vector_t){dy_do, T * O};
rnn.de_dy = (f_vector_t){de_dy, T * O};
rnn.da = (f_vector_t){da, H};
rnn.dh = (f_vector_t){dh, H};

if (rnn.Create(&rnn)) {
    rnn.Init_Weights_Seeded(&rnn, 0.0f, 1234u);

    /* Fill x and target for the active steps, then train one sample. */
    rnn.Step_Forward(&rnn);
    rnn.Step_Errors(&rnn, target);
    rnn.Step_Adjust(&rnn);
    rnn.Step_Backward(&rnn);

    rnn.Destroy(&rnn);
}
```

## Common mistakes / tips
- Call `g_rnn_vtable()` before `Create()`.
- Set all views before `Create()`; all buffers are caller-owned.
- All buffers must be pairwise non-overlapping; do not reuse the same array
  for two fields.
- Set `active_len` in `[1, seq_len]`; it is captured per sample.
- `LOSS_CROSS_ENTROPY` only works with a `SOFTMAX` output.
- `SOFTMAX` needs two scratch floats; `LEAKY_RELU`/`ELU` need one parameter
  float.
- Run training steps in order; out-of-order calls do nothing.
- `Set_Weights` is only valid at a sample boundary and requires finite values.
- Long sequences may suffer vanishing or exploding gradients because v1 does
  not clip gradients.
- For many-to-one estimation, use the final step's output and arrange for
  earlier steps to contribute no output gradient (for cross-entropy, use zero
  targets there; for MSE, match targets to outputs there).
