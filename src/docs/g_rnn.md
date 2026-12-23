# `g_rnn` — composite recurrent network

## What it is
`g_rnn_t` is a composite recurrent network runner. It stacks one or more
caller-created [`g_elman_t`](g_elman.md) layers and can optionally end with an
embedded [`g_mlp_t`](g_mlp.md) dense head over caller-owned pages.

Each `g_elman_t` layer is a reusable vanilla Elman recurrent primitive; this
composite owns the chain validation, target/loss handling, `active_len` sync,
learning-rate schedule, and optional dense-head lifecycle.

In **RNN-only mode** (`pages == NULL`) the output is the last Elman layer's
per-step output `y`, flattened in time-major order, and the composite
`loss_type` applies.

In **dense-head mode** (`pages != NULL`) the last layer's full flattened `y`
becomes the first dense page input, and the dense head's last page produces
the output. The embedded `g_mlp_t` owns its own `loss_type`.

## What it is for
Use `g_rnn` when input order matters and the model needs memory of earlier
steps, such as:

- short time-series or sensor sequences,
- simple forecasting or sequence-to-sequence regression,
- stacked recurrent features followed by a dense classifier or regressor.

For a single recurrent layer without target/loss orchestration, use
[`g_elman`](g_elman.md). For flat data without a time dimension, use
[`g_mlp`](g_mlp.md). For image grids, use [`g_cnn`](g_cnn.md).

This version is deliberately simple: vanilla Elman layers only, no LSTM/GRU,
no batching, and no gradient clipping.

## How it works (simple flow)
1. **Create the layers first.** Each caller-owned `g_elman_t` must already be
   safe (`Create()` succeeded) before `rnn.Create()`.
2. Chain the layers zero-copy:
   - `layers[k].x` aliases `layers[k-1].y` (forward),
   - `layers[k].de_dx` aliases `layers[k-1].de_dy` (backward),
   - for `k = 1 .. layers_len-1`.
3. If a dense head is wanted, provide already-created chained pages
   (`pages->len > 1`) and configure `rnn.dense_resources`. The first page's
   `x` must alias the last layer's `y` (same buffer, same length).
4. **Bind** the composite: `g_rnn_vtable(&rnn)`.
5. Set composite settings:
   - `active_len` in `[1, seq_len]` (`== seq_len` in dense mode),
   - `loss_type` for RNN-only mode,
   - `dense_resources` when using a dense head,
   - embedded dense learning settings when needed (`rnn.dense.loss_type`,
     `rnn.dense.lr_decay`, etc. before `Create()`).
6. **Create** the runner: `rnn.Create(&rnn, layers, layers_len, pages)`.
7. Initialize or load weights:
   - `Init_Weights_Seeded(...)` for repeatable results, or
   - `Init_Weights(...)` for clock-based seeding, or
   - `Set_Weights(...)` with your own values.
8. For each sample, run in order:
   - `Step_Forward`
   - `Step_Errors` (pass the target vector)
   - `Step_Adjust`
   - `Step_Backward`
9. **Destroy** the runner: `rnn.Destroy(&rnn)`. Caller-owned layers remain
   intact and must be destroyed separately if desired.

## Chain rules and zero-copy aliasing
`Check()` validates the chain before `Create()`:

- `layers != NULL`, `layers_len >= 1`, and every layer must be safe.
- All layers must have the same `seq_len`.
- For each adjacent pair `k-1`, `k`:
  - `layers[k].in_size == layers[k-1].out_size`,
  - `layers[k].x.ptr == layers[k-1].y.ptr` and lengths match,
  - `layers[k].de_dx.ptr == layers[k-1].de_dy.ptr` and lengths match.
- An intermediate layer's `de_dx` is required; `layers[0].de_dx` may be NULL
  because no earlier layer consumes it.
- Only these intended aliases are allowed between distinct layers or pages.
  Unintended cross-layer or cross-page buffer sharing is rejected.

In dense mode:

- `pages` must be non-NULL, `pages->len > 1`, and dense resources must match
  the page count (one layer/neuron descriptor per page).
- `pages->ptr[0].x.ptr == last_layer.y.ptr` and lengths match
  (`last_layer.seq_len * last_layer.out_size`).
- Dense pages chain as usual for `g_mlp`: each page's `y` is the next page's
  `x`.
- `active_len` must equal `seq_len`.

The dense head sees **all time steps flattened** into one input vector; this
is not a last-step-only readout.

## Step semantics
### `Step_Forward`
Requires a safe runner and valid `active_len`. It captures `active_len` for
the sample, copies it into every layer (overwriting each layer's value), calls
each layer's `Step_Forward` in order, then the dense head when present. It sets
the composite forward flag and clears the error/adjust flags.

### `Step_Errors(self, targets)`
Requires a safe runner, a completed forward pass, `targets != NULL`, and
`targets->ptr != NULL`. Invalid calls leave flags unchanged.

- **RNN-only**:
  - `loss_type` must be `LOSS_MSE` or `LOSS_CROSS_ENTROPY`;
  - `targets->len` must equal `active_len * last_layer.out_size`;
  - `LOSS_CROSS_ENTROPY` requires the last layer's `act_y_type == SOFTMAX`
    (otherwise the call is a no-op);
  - seeds the last layer's `de_dy`: MSE uses `2 * (y - target)`; cross-entropy
    uses `-target / y` when `y > 0`, else `0`;
  - calls layers in reverse order; each `Step_Errors` writes `de_dx`, which
    aliases the previous layer's `de_dy`.
- **Dense mode**:
  - `targets->len` must equal the last dense page's `y.len`;
  - calls the embedded dense head's `Step_Errors`; if the dense head did not
    complete (for example cross-entropy without SOFTMAX), the composite stops
    without changing its flags;
  - computes the dense head's input gradient into the last layer's `de_dy`;
  - propagates errors through the recurrent layers in reverse order.

The composite error flag is set, and the adjust flag cleared, only after every
stage succeeds.

### `Step_Adjust`
Requires a safe runner and completed errors. In dense mode the embedded dense
head applies its own learning-rate schedule first. Then, for each layer in
order:

1. if `lr_base > 0`, set `lr = lr_base * lr_multiplier`;
2. run the layer's heuristic-only `Step_Adjust`;
3. if `lr_base > 0`, multiply `lr_multiplier *= lr_decay`.

Then the composite adjust flag is set.

### `Step_Backward`
Requires a safe runner and completed adjust. In dense mode the dense head
applies its update first; then layers apply SGD/momentum updates in reverse
order. On completion the composite step flags are cleared, ready for the next
sample.

Out-of-order and invalid calls are no-ops that leave flags unchanged.

## Loss and activation rules
- **RNN-only mode**: `loss_type` is the composite field; `LOSS_MSE` works with
  any output activation, while `LOSS_CROSS_ENTROPY` requires the last layer's
  output activation to be `SOFTMAX`.
- **Dense mode**: `rnn.dense.loss_type` is used by the embedded `g_mlp_t`.
  Cross-entropy requires the last dense page to use `SOFTMAX`.
- Activation constraints are those of each component: see
  [`g_elman`](g_elman.md) for layer activations and [`g_mlp`](g_mlp.md) /
  [`g_layer`](g_layer.md) for dense pages.

## Weight layout and hot replacement
`Get_Weights` / `Set_Weights` use this flat order:

1. layers `0 .. layers_len-1` in order, each:
   `W_ih row-major, b_h, W_hh row-major, W_hy row-major, b_y`;
2. in dense mode, dense page weight matrices in page order (`row-major`, bias
   in the last column of each row).

`Get_Weights` is allowed mid-sample and requires an exact count.
`Set_Weights` is accepted only at a sample boundary (all composite and
component step flags clear), validates exact count and finite values before
copying, and clears every layer and dense velocity buffer on success. Failure
leaves all weights untouched.

## Initialization and determinism
- `Init_Weights_Seeded`:
  - with dense head: initializes the dense head first with the explicit seed,
    then the Elman layers in order from the continuing RNG stream;
  - RNN-only: initializes `layers[0]` with the explicit seed, then the
    remaining layers from the continuing stream.
  The same seed, layout, and component settings produce identical weights.
- `Init_Weights` uses legacy clock-based seeding on the first initialized
  component, then continues the same stream.

## Lifecycle
- `g_rnn_vtable()` resets the runner, clears `dense_resources`, sets
  `loss_type = LOSS_MSE`, and links methods. Re-supply `dense_resources`
  before `Create()` in dense mode.
- `Create()` validates before releasing any previous safe configuration; an
  invalid re-Create leaves a previous valid runner intact. A valid re-Create
  destroys the previous embedded dense head first.
- `Destroy()` destroys only the embedded dense head and resets composite
  views/flags, preserving configuration fields such as `active_len`,
  `loss_type`, and `dense_resources`. Caller-owned layers and pages are never
  destroyed or freed by `rnn.Destroy()`.

The library never allocates, resizes, or frees memory. Every buffer, layer
array, page, and dense resource is caller-owned and must outlive the runner.

## Small example (simplified)
```c
#include "g_rnn.h"

enum { I = 2, H = 4, O = 2, T = 3 };

/* Each layer needs its own caller-owned buffers; only the chain views alias. */
static float x[T * I], a[T * H], h[T * H], dh_da[T * H];
static float o[T * O], y[T * O], dy_do[T * O], de_dy[T * O], de_dx[T * O];

static g_elman_t layer;
static g_rnn_t rnn;
static float target[T * O];

/* Configure and Create() layer first (see g_elman docs for all fields). */

rnn.active_len = T;
rnn.loss_type = LOSS_MSE;

/* Chain views and set all other views on each layer before layer.Create(). */
g_rnn_vtable(&rnn);

if (rnn.Create(&rnn, &layer, 1, NULL)) {
    rnn.Init_Weights_Seeded(&rnn, 0.0f, 1234u);

    /* Fill x and target for the active steps, then train one sample. */
    rnn.Step_Forward(&rnn);
    rnn.Step_Errors(&rnn, (f_vector_t){target, T * O});
    rnn.Step_Adjust(&rnn);
    rnn.Step_Backward(&rnn);

    rnn.Destroy(&rnn);
}
```

For a two-layer stack, set `layers[1].x = layers[0].y`,
`layers[1].de_dx = layers[0].de_dy`, verify widths match, and pass
`layers, 2` to `Create()`. For a dense head, pass chained pages with
`pages[0].x` aliasing the last layer's `y`, set `rnn.dense_resources`, and set
`rnn.active_len = T`.

## Common mistakes / tips
- Call `g_rnn_vtable()` before `Create()`, then configure `dense_resources`
  (the vtable clears it).
- Create every `g_elman_t` layer before `rnn.Create()`.
- Chain `x/y` and `de_dx/de_dy` for stacked layers; intermediate `de_dx` must
  be non-NULL.
- In dense mode set `active_len == seq_len`; the dense head consumes the
  flattened all-step output.
- `LOSS_CROSS_ENTROPY` needs a `SOFTMAX` output (last Elman layer in RNN-only
  mode, last dense page in dense mode).
- Only intended chain aliases are allowed; do not share other buffers across
  layers or pages.
- Long sequences may vanish or explode because gradients are not clipped.
- For many-to-one estimation, use the final step's output and arrange for
  earlier steps to contribute no output gradient.
