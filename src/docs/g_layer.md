# `g_layer` — one layer of neurons

## What it is
`g_layer_t` is one neural-network layer.

It uses:
- one `g_page_t` for buffers and settings (input, weights, output, gradients, activation, learning rate)
- a caller-owned array of `g_neuron_t` objects (one per output neuron)

The layer does not own your buffers or neuron array.

## What it is for
Use `g_layer` when you want to run one dense layer directly.

Most users will use `g_mlp` instead. `g_mlp` manages several layers for you.

## How it works (simple flow)
1. **Bind** the layer: `g_layer_vtable(&layer)`.
2. Prepare a valid `g_page_t` (buffers, sizes, activation, learning values).
3. Prepare caller-owned neurons: `layer.neurons.ptr = neurons; layer.neurons.len = page.y.len;`.
4. **Create** the layer: `layer.Create(&layer, &page, l_id)`.
5. Initialize weights: `layer.Init_Weights(&layer, bias)`.
6. For each training sample, run in order:
   - `Step_Forward`
   - `Step_Errors` (needs the next layer)
   - `Step_Adjust`
   - `Step_Backward`
7. **Destroy** when done: `layer.Destroy(&layer)`.

## Main parts
- `page`: shared page used by this layer.
- `neurons`: caller-owned neuron array view (`ptr`, `len`).
- `Create(...)`: validates page/neuron setup and binds neurons to the page.
- `Check(...)`: validates a page against every layer invariant.
- `Destroy(...)`: resets layer/neuron state. It does **not** free caller memory.
- `Init_Weights(...)`: sets starting weights.
- `Get_Weights(...)` / `Set_Weights(...)`: copy or replace this layer's weights.
- `Step_Forward(...)`: computes `z` for all neurons, then applies the activation
  to the whole layer via `g_act_func_apply_page(...)` (built-in batch fast path,
  custom callback fallback).
- `Step_Errors(...)`: computes input-side error from the next layer.
- `Step_Adjust(...)`: adjusts learning rate using gradient size.
- `Step_Backward(...)`: applies the weight update.

## Small example (simplified)
```c
#include "g_layer.h"
#include "g_page.h"

enum { IN = 2, OUT = 1 };

/* Caller-owned page buffers. */
float x[IN] = {1.0f, 2.0f};
float w[OUT * (IN + 1)] = {0.0f}; /* row-major: [w0, w1, bias] */
float z[OUT] = {0.0f};
float y[OUT] = {0.0f};
float dy_dz[OUT] = {0.0f};
float de_dy[OUT] = {0.0f};

/* Page setup. */
g_page_t page;
g_page_reset(&page);
page.l_id = 0;
page.x.ptr = x;       page.x.len = IN;
page.w.ptr = w;       page.w.row = OUT; page.w.col = IN + 1;
page.z.ptr = z;       page.z.len = OUT;
page.y.ptr = y;       page.y.len = OUT;
page.dy_dz.ptr = dy_dz; page.dy_dz.len = OUT;
page.de_dy.ptr = de_dy; page.de_dy.len = OUT;
page.lr = 0.01f;
page.af_type = RELU;

/* Caller-owned neuron array. */
g_neuron_t neurons[OUT];

g_layer_t layer;
g_layer_vtable(&layer);
layer.neurons.ptr = neurons;
layer.neurons.len = OUT;

if (layer.Create(&layer, &page, 0)) {
    layer.Init_Weights(&layer, 0.0f);
    layer.Step_Forward(&layer);
    /* for training, also run Step_Errors/Step_Adjust/Step_Backward in order */
    layer.Destroy(&layer);
}
```

## Common mistakes / tips
- Call `g_layer_vtable()` before `Create()`.
- Set `layer.neurons` and page buffers before `Create()`.
- The library does not allocate or free memory. You own buffers and neuron arrays.
- Do not resize or re-alias page buffers after `Create()`.
- Run training steps in order. Out-of-order calls are no-ops.
- `Set_Weights()` works only at a sample boundary and checks size/finite values.
- `Destroy()` resets state; it does not free your memory.
