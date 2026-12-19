# `g_mlp` — a chain of dense layers

## What it is
`g_mlp_t` is a feed-forward (fully connected) neural network.

It is built from several layers in a row. Each layer uses one `g_page_t`.
The output of one layer is the input of the next layer.

The MLP does not own layer/neuron arrays or buffers. You provide them.

## What it is for
Use `g_mlp` when you want a normal dense neural network (MLP/FNN).

This is the main module for classic fully connected models in this library.

## How it works (simple flow)
1. **Bind** the network: `g_mlp_vtable(&net)`.
2. Prepare an array of pages (`g_pages_t`), one page per layer.
   - Pages must be chained: `page[k].y` is the same buffer as `page[k+1].x`.
3. Prepare caller-owned resources:
   - `net.resources.layers` (array of `g_layer_t`)
   - `net.resources.neurons` (array of `g_neurons_t`, one per layer)
   - `net.resources.layers_len`
4. **Create** the network: `net.Create(&net, &pages)`.
5. Initialize weights:
   - `Init_Weights_Seeded(...)` (recommended, repeatable)
   - or `Init_Weights(...)` (legacy time-based seeding)
6. For each training sample, run in order:
   - `Step_Forward`
   - `Step_Errors` (pass expected output)
   - `Step_Adjust`
   - `Step_Backward`
7. **Destroy** when done: `net.Destroy(&net)`.

## Main parts
- `pages`: caller-owned page array.
- `layers`: bound view of caller-owned layer objects (set by `Create`).
- `resources`: caller-owned layer/neuron resources (set before `Create`).
- `loss_type`: loss setting (`LOSS_MSE` or `LOSS_CROSS_ENTROPY` with SOFTMAX output).
- `lr_decay`, `lr_multiplier`, `samples_trained`: learning-rate schedule state.
- `Create(...)`: validates setup and creates layers.
- `Check(...)`: validates a page array before network creation.
- `Destroy(...)`: destroys layers and clears bound views. It does **not** free caller memory.
- `Init_Weights(...)` / `Init_Weights_Seeded(...)`: set starting weights.
- `Get_Weights(...)` / `Set_Weights(...)`: copy or replace all network weights.
- `Get_Layer_Weights(...)` / `Set_Layer_Weights(...)`: copy or replace one layer.
- `Step_Forward/Errors/Adjust/Backward`: run the network steps.

## Small example (simplified)
```c
#include "g_mlp.h"

enum { LAYERS = 2 };

/* pages[0..1] are fully prepared and chained (y[k] == x[k+1]). */
g_pages_t pages = { .ptr = page_array, .len = LAYERS };

/* Caller-owned layer and neuron storage. */
g_layer_t  layers[LAYERS];
g_neuron_t n0[HIDDEN];
g_neuron_t n1[OUT];
g_neurons_t neurons[LAYERS] = {
    { .ptr = n0, .len = HIDDEN },
    { .ptr = n1, .len = OUT }
};

g_mlp_t net;
g_mlp_vtable(&net);
net.resources.layers = layers;
net.resources.neurons = neurons;
net.resources.layers_len = LAYERS;

if (net.Create(&net, &pages)) {
    net.Init_Weights_Seeded(&net, 0.0f, 1234u);

    /* set input in pages.ptr[0].x before forward */
    net.Step_Forward(&net);
    net.Step_Errors(&net, &target);
    net.Step_Adjust(&net);
    net.Step_Backward(&net);

    net.Destroy(&net);
}
```

## Common mistakes / tips
- Call `g_mlp_vtable()` before `Create()`.
- Configure `net.resources` after vtable and before `Create()`.
- You need at least 2 pages.
- Page chaining must be correct (`y[k]` aliases `x[k+1]` with same length).
- The library does not allocate or free memory. You own pages, layers, neurons, and velocities.
- Run training steps in order. Out-of-order calls are no-ops.
- `LOSS_CROSS_ENTROPY` requires a `SOFTMAX` output layer.
- Weight-set functions work only at a safe sample boundary and validate inputs.
- `Destroy()` clears network state/views; it does not free your buffers.
