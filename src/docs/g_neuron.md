# `g_neuron` — one neuron

## What it is
`g_neuron_t` is the smallest compute unit in this library.

It computes one output value from one row of weights plus a bias.
It does not own buffers. It works on a shared `g_page_t`.

## What it is for
Use `g_neuron` when you need low-level neuron math.

Most users should use `g_layer` or `g_mlp` instead.

## How it works (simple flow)
1. **Bind** the neuron: `g_neuron_vtable(&neuron)`.
2. **Create** it with a page and neuron index: `neuron.Create(&neuron, &page, n_id)`.
3. Run forward steps:
   - `Step_Forward_Z(...)` computes `z = W*x + b`
   - `Step_Forward_Y(...)` computes activation output `y` and `dy/dz`
4. **Destroy** when done: `neuron.Destroy(&neuron)`.

## Main parts
- `n_id`: neuron index in the page/layer.
- `page`: shared page with buffers and settings.
- `Create(...)`: validates input and binds the neuron to the page.
- `Destroy(...)`: resets neuron state. It does **not** free memory.
- `Step_Forward_Z(...)`: computes the weighted sum.
- `Step_Forward_Y(...)`: computes activation output.

## Small example (simplified)
```c
#include "g_neuron.h"
#include "g_page.h"

enum { IN = 2, OUT = 1 };

/* Caller-owned buffers. */
float x[IN] = {1.0f, 2.0f};
float w[OUT * (IN + 1)] = {0.5f, -1.0f, 0.1f}; /* w0, w1, bias */
float z[OUT] = {0.0f};
float y[OUT] = {0.0f};
float dy_dz[OUT] = {0.0f};

/* Page setup. */
g_page_t page;
g_page_reset(&page);
page.x.ptr = x;       page.x.len = IN;
page.w.ptr = w;       page.w.row = OUT; page.w.col = IN + 1;
page.z.ptr = z;       page.z.len = OUT;
page.y.ptr = y;       page.y.len = OUT;
page.dy_dz.ptr = dy_dz; page.dy_dz.len = OUT;
page.af_type = RELU;

g_neuron_t neuron;
g_neuron_vtable(&neuron);

if (neuron.Create(&neuron, &page, 0)) {
    neuron.Step_Forward_Z(&neuron);
    neuron.Step_Forward_Y(&neuron);
    /* result is in page.y.ptr[0] */
    neuron.Destroy(&neuron);
}
```

## Common mistakes / tips
- Call `g_neuron_vtable()` before `Create()`.
- The caller owns all page buffers.
- `Destroy()` resets state; it does **not** free your memory.
- Activation implementations live in `g_act_func` (`g_act_func_resolve`, `g_act_func_apply`); the neuron only dispatches through `@c page->af_call`.
- For normal network code, prefer `g_layer` / `g_mlp`.
