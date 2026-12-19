# `g_pool` — 2D max-pooling layer

## What it is
`g_pool_t` is a 2D max-pooling layer.

It looks at small windows in the input feature map and keeps the largest value in each window.
This makes the data smaller (downsampling).

The layer does not own buffers. You provide them.

## What it is for
Use `g_pool` after convolution layers to:
- reduce width and height
- keep strong values
- reduce work in later layers

This layer has no trainable weights.

## How it works (simple flow)
1. **Bind** the layer: `g_pool_vtable(&pool)`.
2. Set shape/settings (`in_c/h/w`, `kh/kw`, `sh/sw`).
3. Set caller-owned buffers (`x`, `y`, `de_dy`, optional `de_dx`, `argmax`).
4. **Create** the layer: `pool.Create(&pool)`.
5. For each sample, run in order:
   - `Step_Forward`
   - `Step_Errors`
   - `Step_Adjust` (no-op)
   - `Step_Backward` (no-op; clears step state)
6. **Destroy** when done: `pool.Destroy(&pool)`.

## Main parts
- **Shape/settings**: `in_c/h/w`, `kh/kw`, `sh/sw`.
- **Buffers**: `x`, `y`, `de_dy`, optional `de_dx`.
- `argmax`: stores the winning input index for each output.
- `Create(...)`: validates settings and computes output size.
- `Check(...)`: validates settings and buffer views.
- `Destroy(...)`: resets state.
- `Step_Forward(...)`: runs max pooling.
- `Step_Errors(...)`: sends gradients back to winning input positions.
- `Step_Adjust(...)` / `Step_Backward(...)`: no learnable parameters.

## Small example (simplified)
```c
#include "g_pool.h"

g_pool_t pool;
g_pool_vtable(&pool);

/* set sizes and buffers (including argmax) before Create() */

if (pool.Create(&pool)) {
    pool.Step_Forward(&pool);
    pool.Step_Errors(&pool);
    pool.Step_Adjust(&pool);   /* no-op */
    pool.Step_Backward(&pool); /* no-op */
    pool.Destroy(&pool);
}
```

## Common mistakes / tips
- Call `g_pool_vtable()` before `Create()`.
- `argmax` buffer is required.
- `de_dx` is optional (`NULL`) when you do not need input gradients.
- Pooling does not learn parameters, so there are no weights to initialize.
- Run steps in order. Out-of-order calls are no-ops.
- Buffers are caller-owned and must stay valid after `Create()`.
