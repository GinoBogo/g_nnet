# `g_cnn` — CNN network (conv/pool + dense head)

## What it is
`g_cnn_t` is a helper object that runs a simple CNN pipeline.

It connects:
- a caller-owned array of stages (`g_conv_t` or `g_pool_t`)
- a dense `g_mlp_t` head at the end

The CNN does not own your stages, pages, or dense resources.

## What it is for
Use `g_cnn` when you want one object to run the full CNN flow:

1. conv/pool stages process the input feature map
2. the last stage output is used as the dense head input (same buffer)
3. the dense head produces the final output

## How it works (simple flow)
1. **Bind** the runner: `g_cnn_vtable(&cnn)`.
2. Create and prepare each conv/pool stage (caller-owned).
3. Prepare dense pages (`g_pages_t`) so the first dense page `x` uses the same buffer as the last stage output `y`.
4. Configure caller-owned dense resources: `cnn.dense_resources = ...`.
5. **Create** the runner: `cnn.Create(&cnn, stages, stages_len, &pages)`.
6. Initialize weights (recommended: `Init_Weights_Seeded`).
7. For each training sample, run in order:
   - `Step_Forward`
   - `Step_Errors`
   - `Step_Adjust`
   - `Step_Backward`
8. **Destroy** when done: `cnn.Destroy(&cnn)`.

## Main parts
- `stages` / `stages_len`: ordered stage list.
- `pages`: dense-head pages.
- `dense`: embedded dense head (`g_mlp_t`).
- `dense_resources`: caller-owned dense layers/neuron descriptors (set before `Create`).
- `Create(...)`: validates wiring and creates the dense head.
- `Check(...)`: validates stage wiring and dense head pages.
- `Destroy(...)`: destroys the dense head and resets the runner. It does **not** free caller memory.
- `Init_Weights(...)` / `Init_Weights_Seeded(...)`: initialize weights.
- `Get_Weights(...)` / `Set_Weights(...)`: copy or replace all trainable weights (conv + dense).
- `Step_Forward/Errors/Adjust/Backward`: run the full CNN pipeline.

## Small example (simplified)
```c
#include "g_cnn.h"

g_cnn_t cnn;
g_cnn_vtable(&cnn);

/* stages already created; pages and dense resources already prepared */
cnn.dense_resources = dense_resources;

if (cnn.Create(&cnn, stages, stages_len, &pages)) {
    cnn.Init_Weights_Seeded(&cnn, 0.0f, 1234u);

    cnn.Step_Forward(&cnn);
    cnn.Step_Errors(&cnn, &target);
    cnn.Step_Adjust(&cnn);
    cnn.Step_Backward(&cnn);

    cnn.Destroy(&cnn);
}
```

## Common mistakes / tips
- Call `g_cnn_vtable()` before `Create()`.
- Stage objects must already be created/safe before `g_cnn.Create()`.
- Configure `dense_resources` after `g_cnn_vtable()` and before `Create()`.
- Buffer wiring is strict: stage-to-stage, stage-to-dense, and gradient chains must match.
- Run training steps in order. Out-of-order calls are no-ops.
- `Set_Weights()` works only at a safe sample boundary, validates all values, and on success clears momentum velocity buffers for conv stages and dense layers.
- The library does not allocate or free your buffers/resources.
