# `g_page` — page setup

## What it is
`g_page.h` defines the per-layer page types and the loss type used by the
library.

It is not a neuron, layer, or network. It provides simple page-level data and
settings.

The main type is `g_page_t`: it holds buffers (the `f_*` container views from
`g_container.h`) and settings for one layer (inputs, weights, outputs,
gradients, learning values, activation info).

The float vector/matrix/tensor container types and their indexing helpers
live in `g_container.h`.

## What it is for
Use `g_page` types to:
- describe one layer's working memory (`g_page_t`).
- choose activation and loss types (`g_act_func_type_t`, `g_loss_type_t`).

## Main types
- `g_act_func_args_t`: activation arguments (for example alpha/scratch values).
- `g_page_t`: one layer page (buffers + training state + activation).
- `g_pages_t`: array of pages.

## Helpful functions
- `g_page_reset(...)`: resets a page view to an empty/invalid state.

## Small example (simplified)
```c
#include "g_page.h"

g_page_t page;
g_page_reset(&page);

page.l_id = 0;
page.x.ptr = input_buf;   page.x.len = 2;
page.y.ptr = output_buf;  page.y.len = 3;
/* also set w, z, dy_dz, de_dy, activation, lr, etc. */
```

## Common mistakes / tips
- The library does not own your buffers. You allocate and manage them.
- `g_page_reset()` clears the page view only; it does not free or zero your buffers.
- Make sure sizes match what the layer/network expects.
- Tensor layout is CHW: `(channel * h + row) * w + column`.
- Prepare pages carefully before calling `Create()` on layers/networks.
