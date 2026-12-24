# `g_act_func` — activation functions

## What it is
`g_act_func` provides the elementwise activation functions used by layers and
networks, plus the dispatcher that maps an activation type to its
implementation.

## What it is for
Use `g_act_func` when you need to resolve or apply an activation function
outside of a `g_neuron_t` or `g_layer_t` context (for example, from a
convolution layer that keeps flat buffers).

## Main functions
- `g_act_func_resolve(...)`: maps a `g_act_func_type_t` to its `g_act_func_alone_call_t` callback.
- `g_act_func_apply(...)`: applies a resolved callback to flat z/y/dy_dz buffers.
  Built-in callbacks use an internal batch fast path; custom callbacks keep the
  per-element dispatch path.
- `g_act_func_apply_page(...)`: applies a page's activation callback to `n`
  elements, using the same built-in batch fast path and a per-neuron fallback
  for custom callbacks.

The callback typedef is `g_act_func_alone_call_t`.

## Activation types
Defined in `g_page.h` (`g_act_func_type_t`):
- `LINEAR`, `TANH`, `RELU`, `LEAKY_RELU`, `PRELU`, `SWISH`, `ELU`, `SOFTPLUS`, `GELU`, `HARD_SWISH`, `SIGMOID`, `SOFTMAX`
- `UNKNOWN` (-1): rejected by the resolver.

## Small example (simplified)
```c
#include "g_act_func.h"
#include "g_page.h"

g_pages_t pages = { .ptr = page_array, .len = 1 };
g_page_t  *p    = &pages.ptr[0];

/* page buffers already set up, af_type already chosen */

g_act_func_alone_call_t af_call = g_act_func_resolve(p->af_type);
if (af_call != NULL) {
    g_act_func_apply(af_call, p->af_args, p->z.ptr, p->y.ptr, p->dy_dz.ptr, p->y.len);
}
```

## Common mistakes / tips
- `g_act_func_resolve()` returns `NULL` for `UNKNOWN` or out-of-range types (no silent fallback).
- `g_act_func_apply()` is a no-op if any buffer or `@p af_call` is `NULL`.
- `LEAKY_RELU`/`ELU` require `af_args.len >= 1`; `PRELU` requires `af_args.len == y.len`; `SOFTMAX` requires `af_args.len >= 2`.
