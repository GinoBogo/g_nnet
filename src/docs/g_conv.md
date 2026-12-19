# `g_conv` — 2D convolution layer

## What it is
`g_conv_t` is a 2D convolution layer.

It slides small filters (kernels) over an input feature map and produces an output feature map.
It can also run backward steps for training.

The layer does not own buffers or parameters. You provide them.

## What it is for
Use `g_conv` when you want to detect local patterns in 2D data, such as edges or shapes.

This layer is usually used in a CNN pipeline.

## How it works (simple flow)
1. **Bind** the layer: `g_conv_vtable(&conv)`.
2. Set shape/settings (`in_c/h/w`, `out_c`, `kh/kw`, `sh/sw`, `ph/pw`, activation, learning values).
3. Set caller-owned buffers (`x`, `z`, `y`, `dy_dz`, `de_dy`, optional `de_dx`) and parameters (`w`, `b`, optional `velocity`).
4. **Create** the layer: `conv.Create(&conv)`.
5. Initialize weights (`Init_Weights`) or load your own values.
6. For each training sample, run in order:
   - `Step_Forward`
   - `Step_Errors`
   - `Step_Adjust`
   - `Step_Backward`
7. **Destroy** when done: `conv.Destroy(&conv)`.

## Kernels (simple explanation)
A kernel is a small table of weights. The layer multiplies kernel values with a local input patch, adds them up, and writes one output value.

- `kh`, `kw`: kernel height and width.
- `in_c`: input channels.
- `out_c`: number of filters (output channels).

Each output filter has one kernel per input channel, plus one bias value.

## Weight layout
You provide:
- `w` (weights): length `out_c * in_c * kh * kw`
- `b` (biases): length `out_c`

Weight order is:

`W[out_filter][input_channel][kernel_row][kernel_col]`

Flat index:

```c
index = ((o * in_c + i) * kh + ky) * kw + kx;
```

Example: `in_c=1, out_c=2, kh=3, kw=3` means `w` has 18 values and `b` has 2 values.

## Main parts
- **Shape/settings**: `in_c/h/w`, `out_c`, `kh/kw`, `sh/sw`, `ph/pw`.
- **Buffers**: `x`, `z`, `y`, `dy_dz`, `de_dy`, optional `de_dx`.
- **Parameters**: `w`, `b`, optional `velocity`.
- **Activation**: `af_type`, `af_args`, `af_call`.
- **Training state**: `lr`, `mse`, `momentum`, `lr_base`, `lr_decay`, `lr_multiplier`.
- **API**: `Create`, `Destroy`, `Init_Weights`, `Get_Weights`, `Set_Weights`, `Check`, `Step_Forward`, `Step_Errors`, `Step_Adjust`, `Step_Backward`.

## Small example (simplified)
```c
#include "g_conv.h"

g_conv_t conv;
g_conv_vtable(&conv);

conv.in_c = 1; conv.in_h = 5; conv.in_w = 5;
conv.out_c = 2; conv.kh = 3; conv.kw = 3;
conv.sh = 1; conv.sw = 1; conv.ph = 0; conv.pw = 0;
conv.af_type = RELU;
conv.lr = 0.01f;

/* set x/z/y/dy_dz/de_dy/de_dx, w, b buffers before Create() */

if (conv.Create(&conv)) {
    conv.Init_Weights(&conv, 0.0f);
    conv.Step_Forward(&conv);
    conv.Step_Errors(&conv);
    conv.Step_Adjust(&conv);
    conv.Step_Backward(&conv);
    conv.Destroy(&conv);
}
```

## Common mistakes / tips
- Call `g_conv_vtable()` before `Create()`.
- Buffers and parameters are caller-owned and must match expected sizes.
- Tensor layout is CHW (channel, height, width).
- `de_dx` is optional (`NULL`) when you do not need input gradients.
- Supported activations are elementwise only (for example `SOFTMAX` and `PRELU` are rejected).
- Run training steps in order. Out-of-order calls are no-ops.
- `Set_Weights()` works only at a sample boundary and checks size/finite values.
- `Destroy()` resets state; it does not free your buffers.
