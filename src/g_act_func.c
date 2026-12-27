/**
 * @file g_act_func.c
 *
 * @brief Activation functions and their derivatives.
 *
 * @date December, 2026
 * @author Gino Francesco Bogo
 * @copyright Copyright (c) 2026 Gino Francesco Bogo. MIT License.
 * @version 1.0.0
 */

#include "g_act_func.h"

#include <math.h>   // expf, tanhf, log1pf
#include <stddef.h> // NULL, size_t

#include "g_page.h"

// -----------------------------------------------------------------------------
// SECTION: local types

typedef void (*g_act_func_batch_call_t)(g_act_func_args_t args, const float *restrict z, float *restrict y, float *restrict dy_dz, int n);

typedef struct _af_batch_entry_t {
    g_act_func_alone_call_t alone;
    g_act_func_batch_call_t batch;
} _af_batch_entry_t;

// -----------------------------------------------------------------------------
// SECTION: local helpers

/**
 * @brief LINEAR activation: y = z.
 *
 * Identity activation, mainly for input passthrough layers.
 *
 * @param[in]  args  Activation arguments (unused).
 * @param[in]  z     Pre-activation buffer, n elements.
 * @param[out] y     Output buffer, n elements.
 * @param[out] dy_dz Derivative buffer, n elements.
 * @param[in]  i     Neuron index within the buffers.
 *
 * @note Derivative dy/dz = 1.
 */
static inline void _af_linear_at(g_act_func_args_t args, const float *z, float *y, float *dy_dz, int i) {
    (void)args;

    y[i]     = z[i];
    dy_dz[i] = 1.0f;
}

/**
 * @brief TANH activation: y = tanh(z).
 *
 * Bounded hyperbolic tangent.
 *
 * @param[in]  args  Activation arguments (unused).
 * @param[in]  z     Pre-activation buffer, n elements.
 * @param[out] y     Output buffer, n elements.
 * @param[out] dy_dz Derivative buffer, n elements.
 * @param[in]  i     Neuron index within the buffers.
 *
 * @note Derivative dy/dz = 1 - y*y.
 */
static inline void _af_tanh_at(g_act_func_args_t args, const float *z, float *y, float *dy_dz, int i) {
    (void)args;

    const float v = tanhf(z[i]);
    y[i]          = v;
    dy_dz[i]      = 1.0f - (v * v);
}

/**
 * @brief RELU activation: y = z > 0 ? z : 0.
 *
 * Rectified linear unit.
 *
 * @param[in]  args  Activation arguments (unused).
 * @param[in]  z     Pre-activation buffer, n elements.
 * @param[out] y     Output buffer, n elements.
 * @param[out] dy_dz Derivative buffer, n elements.
 * @param[in]  i     Neuron index within the buffers.
 *
 * @note Derivative dy/dz = z > 0 ? 1 : 0 (0 at z == 0).
 */
static inline void _af_relu_at(g_act_func_args_t args, const float *z, float *y, float *dy_dz, int i) {
    (void)args;

    const float v = z[i];
    y[i]          = v > 0.0f ? v : 0.0f;
    dy_dz[i]      = v > 0.0f ? 1.0f : 0.0f;
}

/**
 * @brief LEAKY_RELU activation: y = z > 0 ? z : alpha*z.
 *
 * Slope alpha is read from args.ptr[0] (required by Create).
 *
 * @param[in]  args  Activation arguments (alpha read from ptr[0]).
 * @param[in]  z     Pre-activation buffer, n elements.
 * @param[out] y     Output buffer, n elements.
 * @param[out] dy_dz Derivative buffer, n elements.
 * @param[in]  i     Neuron index within the buffers.
 *
 * @note Derivative dy/dz = z > 0 ? 1 : alpha.
 */
static inline void _af_leaky_relu_at(g_act_func_args_t args, const float *z, float *y, float *dy_dz, int i) {
    const float alpha = args.ptr[0];
    const float v     = z[i];

    y[i]     = v > 0.0f ? v : alpha * v;
    dy_dz[i] = v > 0.0f ? 1.0f : alpha;
}

/**
 * @brief PRELU activation: y = z > 0 ? z : beta*z.
 *
 * Per-neuron slope beta = args.ptr[i] (required by Create). Beta learned in
 * g_layer Step_Backward for z <= 0.
 *
 * @param[in]  args  Activation arguments (per-neuron beta read from ptr[i]).
 * @param[in]  z     Pre-activation buffer, n elements.
 * @param[out] y     Output buffer, n elements.
 * @param[out] dy_dz Derivative buffer, n elements.
 * @param[in]  i     Neuron index within the buffers.
 *
 * @note Derivative dy/dz = z > 0 ? 1 : beta.
 */
static inline void _af_prelu_at(g_act_func_args_t args, const float *z, float *y, float *dy_dz, int i) {
    const float beta = args.ptr[i];
    const float v    = z[i];

    y[i]     = v > 0.0f ? v : beta * v;
    dy_dz[i] = v > 0.0f ? 1.0f : beta;
}

/**
 * @brief SWISH activation: y = z * sigma(z), sigma(z) = 1 / (1 + exp(-z)).
 *
 * Silu activation.
 *
 * @param[in]  args  Activation arguments (unused).
 * @param[in]  z     Pre-activation buffer, n elements.
 * @param[out] y     Output buffer, n elements.
 * @param[out] dy_dz Derivative buffer, n elements.
 * @param[in]  i     Neuron index within the buffers.
 *
 * @note Derivative dy/dz = y + sigma*(1 - y), equivalent to sigma + y*(1 - sigma).
 */
static inline void _af_swish_at(g_act_func_args_t args, const float *z, float *y, float *dy_dz, int i) {
    (void)args;

    const float v     = z[i];
    const float sigma = 1.0f / (1.0f + expf(-v));
    const float out   = v * sigma;

    y[i]     = out;
    dy_dz[i] = out + sigma * (1.0f - out);
}

/**
 * @brief ELU activation: y = z > 0 ? z : alpha*(exp(z) - 1).
 *
 * Alpha is read from args.ptr[0] (required by Create).
 *
 * @param[in]  args  Activation arguments (alpha read from ptr[0]).
 * @param[in]  z     Pre-activation buffer, n elements.
 * @param[out] y     Output buffer, n elements.
 * @param[out] dy_dz Derivative buffer, n elements.
 * @param[in]  i     Neuron index within the buffers.
 *
 * @note Derivative dy/dz = z > 0 ? 1 : y + alpha.
 */
static inline void _af_elu_at(g_act_func_args_t args, const float *z, float *y, float *dy_dz, int i) {
    const float alpha = args.ptr[0];
    const float v     = z[i];
    const float out   = v > 0.0f ? v : alpha * (expf(v) - 1.0f);

    y[i]     = out;
    dy_dz[i] = v > 0.0f ? 1.0f : out + alpha;
}

/**
 * @brief SOFTPLUS activation: y = log(1 + exp(z)).
 *
 * Numerically stable branchless form (expf is evaluated on -|z|) so large |z|
 * cannot overflow to inf/NaN.
 *
 * @param[in]  args  Activation arguments (unused).
 * @param[in]  z     Pre-activation buffer, n elements.
 * @param[out] y     Output buffer, n elements.
 * @param[out] dy_dz Derivative buffer, n elements.
 * @param[in]  i     Neuron index within the buffers.
 *
 * @note Derivative dy/dz = sigmoid(z), selected by the sign of z.
 */
static inline void _af_softplus_at(g_act_func_args_t args, const float *z, float *y, float *dy_dz, int i) {
    (void)args;

    const float v     = z[i];
    const float e     = expf(-fabsf(v)); // exponent is always <= 0: no overflow
    const float denom = 1.0f + e;

    y[i]     = fmaxf(v, 0.0f) + log1pf(e);
    dy_dz[i] = (v >= 0.0f) ? (1.0f / denom) : (e / denom);
}

/**
 * @brief GELU activation (tanh approximation): y = 0.5*z*(1 + tanh(u)).
 *
 * u = sqrt(2/pi)*(z + 0.044715*z^3). args unused.
 *
 * @param[in]  args  Activation arguments (unused).
 * @param[in]  z     Pre-activation buffer, n elements.
 * @param[out] y     Output buffer, n elements.
 * @param[out] dy_dz Derivative buffer, n elements.
 * @param[in]  i     Neuron index within the buffers.
 *
 * @note Derivative dy/dz = 0.5*(1 + tanh(u)) + 0.5*z*(1 - tanh(u)^2)*u'(z),
 *       with u'(z) = sqrt(2/pi)*(1 + 3*0.044715*z^2). The polynomial input is
 *       clamped to [-10, 10] and the saturated limits (z, 1) and (0, 0) are
 *       selected for |z| >= 10 without branches.
 */
static inline void _af_gelu_at(g_act_func_args_t args, const float *z, float *y, float *dy_dz, int i) {
    (void)args;

    const float v = z[i];
    // Clamp only the polynomial/tanh input; final outputs use selects below
    // so saturated values (including huge finite values and +/-Inf) never
    // produce 0 * Inf NaNs in the derivative.
    const float vc = (v >= 10.0f) ? 10.0f : ((v <= -10.0f) ? -10.0f : v);
    const float u  = 0.79788456f * vc * (1.0f + 0.044715f * vc * vc);
    const float t  = tanhf(u);

    const float y_act  = 0.5f * vc * (1.0f + t);
    const float du     = 0.79788456f * (1.0f + 0.134145f * vc * vc);
    const float dy_act = (0.5f * (1.0f + t)) + (0.5f * vc * (1.0f - (t * t)) * du);

    y[i]     = (v >= 10.0f) ? v : ((v <= -10.0f) ? 0.0f : y_act);
    dy_dz[i] = (v >= 10.0f) ? 1.0f : ((v <= -10.0f) ? 0.0f : dy_act);
}

/**
 * @brief HARD_SWISH activation: y = z*clamp(z + 3, 0, 6)/6.
 *
 * args unused.
 *
 * @param[in]  args  Activation arguments (unused).
 * @param[in]  z     Pre-activation buffer, n elements.
 * @param[out] y     Output buffer, n elements.
 * @param[out] dy_dz Derivative buffer, n elements.
 * @param[in]  i     Neuron index within the buffers.
 *
 * @note Derivative dy/dz = 0 for z <= -3, (2*z + 3)/6 for -3 < z < 3 and 1
 *       for z >= 3; at the two kinks the one-sided subgradient is selected.
 */
static inline void _af_hard_swish_at(g_act_func_args_t args, const float *z, float *y, float *dy_dz, int i) {
    (void)args;

    const float v        = z[i];
    const float r        = v + 3.0f;
    const float y_inner  = v * r * (1.0f / 6.0f);
    const float dy_inner = (2.0f * v + 3.0f) * (1.0f / 6.0f);

    y[i]     = (r <= 0.0f) ? 0.0f : ((r >= 6.0f) ? v : y_inner);
    dy_dz[i] = (r <= 0.0f) ? 0.0f : ((r >= 6.0f) ? 1.0f : dy_inner);
}

/**
 * @brief SIGMOID activation: y = 1 / (1 + exp(-z)).
 *
 * Logistic activation, output in (0, 1).
 *
 * @param[in]  args  Activation arguments (unused).
 * @param[in]  z     Pre-activation buffer, n elements.
 * @param[out] y     Output buffer, n elements.
 * @param[out] dy_dz Derivative buffer, n elements.
 * @param[in]  i     Neuron index within the buffers.
 *
 * @note Derivative dy/dz = y*(1 - y).
 */
static inline void _af_sigmoid_at(g_act_func_args_t args, const float *z, float *y, float *dy_dz, int i) {
    (void)args;

    const float v = 1.0f / (1.0f + expf(-z[i]));

    y[i]     = v;
    dy_dz[i] = v * (1.0f - v);
}

/**
 * @brief SOFTMAX activation: y = exp(z - Z_max) / sum_exp.
 *
 * sum_exp (args.ptr[0]) and Z_max (args.ptr[1]); subtracting Z_max keeps expf
 * arguments <= 0.
 *
 * @param[in]  args  Activation arguments (sum_exp read from ptr[0], Z_max from
 *                   ptr[1]).
 * @param[in]  z     Pre-activation buffer, n elements.
 * @param[out] y     Output buffer, n elements.
 * @param[out] dy_dz Derivative buffer, n elements.
 * @param[in]  i     Neuron index within the buffers.
 *
 * @note Only the diagonal term y*(1-y) is stored in dy_dz. The exact softmax
 *       Jacobian-vector product is applied in g_layer Step_Errors/Step_Backward,
 *       which bypass dy_dz for SOFTMAX.
 */
static inline void _af_softmax_at(g_act_func_args_t args, const float *z, float *y, float *dy_dz, int i) {
    const float sum_exp = args.ptr[0];
    const float z_max   = args.ptr[1];
    const float v       = expf(z[i] - z_max) / sum_exp;

    y[i] = v;

    // NOTE: diagonal term only. The exact softmax Jacobian-vector product
    // is applied in g_layer Step_Errors/Step_Backward, which bypass this.
    dy_dz[i] = v * (1.0f - v);
}

// -----------------------------------------------------------------------------
// SECTION: per-neuron callbacks

static void _af_linear(g_page_t *page, int n_id) {
    _af_linear_at(page->af_args, page->z.ptr, page->y.ptr, page->dy_dz.ptr, n_id);
}

static void _af_tanh(g_page_t *page, int n_id) {
    _af_tanh_at(page->af_args, page->z.ptr, page->y.ptr, page->dy_dz.ptr, n_id);
}

static void _af_relu(g_page_t *page, int n_id) {
    _af_relu_at(page->af_args, page->z.ptr, page->y.ptr, page->dy_dz.ptr, n_id);
}

static void _af_leaky_relu(g_page_t *page, int n_id) {
    _af_leaky_relu_at(page->af_args, page->z.ptr, page->y.ptr, page->dy_dz.ptr, n_id);
}

static void _af_prelu(g_page_t *page, int n_id) {
    _af_prelu_at(page->af_args, page->z.ptr, page->y.ptr, page->dy_dz.ptr, n_id);
}

static void _af_swish(g_page_t *page, int n_id) {
    _af_swish_at(page->af_args, page->z.ptr, page->y.ptr, page->dy_dz.ptr, n_id);
}

static void _af_elu(g_page_t *page, int n_id) {
    _af_elu_at(page->af_args, page->z.ptr, page->y.ptr, page->dy_dz.ptr, n_id);
}

static void _af_softplus(g_page_t *page, int n_id) {
    _af_softplus_at(page->af_args, page->z.ptr, page->y.ptr, page->dy_dz.ptr, n_id);
}

static void _af_gelu(g_page_t *page, int n_id) {
    _af_gelu_at(page->af_args, page->z.ptr, page->y.ptr, page->dy_dz.ptr, n_id);
}

static void _af_hard_swish(g_page_t *page, int n_id) {
    _af_hard_swish_at(page->af_args, page->z.ptr, page->y.ptr, page->dy_dz.ptr, n_id);
}

static void _af_sigmoid(g_page_t *page, int n_id) {
    _af_sigmoid_at(page->af_args, page->z.ptr, page->y.ptr, page->dy_dz.ptr, n_id);
}

static void _af_softmax(g_page_t *page, int n_id) {
    _af_softmax_at(page->af_args, page->z.ptr, page->y.ptr, page->dy_dz.ptr, n_id);
}

// -----------------------------------------------------------------------------
// SECTION: batch callbacks

static void _af_linear_batch(g_act_func_args_t args, const float *restrict z, float *restrict y, float *restrict dy_dz, int n) {
    for (int i = 0; i < n; ++i) {
        _af_linear_at(args, z, y, dy_dz, i);
    }
}

static void _af_tanh_batch(g_act_func_args_t args, const float *restrict z, float *restrict y, float *restrict dy_dz, int n) {
    for (int i = 0; i < n; ++i) {
        _af_tanh_at(args, z, y, dy_dz, i);
    }
}

static void _af_relu_batch(g_act_func_args_t args, const float *restrict z, float *restrict y, float *restrict dy_dz, int n) {
    for (int i = 0; i < n; ++i) {
        _af_relu_at(args, z, y, dy_dz, i);
    }
}

static void _af_leaky_relu_batch(g_act_func_args_t args, const float *restrict z, float *restrict y, float *restrict dy_dz, int n) {
    const float alpha = args.ptr[0];

    for (int i = 0; i < n; ++i) {
        const float v = z[i];

        y[i]     = v > 0.0f ? v : alpha * v;
        dy_dz[i] = v > 0.0f ? 1.0f : alpha;
    }
}

static void _af_prelu_batch(g_act_func_args_t args, const float *restrict z, float *restrict y, float *restrict dy_dz, int n) {
    for (int i = 0; i < n; ++i) {
        _af_prelu_at(args, z, y, dy_dz, i);
    }
}

static void _af_swish_batch(g_act_func_args_t args, const float *restrict z, float *restrict y, float *restrict dy_dz, int n) {
    for (int i = 0; i < n; ++i) {
        _af_swish_at(args, z, y, dy_dz, i);
    }
}

static void _af_elu_batch(g_act_func_args_t args, const float *restrict z, float *restrict y, float *restrict dy_dz, int n) {
    const float alpha = args.ptr[0];

    for (int i = 0; i < n; ++i) {
        const float v   = z[i];
        const float out = v > 0.0f ? v : alpha * (expf(v) - 1.0f);

        y[i]     = out;
        dy_dz[i] = v > 0.0f ? 1.0f : out + alpha;
    }
}

static void _af_softplus_batch(g_act_func_args_t args, const float *restrict z, float *restrict y, float *restrict dy_dz, int n) {
    for (int i = 0; i < n; ++i) {
        _af_softplus_at(args, z, y, dy_dz, i);
    }
}

static void _af_gelu_batch(g_act_func_args_t args, const float *restrict z, float *restrict y, float *restrict dy_dz, int n) {
    for (int i = 0; i < n; ++i) {
        _af_gelu_at(args, z, y, dy_dz, i);
    }
}

static void _af_hard_swish_batch(g_act_func_args_t args, const float *restrict z, float *restrict y, float *restrict dy_dz, int n) {
    for (int i = 0; i < n; ++i) {
        _af_hard_swish_at(args, z, y, dy_dz, i);
    }
}

static void _af_sigmoid_batch(g_act_func_args_t args, const float *restrict z, float *restrict y, float *restrict dy_dz, int n) {
    for (int i = 0; i < n; ++i) {
        _af_sigmoid_at(args, z, y, dy_dz, i);
    }
}

static void _af_softmax_batch(g_act_func_args_t args, const float *restrict z, float *restrict y, float *restrict dy_dz, int n) {
    const float sum_exp = args.ptr[0];
    const float z_max   = args.ptr[1];

    for (int i = 0; i < n; ++i) {
        const float v = expf(z[i] - z_max) / sum_exp;

        y[i]     = v;
        dy_dz[i] = v * (1.0f - v);
    }
}

// -----------------------------------------------------------------------------
// SECTION: batch lookup

static const _af_batch_entry_t _af_batch_map[] = {
    {    _af_linear,     _af_linear_batch},
    {      _af_tanh,       _af_tanh_batch},
    {      _af_relu,       _af_relu_batch},
    {_af_leaky_relu, _af_leaky_relu_batch},
    {     _af_prelu,      _af_prelu_batch},
    {     _af_swish,      _af_swish_batch},
    {       _af_elu,        _af_elu_batch},
    {  _af_softplus,   _af_softplus_batch},
    {      _af_gelu,       _af_gelu_batch},
    {_af_hard_swish, _af_hard_swish_batch},
    {   _af_sigmoid,    _af_sigmoid_batch},
    {   _af_softmax,    _af_softmax_batch},
};

static g_act_func_batch_call_t _af_batch_for(g_act_func_alone_call_t alone) {
    const size_t count = sizeof(_af_batch_map) / sizeof(_af_batch_map[0]);

    for (size_t i = 0; i < count; ++i) {
        if (_af_batch_map[i].alone == alone) {
            return _af_batch_map[i].batch;
        }
    }

    return NULL;
}

// -----------------------------------------------------------------------------
// SECTION: public API

/**
 * @brief Resolve an activation callback for the given type.
 *
 * @param[in] af_type Activation type enum value.
 *
 * @return Resolved per-neuron activation callback, or NULL for UNKNOWN / out
 *         of range (no silent fallback).
 */
g_act_func_alone_call_t g_act_func_resolve(g_act_func_type_t af_type) {
    g_act_func_alone_call_t rvalue = NULL;

    switch (af_type) {
        case LINEAR: {
            rvalue = _af_linear;
        } break;

        case TANH: {
            rvalue = _af_tanh;
        } break;

        case RELU: {
            rvalue = _af_relu;
        } break;

        case LEAKY_RELU: {
            rvalue = _af_leaky_relu;
        } break;

        case PRELU: {
            rvalue = _af_prelu;
        } break;

        case SWISH: {
            rvalue = _af_swish;
        } break;

        case ELU: {
            rvalue = _af_elu;
        } break;

        case SOFTPLUS: {
            rvalue = _af_softplus;
        } break;

        case GELU: {
            rvalue = _af_gelu;
        } break;

        case HARD_SWISH: {
            rvalue = _af_hard_swish;
        } break;

        case SIGMOID: {
            rvalue = _af_sigmoid;
        } break;

        case SOFTMAX: {
            rvalue = _af_softmax;
        } break;

        default: { // UNKNOWN or out of range: no silent fallback
            rvalue = NULL;
        } break;
    }

    return rvalue;
}

/**
 * @brief Apply an activation callback to a flat output buffer.
 *
 * Uses the built-in batch fast path when @p af_call was resolved by
 * g_act_func_resolve(); custom callbacks fall back to the original per-element
 * temporary-page dispatch. Used by convolution layers so they do not need to
 * know the layout of g_page_t.
 *
 * @param[in]     af_call  Resolved activation callback (non-NULL).
 * @param[in]     af_args  Activation arguments (LEAKY_RELU/ELU alpha).
 * @param[in]     z        Pre-activation buffer, @p n elements.
 * @param[in,out] y        Output buffer, @p n elements.
 * @param[in,out] dy_dz    Derivative buffer, @p n elements.
 * @param[in]     n        Number of elements (must be > 0).
 */
void g_act_func_apply(g_act_func_alone_call_t af_call, g_act_func_args_t af_args, float *z, float *y, float *dy_dz, int n) {
    if ((af_call == NULL) || (z == NULL) || (y == NULL) || (dy_dz == NULL) || (n <= 0)) {
        return;
    }

    const g_act_func_batch_call_t batch = _af_batch_for(af_call);

    if (batch != NULL) {
        batch(af_args, z, y, dy_dz, n);
        return;
    }

    g_page_t page;
    g_page_reset(&page);
    page.af_args   = af_args;
    page.af_call   = af_call;
    page.z.ptr     = z;
    page.z.len     = n;
    page.y.ptr     = y;
    page.y.len     = n;
    page.dy_dz.ptr = dy_dz;
    page.dy_dz.len = n;

    for (int i = 0; i < n; ++i) {
        af_call(&page, i);
    }
}

/**
 * @brief Apply a page's activation callback to @p n elements.
 *
 * Uses the built-in batch fast path when @c page->af_call was resolved by
 * g_act_func_resolve(); custom callbacks fall back to the original per-neuron
 * loop with the real page pointer.
 *
 * @param[in,out] page  Page owning the @c z/@c y/@c dy_dz buffers.
 * @param[in]     n     Number of elements to process (must be > 0).
 *
 * @note No-op if @p page, @c page->af_call, or any buffer is NULL, or @p n <= 0.
 */
void g_act_func_apply_page(g_page_t *page, int n) {
    if ((page == NULL) || (page->af_call == NULL) || (page->z.ptr == NULL) || (page->y.ptr == NULL) || (page->dy_dz.ptr == NULL) ||
        (n <= 0)) {
        return;
    }

    const g_act_func_batch_call_t batch = _af_batch_for(page->af_call);

    if (batch != NULL) {
        batch(page->af_args, page->z.ptr, page->y.ptr, page->dy_dz.ptr, n);
        return;
    }

    for (int i = 0; i < n; ++i) {
        page->af_call(page, i);
    }
}

// -----------------------------------------------------------------------------
// End of File
