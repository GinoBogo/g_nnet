/**
 * @file g_act_func.c
 *
 * @brief Implementation of the activation functions declared in g_act_func.h.
 *
 * @date December, 2026
 * @author Gino Francesco Bogo
 * @copyright Copyright (c) 2026 Gino Francesco Bogo. MIT License.
 * @version 1.0.0
 */

#include "g_act_func.h"

#include <math.h>   // expf, tanhf, log1pf
#include <stddef.h> // NULL

#include "g_page.h"

// -----------------------------------------------------------------------------
// SECTION: local helpers

/**
 * @brief LINEAR activation: y = z.
 *
 * Identity activation, mainly for input passthrough layers.
 *
 * @param[in] page  Page owning the @c z/@c y/@c dy_dz buffers.
 * @param[in] n_id  Neuron index within the page.
 *
 * @note Derivative dy/dz = 1.
 */
static void _af_linear(g_page_t *page, int n_id) {
    float *Z = &page->z.ptr[n_id];
    float *Y = &page->y.ptr[n_id];

    *Y = *Z;

    float *dY_dZ = &page->dy_dz.ptr[n_id];

    *dY_dZ = 1.0f;
}

/**
 * @brief TANH activation: y = tanh(z).
 *
 * Bounded hyperbolic tangent.
 *
 * @param[in] page  Page owning the @c z/@c y/@c dy_dz buffers.
 * @param[in] n_id  Neuron index within the page.
 *
 * @note Derivative dy/dz = 1 - y*y.
 */
static void _af_tanh(g_page_t *page, int n_id) {
    float *Z = &page->z.ptr[n_id];
    float *Y = &page->y.ptr[n_id];

    *Y = tanhf(*Z);

    float *dY_dZ = &page->dy_dz.ptr[n_id];

    *dY_dZ = 1.0f - ((*Y) * (*Y));
}

/**
 * @brief RELU activation: y = z > 0 ? z : 0.
 *
 * Rectified linear unit.
 *
 * @param[in] page  Page owning the @c z/@c y/@c dy_dz buffers.
 * @param[in] n_id  Neuron index within the page.
 *
 * @note Derivative dy/dz = z > 0 ? 1 : 0 (0 at z == 0).
 */
static void _af_relu(g_page_t *page, int n_id) {
    float *Z = &page->z.ptr[n_id];
    float *Y = &page->y.ptr[n_id];

    *Y = *Z > 0.0f ? *Z : 0.0f;

    float *dY_dZ = &page->dy_dz.ptr[n_id];

    *dY_dZ = *Z > 0.0f ? 1.0f : 0.0f;
}

/**
 * @brief LEAKY_RELU activation: y = z > 0 ? z : alpha*z.
 *
 * Slope alpha is read from @c page->af_args.ptr[0] (required by Create).
 *
 * @param[in] page  Page owning the @c z/@c y/@c dy_dz buffers.
 * @param[in] n_id  Neuron index within the page.
 *
 * @note Derivative dy/dz = z > 0 ? 1 : alpha.
 */
static void _af_leaky_relu(g_page_t *page, int n_id) {
    float *Z = &page->z.ptr[n_id];
    float *Y = &page->y.ptr[n_id];

    const float alpha = page->af_args.ptr[0];

    *Y = *Z > 0.0f ? *Z : alpha * (*Z);

    float *dY_dZ = &page->dy_dz.ptr[n_id];

    *dY_dZ = *Z > 0.0f ? 1.0f : alpha;
}

/**
 * @brief PRELU activation: y = z > 0 ? z : beta*z.
 *
 * Per-neuron slope beta = @c page->af_args.ptr[n_id] (required by Create). Beta
 * is learned in g_layer Step_Backward for z <= 0.
 *
 * @param[in] page  Page owning the @c z/@c y/@c dy_dz buffers.
 * @param[in] n_id  Neuron index within the page.
 *
 * @note Derivative dy/dz = z > 0 ? 1 : beta.
 */
static void _af_prelu(g_page_t *page, int n_id) {
    float *Z = &page->z.ptr[n_id];
    float *Y = &page->y.ptr[n_id];

    const float beta = page->af_args.ptr[n_id];

    *Y = *Z > 0.0f ? *Z : beta * (*Z);

    float *dY_dZ = &page->dy_dz.ptr[n_id];

    *dY_dZ = *Z > 0.0f ? 1.0f : beta;
}

/**
 * @brief SWISH activation: y = z * sigma(z), sigma(z) = 1 / (1 + exp(-z)).
 *
 * Silu activation.
 *
 * @param[in] page  Page owning the @c z/@c y/@c dy_dz buffers.
 * @param[in] n_id  Neuron index within the page.
 *
 * @note Derivative dy/dz = y + sigma*(1 - y), equivalent to sigma + y*(1 -
 *       sigma).
 */
static void _af_swish(g_page_t *page, int n_id) {
    float *Z = &page->z.ptr[n_id];
    float *Y = &page->y.ptr[n_id];

    const float sigma = 1.0f / (1.0f + expf(-(*Z)));

    *Y = (*Z) * sigma;

    float *dY_dZ = &page->dy_dz.ptr[n_id];

    *dY_dZ = (*Y) + sigma * (1.0f - (*Y));
}

/**
 * @brief ELU activation: y = z > 0 ? z : alpha*(exp(z) - 1).
 *
 * Alpha is read from @c page->af_args.ptr[0] (required by Create).
 *
 * @param[in] page  Page owning the @c z/@c y/@c dy_dz buffers.
 * @param[in] n_id  Neuron index within the page.
 *
 * @note Derivative dy/dz = z > 0 ? 1 : y + alpha.
 */
static void _af_elu(g_page_t *page, int n_id) {
    float *Z = &page->z.ptr[n_id];
    float *Y = &page->y.ptr[n_id];

    const float alpha = page->af_args.ptr[0];

    *Y = *Z > 0.0f ? *Z : alpha * (expf(*Z) - 1.0f);

    float *dY_dZ = &page->dy_dz.ptr[n_id];

    *dY_dZ = *Z > 0.0f ? 1.0f : (*Y) + alpha;
}

/**
 * @brief SOFTPLUS activation: y = log(1 + exp(z)).
 *
 * Evaluated in the numerically stable branch form (expf only on non-positive
 * arguments) so large |z| cannot overflow to inf/NaN.
 *
 * @param[in] page  Page owning the @c z/@c y/@c dy_dz buffers.
 * @param[in] n_id  Neuron index within the page.
 *
 * @note Derivative dy/dz = sigmoid(z), computed stably per branch.
 */
static void _af_softplus(g_page_t *page, int n_id) {
    float *Z = &page->z.ptr[n_id];
    float *Y = &page->y.ptr[n_id];

    float *dY_dZ = &page->dy_dz.ptr[n_id];

    // Numerically stable form: expf() is only evaluated on non-positive
    // arguments, so large |Z| cannot overflow to inf/NaN.
    if (*Z >= 0.0f) {
        const float e = expf(-(*Z));

        *Y     = (*Z) + log1pf(e);
        *dY_dZ = 1.0f / (1.0f + e);
    } else {
        const float e = expf(*Z);

        *Y     = log1pf(e);
        *dY_dZ = e / (1.0f + e);
    }
}

/**
 * @brief GELU activation (tanh approximation): y = 0.5*z*(1 + tanh(u)).
 *
 * @c u = sqrt(2/pi)*(z + 0.044715*z^3). @p page->af_args is unused.
 *
 * @param[in] page  Page owning the @c z/@c y/@c dy_dz buffers.
 * @param[in] n_id  Neuron index within the page.
 *
 * @note Derivative dy/dz = 0.5*(1 + tanh(u)) + 0.5*z*(1 - tanh(u)^2)*u'(z),
 *       with u'(z) = sqrt(2/pi)*(1 + 3*0.044715*z^2). Values with |z| >= 10
 *       short-circuit to the saturated limits (z, 1) and (0, 0): tanhf
 *       saturates exactly there, so the exact form would yield 0 * inf = NaN.
 */
static void _af_gelu(g_page_t *page, int n_id) {
    float *Z = &page->z.ptr[n_id];
    float *Y = &page->y.ptr[n_id];

    float *dY_dZ = &page->dy_dz.ptr[n_id];

    const float z = *Z;

    if (z >= 10.0f) { // saturated: GELU(z) == z, derivative 1
        *Y     = z;
        *dY_dZ = 1.0f;
    } else if (z <= -10.0f) { // saturated: GELU(z) == 0, derivative 0
        *Y     = 0.0f;
        *dY_dZ = 0.0f;
    } else {
        const float u = 0.79788456f * z * (1.0f + 0.044715f * z * z);
        const float t = tanhf(u);

        *Y = 0.5f * z * (1.0f + t);

        const float du = 0.79788456f * (1.0f + 0.134145f * z * z);

        *dY_dZ = (0.5f * (1.0f + t)) + (0.5f * z * (1.0f - (t * t)) * du);
    }
}

/**
 * @brief HARD_SWISH activation: y = z*clamp(z + 3, 0, 6)/6.
 *
 * @p page->af_args is unused.
 *
 * @param[in] page  Page owning the @c z/@c y/@c dy_dz buffers.
 * @param[in] n_id  Neuron index within the page.
 *
 * @note Derivative dy/dz = 0 for z <= -3, (2*z + 3)/6 for -3 < z < 3 and 1
 *       for z >= 3; at the two kinks the one-sided subgradient is selected.
 */
static void _af_hard_swish(g_page_t *page, int n_id) {
    float *Z = &page->z.ptr[n_id];
    float *Y = &page->y.ptr[n_id];

    float *dY_dZ = &page->dy_dz.ptr[n_id];

    const float z = *Z;
    const float r = z + 3.0f;

    if (r <= 0.0f) {
        *Y     = 0.0f;
        *dY_dZ = 0.0f;
    } else if (r >= 6.0f) {
        *Y     = z;
        *dY_dZ = 1.0f;
    } else {
        *Y     = z * r * (1.0f / 6.0f);
        *dY_dZ = (2.0f * z + 3.0f) * (1.0f / 6.0f);
    }
}

/**
 * @brief SIGMOID activation: y = 1 / (1 + exp(-z)).
 *
 * Logistic activation, output in (0, 1).
 *
 * @param[in] page  Page owning the @c z/@c y/@c dy_dz buffers.
 * @param[in] n_id  Neuron index within the page.
 *
 * @note Derivative dy/dz = y*(1 - y).
 */
static void _af_sigmoid(g_page_t *page, int n_id) {
    float *Z = &page->z.ptr[n_id];
    float *Y = &page->y.ptr[n_id];

    *Y = 1.0f / (1.0f + expf(-(*Z)));

    float *dY_dZ = &page->dy_dz.ptr[n_id];

    *dY_dZ = (*Y) * (1.0f - (*Y));
}

/**
 * @brief SOFTMAX activation: y = exp(z - Z_max) / sum_exp.
 *
 * @c sum_exp (@c af_args.ptr[0]) and @c Z_max (@c af_args.ptr[1]) are
 * layer-owned scratch values computed by g_layer Step_Forward between the Z and
 * Y phases; subtracting Z_max keeps expf arguments <= 0.
 *
 * @param[in] page  Page owning the @c z/@c y/@c dy_dz buffers.
 * @param[in] n_id  Neuron index within the page.
 *
 * @note Only the diagonal term y*(1-y) is stored in @c dy_dz. The exact softmax
 *       Jacobian-vector product (off-diagonal terms included) is applied in
 *       g_layer Step_Errors/Step_Backward, which bypass @c dy_dz for SOFTMAX
 *       pages.
 */
static void _af_softmax(g_page_t *page, int n_id) {
    float *Z = &page->z.ptr[n_id];
    float *Y = &page->y.ptr[n_id];

    const float sum_exp = page->af_args.ptr[0];
    const float Z_max   = page->af_args.ptr[1];

    *Y = expf(*Z - Z_max) / sum_exp;

    float *dY_dZ = &page->dy_dz.ptr[n_id];

    // NOTE: diagonal term only. The exact softmax Jacobian-vector product
    // is applied in g_layer Step_Errors/Step_Backward, which bypass this.
    *dY_dZ = (*Y) * (1.0f - (*Y));
}

// -----------------------------------------------------------------------------
// SECTION: public API

g_act_func_call_t g_act_func_resolve(g_act_func_type_t af_type) {
    g_act_func_call_t rvalue = NULL;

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
 * Builds a temporary page view over the flat buffers and dispatches to the
 * resolved activation callback. Used by convolution layers so they do not
 * need to know the layout of g_page_t.
 *
 * @param[in]     af_call  Resolved activation callback (non-NULL).
 * @param[in]     af_args  Activation arguments (LEAKY_RELU/ELU alpha).
 * @param[in]     z        Pre-activation buffer, @p n elements.
 * @param[in,out] y        Output buffer, @p n elements.
 * @param[in,out] dy_dz    Derivative buffer, @p n elements.
 * @param[in]     n        Number of elements (must be > 0).
 */
void g_act_func_apply(g_act_func_call_t af_call, g_act_func_args_t af_args, float *z, float *y, float *dy_dz, int n) {
    if ((af_call == NULL) || (z == NULL) || (y == NULL) || (dy_dz == NULL) || (n <= 0)) {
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

// -----------------------------------------------------------------------------
// End of File
