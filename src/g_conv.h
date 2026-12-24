/**
 * @file g_conv.h
 *
 * @brief 2-D convolution layer: forward pass, backpropagation and SGD updates.
 *
 * @date December, 2026
 * @author Gino Francesco Bogo
 * @copyright Copyright (c) 2026 Gino Francesco Bogo. MIT License.
 * @version 1.0.0
 */

#ifndef G_CONV_H
#define G_CONV_H

#include <stdbool.h> // bool

#include "g_act_func.h"  // g_act_func_type_t, g_act_func_alone_call_t, g_act_func_args_t
#include "g_container.h" // f_tensor_t, f_vector_t

/**
 * @par Contract
 * - Lifecycle: call g_conv_vtable() once per object before Create/Destroy (or
 *   again after Destroy). Configure fields/buffers, then call Create().
 *
 * - Buffers: caller-owned; must outlive the layer and must not be resized or
 *   re-aliased after Create(). de_dx is optional (NULL ptr skips input-gradient
 *   computation).
 *
 * - Layout (planar CHW): element (c, y, x) is at ptr[(c * h + y) * w + x].
 *
 * - Parameters: W[o][i][ky][kx] flattened as ((o * in_c + i) * kh + ky) * kw + kx;
 *   bias B[o] has out_c entries.
 *
 * - Step order (per sample): Step_Forward -> Step_Errors -> Step_Adjust ->
 *   Step_Backward. Out-of-order calls are no-ops (tracked by _*_done flags).
 *
 * - Activations: elementwise only (LINEAR, TANH, RELU, LEAKY_RELU, SWISH, ELU,
 *   SOFTPLUS, GELU, HARD_SWISH, SIGMOID). PRELU/SOFTMAX rejected by Create().
 *   LEAKY_RELU/ELU require af_args.ptr != NULL and af_args.len >= 1.
 *
 * - Hot weights: Get_Weights()/Set_Weights(). Set_Weights() is sample-boundary
 *   only and validates count + finite values before copy.
 *
 * - Momentum: optional velocity.ptr is a caller-owned buffer of w.len floats;
 *   momentum must be in [0, 1). NULL velocity => plain SGD. Bias updates are
 *   always plain SGD.
 *
 * - LR schedule: if lr_base > 0, g_cnn Step_Adjust applies lr_base * lr_multiplier
 *   before the local heuristic, then decays lr_multiplier by lr_decay. If
 *   lr_base == 0, schedule is disabled and lr is heuristic-only.
 */

// -----------------------------------------------------------------------------
// SECTION: public types

/**
 * @brief 2-D convolution layer over planar CHW tensors.
 *
 * Buffers, weights and biases are caller-owned views configured before
 * @c Create. See the Contract block above for layout, activation and
 * step-order rules.
 */
typedef struct g_conv_t {
    // configuration (set before Create)
    int l_id;  ///< Layer index.
    int in_c;  ///< Number of input channels.
    int in_h;  ///< Input height.
    int in_w;  ///< Input width.
    int out_c; ///< Number of output channels.
    int kh;    ///< Kernel height.
    int kw;    ///< Kernel width.
    int sh;    ///< Vertical stride.
    int sw;    ///< Horizontal stride.
    int ph;    ///< Vertical padding.
    int pw;    ///< Horizontal padding.

    // forward buffers (caller-owned views)
    f_tensor_t x;     ///< Input feature map (@c in_c x @c in_h x @c in_w).
    f_tensor_t z;     ///< Pre-activation output (@c out_c x @c out_h x @c out_w).
    f_tensor_t y;     ///< Activated output (@c out_c x @c out_h x @c out_w).
    f_tensor_t dy_dz; ///< Activation derivative (@c out_c x @c out_h x @c out_w).

    // backward buffers (caller-owned views)
    f_tensor_t de_dy; ///< dE/dy of this layer's output.
    f_tensor_t de_dx; ///< Optional dE/dx of this layer's input.

    // parameters (caller-owned)
    f_vector_t w;        ///< Weights, @c out_c * @c in_c * @c kh * @c kw entries.
    f_vector_t b;        ///< Biases, @c out_c entries.
    f_vector_t velocity; ///< Optional momentum buffer (@c w.len), caller-owned.

    // activation
    g_act_func_type_t af_type; ///< Elementwise activation type.
    g_act_func_args_t af_args; ///< Activation arguments (for example alpha).
    g_act_func_alone_call_t af_call; ///< Resolved by Create.

    // learning-rate state (same heuristic as g_layer)
    float lr;  ///< Learning rate (adjusted by Step_Adjust).
    float mse; ///< Mean squared gradient de_dy (lr heuristic, not loss).

    // momentum / scheduling
    float momentum;      ///< Momentum coefficient in [0, 1).
    float lr_base;       ///< > 0 enables the lr_base * lr_multiplier schedule.
    float lr_decay;      ///< Multiplicative decay per sample (<= 1.0f).
    float lr_multiplier; ///< Running decay multiplier.

    // computed by Create (read-only afterwards)
    int out_h; ///< Output height computed by Create.
    int out_w; ///< Output width computed by Create.

    // functions
    /**
     * @brief Validate the layer and compute its output dimensions.
     *
     * @param[in,out] self  Linked convolution layer to create.
     * @return true on success; false if validation fails.
     */
    bool (*Create)(struct g_conv_t *self);

    /**
     * @brief Reset step state; releases no caller-owned buffers.
     *
     * @param[in,out] self  Layer to destroy. NULL is tolerated (no-op).
     */
    void (*Destroy)(struct g_conv_t *self);

    /**
     * @brief Randomize weights (He or Xavier, by activation) and set biases.
     *
     * Also clears the momentum velocity buffer when present.
     *
     * @param[in,out] self  Safe convolution layer.
     * @param[in]     bias  Constant bias value.
     */
    void (*Init_Weights)(struct g_conv_t *self, float bias);

    /**
     * @brief Copy this convolution layer's weights and biases into @p dst.
     *
     * Layout: @c w flattened as W[o][i][ky][kx] followed by @c b (out_c entries).
     * Allowed mid-sample; requires a safe layer with valid parameter buffers.
     *
     * @param[in]  self   Safe convolution layer.
     * @param[out] dst    Destination buffer; must be non-NULL.
     * @param[in]  count  Destination length in floats; must equal w.len + b.len.
     * @return true on success; false on invalid arguments, size mismatch or
     *         unsafe layer.
     */
    bool (*Get_Weights)(const struct g_conv_t *self, float *dst, int count);

    /**
     * @brief Replace this convolution layer's weights and biases in place.
     *
     * Hot weight update: accepted only at a sample boundary (all step-order flags
     * clear). Validates @p src (non-NULL, exact count, all finite values) before
     * copying. On failure no weights are modified.
     *
     * @param[in,out] self   Convolution layer to update.
     * @param[in]     src    Source buffer (same layout as Get_Weights).
     * @param[in]     count  Source length in floats; must equal w.len + b.len.
     * @return true on success; false on invalid arguments, unsafe point, size
     *         mismatch or non-finite source values.
     */
    bool (*Set_Weights)(struct g_conv_t *self, const float *src, int count);

    /**
     * @brief Run the convolution forward pass and activation.
     *
     * @param[in,out] self  Convolution layer to evaluate.
     */
    void (*Step_Forward)(struct g_conv_t *self);

    /**
     * @brief Propagate the output gradient into the input gradient buffer.
     *
     * @param[in,out] self  Convolution layer whose error is propagated.
     */
    void (*Step_Errors)(struct g_conv_t *self);

    /**
     * @brief Adjust the learning rate from the gradient magnitude heuristic.
     *
     * @param[in,out] self  Convolution layer to adjust.
     */
    void (*Step_Adjust)(struct g_conv_t *self);

    /**
     * @brief Apply the SGD (or momentum SGD) weight and bias updates.
     *
     * @param[in,out] self  Convolution layer to update.
     */
    void (*Step_Backward)(struct g_conv_t *self);

    /**
     * @brief Validate the layer and compute its output dimensions.
     *
     * @param[in] self  Convolution layer to validate.
     * @return true if and only if every invariant holds.
     */
    bool (*Check)(const struct g_conv_t *self);

    // intrinsic
    bool _is_safe;  ///< Layer passed validation and Create.
    bool _fwd_done; ///< Step_Forward ran since last Backward.
    bool _err_done; ///< Step_Errors ran since last Forward.
    bool _adj_done; ///< Step_Adjust ran since last Errors.
} g_conv_t;

// -----------------------------------------------------------------------------
// SECTION: public API

/**
 * @brief Bind a convolution object's function pointers and reset its state.
 *
 * Must be called exactly once before Create/Destroy (or again after Destroy);
 * re-binding a live layer is unsupported. Clears all configuration and buffer
 * fields, sets @c l_id to -1, @c af_type to UNKNOWN and clears the safety and
 * step-order flags.
 *
 * @param[in,out] self  Convolution object to link. NULL is tolerated (no-op).
 */
extern void g_conv_vtable(g_conv_t *self);

#endif // G_CONV_H

// -----------------------------------------------------------------------------
// End of File
