/**
 * @file g_act_func.h
 *
 * @brief Activation functions and their derivatives.
 *
 * @date December, 2026
 * @author Gino Francesco Bogo
 * @copyright Copyright (c) 2026 Gino Francesco Bogo. MIT License.
 * @version 1.0.0
 */

#ifndef G_ACT_FUNC_H
#define G_ACT_FUNC_H

struct g_page_t; // forward declaration

// -----------------------------------------------------------------------------
// SECTION: public types

/*
 * BNN  - Bayesian Neural Network
 * CNN  - Convolutional Neural Network
 * FFN  - Feed-Forward Network
 * GAN  - Generative Adversarial Network
 * LSTM - Long Short-Term Memory (networks)
 * MLP  - Multi-Layer Perceptron
 * RNN  - Recurrent Neural Network
 * SFFN - Shallow Feed-Forward Network
 * VAE  - Variational Autoencoder
 */

/**
 * @brief Activation function identifier for a page/layer.
 */
typedef enum g_act_func_type_t {
    LINEAR,     ///< For input layer (inputs value retaining).
    TANH,       ///< For hidden layers (MLP, SFFN, RNN, LSTM).
    RELU,       ///< For hidden layers (Deep FFN, MLP, CNN).
    LEAKY_RELU, ///< For hidden layers (Deep FFN, MLP, CNN).
    PRELU,      ///< For hidden layers (Deep FFN, MLP, CNN).
    SWISH,      ///< For hidden layers (Deep FFN, MLP, CNN).
    ELU,        ///< For hidden layers (Deep FFN, MLP, CNN).
    SOFTPLUS,   ///< For hidden layers (BNN, GAN, VAE).
    GELU,       ///< For hidden layers (Deep FFN, MLP, Transformer).
    HARD_SWISH, ///< For hidden layers (CNN, mobile models).
    SIGMOID,    ///< For output layer (binary classification).
    SOFTMAX,    ///< For output layer (multi-class classification).
    UNKNOWN = -1
} g_act_func_type_t;

/**
 * @brief Activation-function callback signature.
 *
 * Computes @c y and @c dy_dz for one neuron, in place, in the page buffers.
 * Implementations dispatch on the page's activation type; @p n_id must be a
 * valid neuron index within the page.
 *
 * @param[in] page  Page owning the @c z/@c y/@c dy_dz buffers.
 * @param[in] n_id  Neuron index within the page.
 */
typedef void (*g_act_func_alone_call_t)(struct g_page_t *page, int n_id);

/**
 * @brief Activation-function argument buffer view.
 */
typedef struct g_act_func_args_t {
    float *ptr; ///< Activation parameters (for example alpha); may be NULL.
    int    len; ///< Number of parameters in @c ptr.
} g_act_func_args_t;

// -----------------------------------------------------------------------------
// SECTION: public API

/**
 * @brief Map an activation type to its elementwise implementation callback.
 *
 * @param[in] af_type  Activation type to resolve.
 * @return The activation callback for @p af_type, or NULL for UNKNOWN /
 *         out-of-range activation types (no silent fallback).
 */
extern g_act_func_alone_call_t g_act_func_resolve(g_act_func_type_t af_type);

/**
 * @brief Apply an activation callback to a flat output buffer.
 *
 * Elementwise helper for modules that keep their own flat z/y/dy_dz buffers
 * (for example convolution layers) and want the same activation math as
 * neurons without building a g_neuron_t. A temporary page view is built
 * internally, so callers never touch g_page_t internals. Built-in callbacks use
 * the batch fast path; custom callbacks use the temporary page view.
 *
 * @param[in]     af_call  Resolved activation callback (non-NULL).
 * @param[in]     af_args  Activation arguments (LEAKY_RELU/ELU alpha).
 * @param[in]     z        Pre-activation buffer, @p n elements.
 * @param[in,out] y        Output buffer, @p n elements.
 * @param[in,out] dy_dz    Derivative buffer, @p n elements.
 * @param[in]     n        Number of elements (must be > 0).
 *
 * @note No-op if @p af_call is NULL or any buffer is NULL.
 */
extern void g_act_func_apply(g_act_func_alone_call_t af_call, g_act_func_args_t af_args, float *z, float *y, float *dy_dz, int n);

/**
 * @brief Apply a page's activation callback to @p n elements.
 *
 * Uses the built-in batch fast path for resolved activation callbacks and
 * falls back to the per-neuron loop for custom callbacks.
 *
 * @param[in,out] page  Page owning the @c z/@c y/@c dy_dz buffers.
 * @param[in]     n     Number of elements to process (must be > 0).
 *
 * @note No-op if @p page, @c page->af_call, or any buffer is NULL, or @p n <= 0.
 */
extern void g_act_func_apply_page(struct g_page_t *page, int n);

#endif // G_ACT_FUNC_H

// -----------------------------------------------------------------------------
// End of File
