/**
 * @file g_page.h
 *
 * @brief Per-layer pages and page-level data: activation types and settings.
 *        The float vector/matrix/tensor containers live in g_container.h.
 *
 * @date April, 2025
 * @author Gino Francesco Bogo
 * @copyright Copyright (c) 2025 Gino Francesco Bogo. MIT License.
 * @version 1.0.0
 */

#ifndef G_PAGE_H
#define G_PAGE_H

#include "g_act_func.h"  // g_act_func_type_t, g_act_func_alone_call_t, g_act_func_args_t
#include "g_container.h" // f_vector_t, f_matrix_t, f_tensor_t

// -----------------------------------------------------------------------------
// SECTION: public types

/**
 * @brief Loss function identifier selected on a network.
 */
typedef enum g_loss_type_t {
    LOSS_MSE,          ///< Mean squared error (current default).
    LOSS_CROSS_ENTROPY ///< Cross-entropy; pairs with SOFTMAX output.
} g_loss_type_t;

struct g_page_t; // forward declaration

/**
 * @brief Per-layer page holding the neuron buffers and training state.
 *
 * Buffers are caller-owned views; the page does not allocate or free them.
 * For SOFTMAX pages, @c af_args is layer-owned scratch with @c len >= 2.
 */
typedef struct g_page_t {
    int l_id; ///< Layer index.
    // forward propagation
    f_vector_t x; ///< X[neuron].
    f_matrix_t w; ///< W[layer][neuron].
    f_vector_t z; ///< Z[layer] pre-activation.
    f_vector_t y; ///< Y[layer] activation output.

    // backward propagation
    f_vector_t dy_dz; ///< dY/dZ[layer].
    f_vector_t de_dy; ///< dE/dY[layer].
    float      lr;    ///< Learning rate (adjusted per layer by Step_Adjust).
    float      mse;   ///< Mean squared gradient de_dy (lr heuristic, not loss).

    // momentum / scheduling
    f_matrix_t velocity; ///< Caller-owned momentum buffer, same shape as w; required when momentum > 0, zeroed by Create (may be NULL for
                         ///< momentum 0 / plain SGD).
    float      momentum; ///< Momentum coefficient in [0, 1).
    float      lr_base;  ///< Base learning rate for scheduling; 0 disables the schedule.

    // activation function
    g_act_func_type_t af_type; ///< Activation function identifier.
    g_act_func_alone_call_t af_call; ///< Resolved activation callback.
    g_act_func_args_t af_args; ///< Activation arguments.
} g_page_t;

/**
 * @brief Array of pages.
 */
typedef struct g_pages_t {
    g_page_t *ptr; ///< First page.
    int       len; ///< Number of pages.
} g_pages_t;

// -----------------------------------------------------------------------------
// SECTION: public API

/**
 * @brief Reset a page to its empty/invalid state.
 *
 * Sets every buffer pointer to NULL and every length to 0, @c l_id to -1, @c lr
 * and @c mse to 0.0f, and the activation to UNKNOWN with no callback.
 * Caller-owned buffers are neither freed nor zeroed; only the page's view of
 * them is cleared.
 *
 * @param[in,out] page  Page to reset. NULL is tolerated (no-op).
 */
extern void g_page_reset(g_page_t *page);

#endif // G_PAGE_H

// -----------------------------------------------------------------------------
// End of File
