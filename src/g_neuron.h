/**
 * @file g_neuron.h
 *
 * @brief Single-neuron computation over a shared page: pre-activation,
 *        activation functions and their derivatives.
 *
 * @date December, 2024
 * @author Gino Francesco Bogo
 * @copyright Copyright (c) 2024 Gino Francesco Bogo. MIT License.
 * @version 1.0.0
 */

#ifndef G_NEURON_H
#define G_NEURON_H

#include <stdbool.h> // bool

#include "g_page.h" // g_page_t

// -----------------------------------------------------------------------------
// SECTION: public types

/**
 * @brief Single-neuron view over a shared page.
 *
 * A neuron computes one output from its row of @c page->w and its bias
 * column, using the page's activation function.
 */
typedef struct g_neuron_t {
    // variables
    int       n_id; ///< Neuron index.
    g_page_t *page; ///< Shared page owning the neuron buffers.

    // functions
    /**
     * @brief Validate page for this neuron index and bind the shared page.
     */
    bool (*Create)(struct g_neuron_t *self, g_page_t *page, int n_id);

    /**
     * @brief Reset neuron state (frees nothing).
     */
    void (*Destroy)(struct g_neuron_t *self);

    /**
     * @brief Compute z = W.x + b for this neuron.
     */
    void (*Step_Forward_Z)(struct g_neuron_t *self);

    /**
     * @brief Apply the activation: compute y and dy/dz for this neuron.
     */
    void (*Step_Forward_Y)(struct g_neuron_t *self);

    // intrinsic
    bool _is_safe; ///< Neuron passed validation and Create.
} g_neuron_t;

/**
 * @brief Array of neurons (caller-owned storage).
 */
typedef struct g_neurons_t {
    g_neuron_t *ptr; ///< First neuron.
    int         len; ///< Number of neurons.
} g_neurons_t;

// -----------------------------------------------------------------------------
// SECTION: public API

/**
 * @brief Bind a neuron object's function pointers and reset its state.
 *
 * Must be called exactly once before Create/Destroy (or again after Destroy).
 * Clears @c page, sets @c n_id to -1 and @c _is_safe to false.
 *
 * @param[in,out] self  Neuron object to link. NULL is tolerated (no-op).
 */
extern void g_neuron_vtable(g_neuron_t *self);

#endif // G_NEURON_H

// -----------------------------------------------------------------------------
// End of File
