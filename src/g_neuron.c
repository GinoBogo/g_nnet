/**
 * @file g_neuron.c
 *
 * @brief Single-neuron computation over a shared page: pre-activation,
 *        activation functions and their derivatives.
 *
 * @date December, 2024
 * @author Gino Francesco Bogo
 * @copyright Copyright (c) 2024 Gino Francesco Bogo. MIT License.
 * @version 1.0.0
 */

#include "g_neuron.h"

#include <assert.h> // assert
#include <stddef.h> // NULL

#include "g_act_func.h"

// -----------------------------------------------------------------------------
// SECTION: local helpers

/**
 * @brief Clear a neuron's data fields and safety flag.
 *
 * Function pointers are left untouched. Internal helper of g_neuron_vtable() and
 * Destroy.
 *
 * @param[in,out] self  Neuron to reset; must be non-NULL (asserted).
 */
static void _unsafe_reset(g_neuron_t *self) {
    assert(self != NULL);
    // variables
    self->page = NULL;
    self->n_id = -1;

    // intrinsic
    self->_is_safe = false;
}

/**
 * @brief Check the @c af_args requirements of a page's activation.
 *
 * LEAKY_RELU/ELU need a non-NULL pointer with len >= 1, PRELU needs len ==
 * y.len, and SOFTMAX needs len >= 2 (layer-owned scratch). Other activations
 * impose no requirement.
 *
 * @param[in] page  Page to check.
 * @return true if the requirements hold (or none apply); false otherwise.
 */
static bool _af_args_check(g_page_t *page) {
    bool rvalue = page != NULL;

    if (rvalue) {
        switch (page->af_type) {
            case LEAKY_RELU:
            case ELU: {
                rvalue = (page->af_args.ptr != NULL) && (page->af_args.len >= 1);
            } break;

            case PRELU: {
                rvalue = (page->af_args.ptr != NULL) && (page->af_args.len == page->y.len);
            } break;

            case SOFTMAX: {
                // [0] and [1] are layer-owned scratch (sum_exp, Z_max)
                rvalue = (page->af_args.ptr != NULL) && (page->af_args.len >= 2);
            } break;

            default: {
                rvalue = true;
            } break;
        }
    }

    return rvalue;
}

/**
 * @brief Validate that a page can host the neuron with index @p n_id.
 *
 * @param[in] page  Page to validate.
 * @param[in] n_id  Zero-based neuron index.
 * @return true if @p page is non-NULL, @p n_id is within the @c z, @c y and @c
 *         dy_dz lengths, and the @c x, @c w, @c z, @c y and @c dy_dz pointers
 *         are non-NULL; false otherwise.
 */
static bool _page_check(g_page_t *page, int n_id) {
    bool rvalue = page != NULL;

    if (rvalue) {
        // prevent out-of-bounds access to Z (and then W, Y and dY_dZ)
        rvalue = rvalue && (n_id >= 0);
        rvalue = rvalue && (page->z.len > n_id);
        rvalue = rvalue && (page->y.len > n_id);
        rvalue = rvalue && (page->dy_dz.len > n_id);
        rvalue = rvalue && (page->x.ptr != NULL);
        rvalue = rvalue && (page->w.ptr != NULL);
        rvalue = rvalue && (page->z.ptr != NULL);
        rvalue = rvalue && (page->y.ptr != NULL);
        rvalue = rvalue && (page->dy_dz.ptr != NULL);
    }

    return rvalue;
}

// -----------------------------------------------------------------------------
// SECTION: public API

static bool Create(struct g_neuron_t *self, g_page_t *page, int n_id) {
    bool rvalue = false;

    if (self != NULL) {
        rvalue = _page_check(page, n_id);

        // Resolve and validate BEFORE mutating the shared page, so a failed
        // Create never leaves a stale page->af_call behind.
        g_act_func_alone_call_t expected = NULL;

        if (rvalue) {
            expected = g_act_func_resolve(page->af_type);
            rvalue   = expected != NULL;
        }

        if (rvalue) {
            rvalue = _af_args_check(page);
        }

        if (rvalue && (page->af_call != NULL)) {
            rvalue = page->af_call == expected; // stale: af_type changed
        }

        if (rvalue && (page->af_call == NULL)) {
            page->af_call = expected;
        }

        self->_is_safe = rvalue;

        if (rvalue) {
            self->page = page; // "shallow copy"
            self->n_id = n_id;
        } else {
            self->Destroy(self);
        }
    }

    return rvalue;
}

/**
 * @brief Reset a neuron after use.
 *
 * Frees nothing: the neuron owns no allocation (its page buffers are
 * caller-owned). Equivalent to clearing the data fields.
 *
 * @param[in,out] self  Neuron to destroy. NULL is tolerated (no-op).
 */
static void Destroy(struct g_neuron_t *self) {
    if (self != NULL) {
        _unsafe_reset(self);
    }
}

/**
 * @brief Compute this neuron's pre-activation z = W.x + b.
 *
 * The bias is the last column of the neuron's weight row (@c W[j][fan_in]);
 * inputs are @c page->x[0..fan_in).
 *
 * @param[in,out] self  Neuron to evaluate.
 *
 * @note No-op if the neuron is unsafe, or if the page was mutated after Create
 *       such that its weight row or buffers are NULL.
 */
static void Step_Forward_Z(struct g_neuron_t *self) {
    if ((self != NULL) && self->_is_safe) {
        g_page_t *page = self->page;
        const int j    = self->n_id;  // j-th neuron
        const int N    = page->x.len; // number of inputs

        const f_matrix_t w = page->w;

        // Preserve f_matrix_row semantics, plus room for the bias at index N.
        if ((w.ptr == NULL) || (w.col <= 0) || (j < 0) || (j >= w.row) || (w.col <= N) || (page->x.ptr == NULL) || (page->z.ptr == NULL)) {
            return; // page mutated after Create: skip this neuron safely
        }

        float *restrict Xj = page->x.ptr;
        // DIRECT POINTER MATH: replaces f_matrix_row(&page->w, j)
        float *restrict Wj = w.ptr + (j * w.col);
        float *Z           = page->z.ptr;

        float acc = Wj[N]; // bias of j-th neuron
        for (int i = 0; i < N; ++i) {
            acc += Wj[i] * Xj[i]; // i-th input of j-th neuron
        }
        Z[j] = acc;
    }
}

/**
 * @brief Apply the activation for this neuron: compute y and dy/dz.
 *
 * Dispatches through @c page->af_call (set by Create).
 *
 * @param[in,out] self  Neuron to evaluate.
 *
 * @note No-op if the neuron is unsafe or @c page->af_call is NULL.
 */
static void Step_Forward_Y(struct g_neuron_t *self) {
    if ((self != NULL) && self->_is_safe) {
        g_page_t *page = self->page;
        const int j    = self->n_id; // j-th neuron

        if (page->af_call != NULL) {
            page->af_call(page, j);
        }
    }
}

/**
 * @brief Bind a neuron object's function pointers and reset its state.
 *
 * Must be called exactly once before Create/Destroy (or again after Destroy).
 * Clears @c page, sets @c n_id to -1 and @c _is_safe to false.
 *
 * @param[in,out] self  Neuron object to link. NULL is tolerated (no-op).
 */
void g_neuron_vtable(g_neuron_t *self) {
    if (self != NULL) {
        // variables & intrinsic
        _unsafe_reset(self);

        // functions
        self->Create         = Create;
        self->Destroy        = Destroy;
        self->Step_Forward_Z = Step_Forward_Z;
        self->Step_Forward_Y = Step_Forward_Y;
    }
}

// -----------------------------------------------------------------------------
// End of File
