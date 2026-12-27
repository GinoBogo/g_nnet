/**
 * @file g_mlp.c
 *
 * @brief Multi-Layer Perceptron (MLP) over chained pages: creation,
 *        initialization and the per-sample training steps.
 *
 * @date December, 2024
 * @author Gino Francesco Bogo
 * @copyright Copyright (c) 2024 Gino Francesco Bogo. MIT License.
 * @version 1.0.0
 */

#include "g_mlp.h"

#include <assert.h> // assert
#include <limits.h> // INT_MAX
#include <math.h>   // isfinite
#include <stddef.h> // NULL
#include <stdint.h> // uintptr_t
#include <string.h> // memcpy
#include <time.h>   // time

#include "g_random.h" // g_random_seed

// -----------------------------------------------------------------------------
// SECTION: local helpers

/**
 * @brief Clear a network's data fields and safety flag.
 *
 * Function pointers are left untouched. Internal helper of g_mlp_vtable() and
 * Destroy.
 *
 * @param[in,out] self  Network to reset; must be non-NULL (asserted).
 */
static void _unsafe_reset(g_mlp_t *self) {
    assert(self != NULL);
    // variables
    self->pages                = NULL;
    self->layers.ptr           = NULL;
    self->layers.len           = 0;
    self->resources.layers     = NULL;
    self->resources.neurons    = NULL;
    self->resources.layers_len = 0;

    // intrinsic
    self->_is_safe  = false;
    self->_fwd_done = false;
    self->_err_done = false;
    self->_adj_done = false;
}

/**
 * @brief Check whether a network is at a sample boundary.
 *
 * @param[in] self  Network to test; may be NULL.
 * @return true if the network and every layer are safe, every layer's
 *         step-order flags are clear, and the network's own flags are clear.
 */
static bool _update_safe(const g_mlp_t *self) {
    bool rvalue = (self != NULL) && self->_is_safe &&                     //
                  (self->layers.ptr != NULL) && (self->layers.len > 0) && //
                  !self->_fwd_done && !self->_err_done && !self->_adj_done;

    for (int k = 0; rvalue && (k < self->layers.len); ++k) {
        const g_layer_t *layer = &self->layers.ptr[k];

        rvalue = layer->_is_safe && (layer->page != NULL) && //
                 !layer->_fwd_done && !layer->_err_done && !layer->_adj_done;
    }

    return rvalue;
}

/**
 * @brief Return the total number of weights in a network.
 *
 * @param[in] self  Network to inspect; may be NULL.
 * @return Sum of all layer @c w.row * w.col, or 0 if any layer is invalid or
 *         the total would overflow @c int.
 */
static int _weights_count(const g_mlp_t *self) {
    int  rvalue = 0;
    bool valid  = (self != NULL) && self->_is_safe && //
                  (self->layers.ptr != NULL) && (self->layers.len > 0);
    int  total  = 0;

    for (int k = 0; valid && (k < self->layers.len); ++k) {
        const g_layer_t *layer = &self->layers.ptr[k];

        if ((layer->page == NULL) || !layer->_is_safe || //
            (layer->page->w.ptr == NULL) ||              //
            (layer->page->w.row <= 0) || (layer->page->w.col <= 0)) {
            valid = false;
        } else {
            const int row = layer->page->w.row;
            const int col = layer->page->w.col;

            if (row > (INT_MAX / col)) {
                valid = false;
            } else {
                const int lcount = row * col;

                if (lcount > (INT_MAX - total)) {
                    valid = false;
                } else {
                    total += lcount;
                }
            }
        }
    }

    if (valid) {
        rvalue = total;
    }

    return rvalue;
}

/**
 * @brief Check that every value in a float buffer is finite.
 *
 * @param[in] src    Buffer to inspect.
 * @param[in] count  Number of floats in @p src (must be > 0).
 * @return true if @p src is non-NULL, @p count > 0 and all values are finite.
 */
static bool _all_finite(const float *src, int count) {
    bool rvalue = (src != NULL) && (count > 0);

    for (int i = 0; rvalue && (i < count); ++i) {
        rvalue = isfinite(src[i]);
    }

    return rvalue;
}

/**
 * @brief Return the byte length of a float buffer.
 *
 * @param[in] len Number of floats (may be zero).
 * @return @p len * sizeof(float), or 0 when @p len <= 0.
 */
static size_t _float_bytes(int len) {
    return (len > 0) ? ((size_t)len * sizeof(float)) : 0;
}

/**
 * @brief Return the byte length of a row-major float matrix.
 *
 * @param[in] row Number of rows (may be <= 0).
 * @param[in] col Number of columns (may be <= 0).
 * @return @c row * @c col * sizeof(float), or 0 when either is <= 0.
 */
static size_t _matrix_bytes(int row, int col) {
    return ((row > 0) && (col > 0)) ? ((size_t)row * (size_t)col * sizeof(float)) : 0;
}

/**
 * @brief Check whether two byte ranges overlap.
 *
 * @param[in] a     First range (may be NULL).
 * @param[in] a_len First range length in bytes.
 * @param[in] b     Second range (may be NULL).
 * @param[in] b_len Second range length in bytes.
 * @return true if both ranges are non-empty and their address ranges overlap.
 */
static bool _ranges_overlap(const void *a, size_t a_len, const void *b, size_t b_len) {
    bool rvalue = (a != NULL) && (b != NULL) && (a_len > 0) && (b_len > 0);

    if (rvalue) {
        const uintptr_t a0 = (uintptr_t)a;
        const uintptr_t a1 = a0 + a_len;
        const uintptr_t b0 = (uintptr_t)b;
        const uintptr_t b1 = b0 + b_len;

        rvalue = (a0 < b1) && (b0 < a1);
    }

    return rvalue;
}

/**
 * @brief Check whether a buffer range overlaps any page float buffer.
 *
 * @param[in] ptr     Buffer to test (may be NULL).
 * @param[in] n_bytes Buffer length in bytes (may be 0).
 * @param[in] page    Page whose buffers must not alias @p ptr.
 * @return true if @p ptr overlaps any non-NULL page buffer.
 */
static bool _page_bytes_overlap(const void *ptr, size_t n_bytes, const g_page_t *page) {
    bool rvalue = (ptr != NULL) && (n_bytes > 0);

    if (!rvalue) {
        return false;
    }

    rvalue = _ranges_overlap(ptr, n_bytes, page->x.ptr, _float_bytes(page->x.len)) ||                                    //
             _ranges_overlap(ptr, n_bytes, page->w.ptr, _matrix_bytes(page->w.row, page->w.col)) ||                      //
             _ranges_overlap(ptr, n_bytes, page->z.ptr, _float_bytes(page->z.len)) ||                                    //
             _ranges_overlap(ptr, n_bytes, page->y.ptr, _float_bytes(page->y.len)) ||                                    //
             _ranges_overlap(ptr, n_bytes, page->dy_dz.ptr, _float_bytes(page->dy_dz.len)) ||                            //
             _ranges_overlap(ptr, n_bytes, page->de_dy.ptr, _float_bytes(page->de_dy.len)) ||                            //
             _ranges_overlap(ptr, n_bytes, page->velocity.ptr, _matrix_bytes(page->velocity.row, page->velocity.col)) || //
             _ranges_overlap(ptr, n_bytes, page->af_args.ptr, _float_bytes(page->af_args.len));

    return rvalue;
}

/**
 * @brief Validate the caller-owned layer/neuron resources for a page array.
 *
 * Requires a positive layer count equal to pages->len, one neuron descriptor
 * per layer whose length matches that page's output width, and no overlap
 * between the layer/neuron arrays and any page buffer.
 *
 * @param[in] self  Network whose resources are validated.
 * @param[in] pages Page array to validate against.
 * @return true if and only if the resources are usable.
 */
static bool _resources_valid(const g_mlp_t *self, const g_pages_t *pages) {
    bool rvalue = (self != NULL) && (pages != NULL) && (pages->ptr != NULL) && (pages->len > 0);

    const g_mlp_resources_t *res = &self->resources;

    if (rvalue) {
        rvalue = (res->layers != NULL) && (res->neurons != NULL) && (res->layers_len == pages->len);
    }

    if (rvalue) {
        const size_t layer_bytes = (size_t)res->layers_len * sizeof(g_layer_t);

        for (int k = 0; k < res->layers_len; ++k) {
            const g_neurons_t *neurons = &res->neurons[k];
            const g_page_t    *page    = &pages->ptr[k];

            if (_page_bytes_overlap(res->layers, layer_bytes, page)) {
                rvalue = false;
                break;
            }

            if ((neurons == NULL) || (neurons->ptr == NULL) || (neurons->len != page->y.len)) {
                rvalue = false;
                break;
            }

            if (_page_bytes_overlap(neurons->ptr, (size_t)neurons->len * sizeof(g_neuron_t), page)) {
                rvalue = false;
                break;
            }
        }
    }

    return rvalue;
}

// -----------------------------------------------------------------------------
// SECTION: public API

/**
 * @brief Create one layer per page using caller-owned resources.
 *
 * Validates the page array (g_mlp.Check), the caller-owned resources
 * (layers/neurons/layers_len and no page overlap) and every page before
 * releasing any previous safe configuration (so an invalid re-Create leaves a
 * valid network intact). It then vtable's every layer, binds the caller-owned
 * neuron descriptors, creates each layer with index k for page k, and stores
 * the layer view. The layer array, neuron arrays and velocity are never
 * allocated or freed. On failure the layers bound so far are destroyed
 * (state reset only, no frees) and the network is left unsafe.
 *
 * @param[in,out] self  Bound network object (see g_mlp_vtable).
 * @param[in]     pages  Page array (at least 2 pages, chained).
 * @return true on success; false if @p self is NULL, validation or layer
 *         creation fails.
 */
static bool Create(struct g_mlp_t *self, g_pages_t *pages) {
    bool rvalue = self != NULL;

    if (rvalue) {
        rvalue = self->Check(self, pages);
    }

    if (rvalue) {
        rvalue = _resources_valid(self, pages);
    }

    // Validate every page through its layer's vtable before creating any layer.
    // Layers are linked first so their Check members are available; no state is
    // created yet, so a validation failure leaves the network untouched (matching
    // the pre-vtable behavior where g_layer.Check ran before any Create).
    if (rvalue) {
        const int  L      = pages->len;
        g_layer_t *layers = self->resources.layers;

        self->pages      = pages;
        self->layers.ptr = layers;
        self->layers.len = L;
        self->_is_safe   = false;

        for (int k = 0; k < L; ++k) {
            g_layer_vtable(&layers[k]);
        }

        for (int k = 0; rvalue && (k < L); ++k) {
            rvalue = layers[k].Check(&layers[k], &pages->ptr[k], k);
        }
    }

    if (rvalue && self->_is_safe) {
        self->Destroy(self); // re-Create: release previous layer state (no frees)
    }

    if (rvalue) {
        const int L = pages->len;

        for (int k = 0; k < L; ++k) {
            g_layer_t *layer = &self->layers.ptr[k];
            g_page_t  *page  = &pages->ptr[k];

            layer->neurons = self->resources.neurons[k];
            rvalue         = layer->Create(layer, page, k);

            if (!rvalue) {
                break; // exit loop if layer creation fails
            }
        }

        if (rvalue) {
            self->_is_safe = true;
        } else {
            self->Destroy(self);
        }
    }

    return rvalue;
}

/**
 * @brief Destroy all layers without freeing caller-owned buffers.
 *
 * Resets every layer's state (the caller-owned layer/neuron arrays and the
 * page velocity are untouched and remain owned by the caller) and clears the
 * network's pages/layers/resources views and safety flags. Safe on partially
 * created networks and idempotent after a successful Destroy.
 *
 * @param[in,out] self  Network to destroy. NULL is tolerated (no-op).
 */
static void Destroy(struct g_mlp_t *self) {
    if (self != NULL) {
        if ((self->layers.ptr != NULL) && (self->layers.len > 0)) {
            for (int k = 0; k < self->layers.len; ++k) {
                g_layer_t *layer = &self->layers.ptr[k];

                if (layer->Destroy != NULL) {
                    layer->Destroy(layer);
                }
            }
        }

        _unsafe_reset(self);
    }
}

/**
 * @brief Seed the global generator, then randomize every layer.
 *
 * Reproducible counterpart of Init_Weights: the same @p seed and layout always
 * produce the same weights.
 *
 * @param[in,out] self  Network to initialize.
 * @param[in]     bias  Bias value for every neuron.
 * @param[in]     seed  Seed for g_random_seed().
 *
 * @note No-op unless the network is safe. Seeding overwrites the process-wide
 *       generator state.
 */
static void Init_Weights_Seeded(struct g_mlp_t *self, float bias, uint32_t seed) {
    if ((self != NULL) && self->_is_safe) {
        g_random_seed(seed);

        const int L = self->layers.len;

        for (int k = 0; k < L; ++k) {
            g_layer_t *layer = &self->layers.ptr[k];

            layer->Init_Weights(layer, bias);
        }
    }
}

/**
 * @brief Randomize every layer, seeding the generator from time(NULL).
 *
 * Legacy convenience wrapper around Init_Weights_Seeded.
 *
 * @param[in,out] self  Network to initialize.
 * @param[in]     bias  Bias value for every neuron.
 *
 * @note Same-second calls produce identical weights; prefer Init_Weights_Seeded
 *       for reproducibility. No-op unless safe.
 */
static void Init_Weights(struct g_mlp_t *self, float bias) {
    // Legacy behavior: seed from wall-clock time. Prefer the seeded variant
    // for reproducibility (same-second calls here yield identical weights).
    Init_Weights_Seeded(self, bias, (uint32_t)time(NULL));
}

/**
 * @brief Copy all network weights into @p dst.
 *
 * Layout: layers 0 .. L-1 in order, each @c page->w row-major with the bias in
 * the last column of each row. Allowed mid-sample; requires a safe network.
 *
 * @param[in]  self   Safe network.
 * @param[out] dst    Destination buffer; must be non-NULL.
 * @param[in]  count  Destination length in floats; must equal the total
 *                    weight count.
 * @return true on success; false on invalid arguments, size mismatch or
 *         unsafe network.
 */
static bool Get_Weights(const g_mlp_t *self, float *dst, int count) {
    bool rvalue = (self != NULL) && (dst != NULL) && self->_is_safe && //
                  (self->layers.ptr != NULL) && (self->layers.len > 0);

    if (rvalue) {
        const int expected = _weights_count(self);

        rvalue = (expected > 0) && (count == expected);
    }

    if (rvalue) {
        int offset = 0;

        for (int k = 0; k < self->layers.len; ++k) {
            const g_layer_t *layer  = &self->layers.ptr[k];
            const int        lcount = layer->page->w.row * layer->page->w.col;

            memcpy(dst + offset, layer->page->w.ptr, (size_t)lcount * sizeof(float));
            offset += lcount;
        }
    }

    return rvalue;
}

/**
 * @brief Replace all network weights in place.
 *
 * Hot weight update: accepted only at a sample boundary. Validates the whole
 * source buffer (exact count, all finite values) before copying into the
 * layers in order. On success clears every layer's momentum velocity buffer.
 * On failure no weights are modified.
 *
 * @param[in,out] self   Network to update.
 * @param[in]     src    Source weights (same layout as Get_Weights).
 * @param[in]     count  Source length in floats; must equal the total weight
 *                       count.
 * @return true on success; false on invalid arguments, unsafe point, size
 *         mismatch or non-finite source values.
 */
static bool Set_Weights(g_mlp_t *self, const float *src, int count) {
    bool rvalue = _update_safe(self) && (src != NULL);

    if (rvalue) {
        const int expected = _weights_count(self);

        rvalue = (expected > 0) && (count == expected) && _all_finite(src, count);
    }

    if (rvalue) {
        int offset = 0;

        for (int k = 0; k < self->layers.len; ++k) {
            g_layer_t *layer  = &self->layers.ptr[k];
            const int  lcount = layer->page->w.row * layer->page->w.col;

            memcpy(layer->page->w.ptr, src + offset, (size_t)lcount * sizeof(float));
            offset += lcount;

            float *velocity = layer->page->velocity.ptr;

            if (velocity != NULL) {
                const int v_len = layer->page->velocity.row * layer->page->velocity.col;

                for (int i = 0; i < v_len; ++i) {
                    velocity[i] = 0.0f;
                }
            }
        }
    }

    return rvalue;
}

/**
 * @brief Copy one layer's weights into @p dst.
 *
 * @param[in]  self       Safe network.
 * @param[in]  layer_idx  Layer index in [0, layers.len).
 * @param[out] dst        Destination buffer; must be non-NULL.
 * @param[in]  count      Destination length in floats; must equal the layer's
 *                        w.row * w.col.
 * @return true on success; false on invalid arguments, index, size mismatch
 *         or unsafe network/layer.
 */
static bool Get_Layer_Weights(const g_mlp_t *self, int layer_idx, float *dst, int count) {
    bool rvalue = (self != NULL) && self->_is_safe &&               //
                  (self->layers.ptr != NULL) && (layer_idx >= 0) && //
                  (layer_idx < self->layers.len);

    if (rvalue) {
        g_layer_t *layer = &self->layers.ptr[layer_idx];

        rvalue = layer->Get_Weights(layer, dst, count);
    }

    return rvalue;
}

/**
 * @brief Replace one layer's weights in place.
 *
 * Hot weight update: accepted only when the whole network is at a sample
 * boundary. Validates size and finite values before copying; on success clears
 * only that layer's momentum velocity buffer.
 *
 * @param[in,out] self       Network to update.
 * @param[in]     layer_idx  Layer index in [0, layers.len).
 * @param[in]     src        Source weights for the layer.
 * @param[in]     count      Source length in floats; must equal the layer's
 *                           w.row * w.col.
 * @return true on success; false on invalid arguments, index, unsafe point,
 *         size mismatch or non-finite source values.
 */
static bool Set_Layer_Weights(g_mlp_t *self, int layer_idx, const float *src, int count) {
    bool rvalue = _update_safe(self) && (layer_idx >= 0) && //
                  (layer_idx < self->layers.len);

    if (rvalue) {
        g_layer_t *layer = &self->layers.ptr[layer_idx];

        rvalue = layer->Set_Weights(layer, src, count);
    }

    return rvalue;
}

/**
 * @brief Run the forward pass over all layers in order.
 *
 * Each layer's @c y is the next layer's @c x (aliased buffers), so inputs
 * propagate through the network with no copies.
 *
 * @param[in,out] self  Network to evaluate.
 *
 * @note No-op unless the network is safe.
 */
static void Step_Forward(struct g_mlp_t *self) {
    if ((self != NULL) && self->_is_safe) {
        const int L = self->layers.len;

        for (int k = 0; k < L; ++k) {
            g_layer_t *layer_k = &self->layers.ptr[k];

            layer_k->Step_Forward(layer_k);
        }

        self->_fwd_done = true;
        self->_err_done = false;
        self->_adj_done = false;
    }
}

/**
 * @brief Seed the output error gradient and propagate it backwards.
 *
 * LOSS_MSE seeds the last layer with de_dy[j] = 2*(y[j] - actual_outputs[j])
 * (no 1/output-width scaling; each output is treated independently).
 * LOSS_CROSS_ENTROPY seeds de_dy[j] = -actual_outputs[j] / y[j] (0 when
 * y[j] == 0) so that the layer softmax Jacobian yields the exact
 * dE/dz[j] = y[j]*sum(target) - target[j]. Cross-entropy requires a SOFTMAX
 * output layer; Step_Errors is a no-op otherwise.
 *
 * Marks the last layer _err_done, then calls Step_Errors pairwise from layer
 * L-2 down to layer 0.
 *
 * @param[in,out] self  Network to evaluate.
 * @param[in]     actual_outputs  Target vector; length must equal the last
 *                                layer's output width.
 *
 * @note No-op unless safe, Step_Forward has run, @p actual_outputs is non-NULL,
 *       and its length matches.
 */
static void Step_Errors(struct g_mlp_t *self, f_vector_t *actual_outputs) {
    if ((self != NULL) && self->_is_safe && self->_fwd_done) {
        if ((actual_outputs != NULL) && (actual_outputs->ptr != NULL)) {
            const int L = self->layers.len;

            if (L > 0) {
                g_layer_t *layer_L = &self->layers.ptr[L - 1];

                const int P = layer_L->page->y.len;

                if ((P == actual_outputs->len) && (layer_L->page->y.ptr != NULL) && (layer_L->page->de_dy.ptr != NULL)) {
                    if ((self->loss_type == LOSS_CROSS_ENTROPY) && (layer_L->page->af_type != SOFTMAX)) {
                        return; // cross-entropy requires a softmax output layer
                    }

                    float *Y_L     = layer_L->page->y.ptr;
                    float *dE_dy_L = layer_L->page->de_dy.ptr;

                    // MSE: each output is treated as independent from the
                    // others, so the error is not scaled by the output width.
                    // CE: seed dE/dy = -target / y; the layer softmax Jacobian
                    // then yields the exact dE/dz = y - target.

                    const float *restrict Y = Y_L;
                    const float *targ       = actual_outputs->ptr; // NOT restrict: caller buffer
                    float *restrict dE      = dE_dy_L;

                    if (self->loss_type == LOSS_CROSS_ENTROPY) {
                        for (int j = 0; j < P; ++j) {
                            dE[j] = (Y[j] > 0.0f) ? (-targ[j] / Y[j]) : 0.0f;
                        }
                    } else {
                        for (int j = 0; j < P; ++j) {
                            dE[j] = 2.0f * (Y[j] - targ[j]);
                        }
                    }

                    // Seed counts as the last layer's Step_Errors (it has no next)
                    layer_L->_err_done = true;

                    for (int k = L - 2; k >= 0; --k) {
                        g_layer_t *layer_k0 = &self->layers.ptr[k + 0];
                        g_layer_t *layer_k1 = &self->layers.ptr[k + 1];

                        layer_k0->Step_Errors(layer_k0, layer_k1);
                    }

                    self->_err_done = true;
                }
            }
        }
    }
}

/**
 * @brief Adjust every layer's learning rate (in layer order).
 *
 * Applies the lr_base * lr_multiplier schedule to layers with lr_base > 0,
 * preserving lr for layers with lr_base == 0, delegates to each layer's
 * Step_Adjust, then decays the multiplier for the next sample.
 *
 * @param[in,out] self  Network to adjust.
 *
 * @note No-op unless safe and Step_Errors has run. Layer Step_Adjust is itself
 *       a no-op for layers whose Step_Errors has not run.
 */
static void Step_Adjust(struct g_mlp_t *self) {
    if ((self != NULL) && self->_is_safe && self->_err_done) {
        const int L = self->layers.len;

        for (int k = 0; k < L; ++k) {
            g_layer_t *layer_k = &self->layers.ptr[k];

            // apply the schedule only when lr_base is configured
            if (layer_k->page->lr_base > 0.0f) {
                layer_k->page->lr = layer_k->page->lr_base * self->lr_multiplier;
            }

            layer_k->Step_Adjust(layer_k);
        }

        // decay the multiplier for the next sample
        self->lr_multiplier *= self->lr_decay;
        self->samples_trained++;

        self->_adj_done = true;
    }
}

/**
 * @brief Apply every layer's SGD update (in reverse layer order).
 *
 * @param[in,out] self  Network to update.
 *
 * @note No-op unless safe and Step_Adjust has run. Delegates to each layer's
 *       Step_Backward, which is itself a no-op unless that layer's Step_Adjust
 *       has run. Clears the network step-order flags on completion.
 */
static void Step_Backward(struct g_mlp_t *self) {
    if ((self != NULL) && self->_is_safe && self->_adj_done) {
        const int L = self->layers.len;

        for (int k = L - 1; k >= 0; --k) {
            g_layer_t *layer_k = &self->layers.ptr[k];

            layer_k->Step_Backward(layer_k);
        }

        self->_fwd_done = false;
        self->_err_done = false;
        self->_adj_done = false;
    }
}

/**
 * @brief Validate a page array before network creation.
 *
 * Requires at least two pages (@c len > 1), consecutive chaining (@c y[k].ptr
 * == x[k+1].ptr with equal lengths), and no other cross-page buffer sharing:
 * the chained @c y/@c x pair is the sole permitted alias between distinct pages.
 * @c dy_dz, @c de_dy, @c velocity and @c af_args are included in the scan, so
 * caller-owned scratch/velocity buffers must not be shared across pages.
 *
 * @param[in] self   Network object (bound via g_mlp_vtable).
 * @param[in] pages  Page array to validate.
 * @return true if and only if all conditions hold. Per-page invariants are
 *         checked separately during creation (g_layer.Check).
 */
static bool Check(const struct g_mlp_t *self, const g_pages_t *pages) {
    (void)self;
    bool rvalue = pages != NULL;

    if (rvalue) {
        rvalue = rvalue && (pages->ptr != NULL);
        rvalue = rvalue && (pages->len > 1); // at least 2 layers
    }

    if (rvalue) {
        const int L = pages->len;

        // Consecutive pages must be chained: y[k] is x[k+1] (same buffer)
        for (int k = 0; k < L - 1; ++k) {
            rvalue = rvalue && (pages->ptr[k].y.ptr == pages->ptr[k + 1].x.ptr);
            rvalue = rvalue && (pages->ptr[k].y.len == pages->ptr[k + 1].x.len);
        }
    }

    if (rvalue) {
        // No other buffer sharing between pages is allowed: field indices
        // 0=x, 1=z, 2=y, 3=w, 4=dy_dz, 5=de_dy, 6=velocity, 7=af_args.
        // The single exception is y[k0] == x[k1] for consecutive pages
        // (k1 == k0 + 1), checked above. Caller-owned velocity/scratch buffers
        // must not be shared across pages either.
        const int L = pages->len;

        for (int k0 = 0; rvalue && (k0 < L - 1); ++k0) {
            for (int k1 = k0 + 1; rvalue && (k1 < L); ++k1) {
                g_page_t *a = &pages->ptr[k0];
                g_page_t *b = &pages->ptr[k1];

                // field order: 0=x, 1=z, 2=y, 3=w, 4=dy_dz, 5=de_dy, 6=velocity, 7=af_args
                const void *ptr0[8] = {a->x.ptr, a->z.ptr, a->y.ptr, a->w.ptr, a->dy_dz.ptr, a->de_dy.ptr, a->velocity.ptr, a->af_args.ptr};
                const void *ptr1[8] = {b->x.ptr, b->z.ptr, b->y.ptr, b->w.ptr, b->dy_dz.ptr, b->de_dy.ptr, b->velocity.ptr, b->af_args.ptr};
                const size_t len0[8] = {_float_bytes(a->x.len),                          //
                                        _float_bytes(a->z.len),                          //
                                        _float_bytes(a->y.len),                          //
                                        _matrix_bytes(a->w.row, a->w.col),               //
                                        _float_bytes(a->dy_dz.len),                      //
                                        _float_bytes(a->de_dy.len),                      //
                                        _matrix_bytes(a->velocity.row, a->velocity.col), //
                                        _float_bytes(a->af_args.len)};
                const size_t len1[8] = {_float_bytes(b->x.len),                          //
                                        _float_bytes(b->z.len),                          //
                                        _float_bytes(b->y.len),                          //
                                        _matrix_bytes(b->w.row, b->w.col),               //
                                        _float_bytes(b->dy_dz.len),                      //
                                        _float_bytes(b->de_dy.len),                      //
                                        _matrix_bytes(b->velocity.row, b->velocity.col), //
                                        _float_bytes(b->af_args.len)};

                for (int f = 0; rvalue && (f < 8); ++f) {
                    for (int g = 0; rvalue && (g < 8); ++g) {
                        const bool intended = (f == 2) && (g == 0) && (k1 == k0 + 1);

                        // NULL/empty buffers cannot overlap; offset overlaps count.
                        if (!intended && _ranges_overlap(ptr0[f], len0[f], ptr1[g], len1[g])) {
                            rvalue = false;
                        }
                    }
                }
            }
        }
    }

    return rvalue;
}

/**
 * @brief Bind a network object's function pointers and reset its state.
 *
 * Must be called exactly once before Create/Destroy (or again after Destroy);
 * re-binding a live network is unsupported. Clears @c pages, empties @c layers
 * and clears @c _is_safe.
 *
 * @param[in,out] self  Network object to link. NULL is tolerated (no-op).
 */
void g_mlp_vtable(g_mlp_t *self) {
    if (self != NULL) {
        // variables & intrinsic
        _unsafe_reset(self);

        // functions
        self->Create              = Create;
        self->Destroy             = Destroy;
        self->Init_Weights        = Init_Weights;
        self->Init_Weights_Seeded = Init_Weights_Seeded;
        self->Get_Weights         = Get_Weights;
        self->Set_Weights         = Set_Weights;
        self->Get_Layer_Weights   = Get_Layer_Weights;
        self->Set_Layer_Weights   = Set_Layer_Weights;
        self->Step_Forward        = Step_Forward;
        self->Step_Errors         = Step_Errors;
        self->Step_Adjust         = Step_Adjust;
        self->Step_Backward       = Step_Backward;
        self->Check               = Check;

        // loss / scheduling
        self->loss_type       = LOSS_MSE;
        self->lr_decay        = 1.0f;
        self->lr_multiplier   = 1.0f;
        self->samples_trained = 0;
    }
}

// -----------------------------------------------------------------------------
// End of File
