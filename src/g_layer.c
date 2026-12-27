/**
 * @file g_layer.c
 *
 * @brief A layer of neurons bound to one page: weight initialization and
 *        forward/backward training steps.
 *
 * @date December, 2024
 * @author Gino Francesco Bogo
 * @copyright Copyright (c) 2024 Gino Francesco Bogo. MIT License.
 * @version 1.0.0
 */

#include "g_layer.h"

#include <assert.h> // assert
#include <limits.h> // INT_MAX
#include <math.h>   // expf, fmaxf, fminf, sqrtf
#include <stddef.h> // NULL
#include <stdint.h> // uintptr_t
#include <string.h> // memcpy

#include "g_random.h" // g_random_range

// -----------------------------------------------------------------------------
// SECTION: local helpers

/**
 * @brief Clear a layer's data fields, safety flag and step-order flags.
 *
 * Function pointers are left untouched. Internal helper of g_layer_vtable() and
 * Destroy.
 *
 * @param[in,out] self  Layer to reset; must be non-NULL (asserted).
 */
static void _unsafe_reset(g_layer_t *self) {
    assert(self != NULL);
    // variables
    self->page        = NULL;
    self->l_id        = -1;
    self->neurons.ptr = NULL;
    self->neurons.len = 0;

    // intrinsic
    self->_is_safe  = false;
    self->_fwd_done = false;
    self->_err_done = false;
    self->_adj_done = false;
}

/**
 * @brief Fill one weight row with He-uniform samples.
 *
 * Samples are uniform in [-sqrt(6/fan_in), +sqrt(6/fan_in)] and the last
 * element (bias) is set to @p bias.
 *
 * @param[out] weights  Weight row with room for fan_in + 1 floats.
 * @param[in]  fan_in  Number of inputs per neuron (must be > 0).
 * @param[in]  bias  Bias value written to weights[fan_in].
 */
static void _he_uniform_init(float *weights, int fan_in, float bias) {
    const float std_dev = sqrtf(6.0f / fan_in);

    for (int i = 0; i < fan_in; ++i) {
        weights[i] = g_random_range(-std_dev, std_dev);
    }

    weights[fan_in] = bias;
}

/**
 * @brief Fill one weight row with Xavier/Glorot-uniform samples.
 *
 * Samples are uniform in [-sqrt(6/(fan_in+fan_out)), +sqrt(6/(fan_in+fan_out))]
 * and the last element (bias) is set to @p bias.
 *
 * @param[out] weights  Weight row with room for fan_in + 1 floats.
 * @param[in]  fan_in  Number of inputs per neuron.
 * @param[in]  fan_out  Number of neurons in the layer.
 * @param[in]  bias  Bias value written to weights[fan_in].
 */
static void _xavier_uniform_init(float *weights, int fan_in, int fan_out, float bias) {
    const float std_dev = sqrtf(6.0f / (fan_in + fan_out));

    for (int i = 0; i < fan_in; ++i) {
        weights[i] = g_random_range(-std_dev, std_dev);
    }

    weights[fan_in] = bias;
}

/**
 * @brief Check whether a layer is at a sample boundary.
 *
 * @param[in] self  Layer to test; may be NULL.
 * @return true if the layer is safe and all step-order flags are clear.
 */
static bool _update_safe(const g_layer_t *self) {
    bool rvalue = (self != NULL) && self->_is_safe && (self->page != NULL);

    if (rvalue) {
        rvalue = !self->_fwd_done && !self->_err_done && !self->_adj_done;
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
 * @brief Check whether a neuron array overlaps any page float buffer.
 *
 * The old implementation allocated the neuron array separately from the page
 * buffers; caller-owned storage must preserve that separation so the layer
 * cannot accidentally overwrite its neurons through a page view (or vice
 * versa).
 *
 * @param[in] neurons  Caller-owned neuron array view.
 * @param[in] page     Page whose buffers must not alias @p neurons.
 * @return true if @p neurons overlaps any non-NULL page buffer.
 */
static bool _neurons_overlap_page(const g_neurons_t *neurons, const g_page_t *page) {
    bool rvalue = (neurons != NULL) && (neurons->ptr != NULL) && (neurons->len > 0);

    if (!rvalue) {
        return false;
    }

    const size_t n_bytes = (size_t)neurons->len * sizeof(g_neuron_t);

    // clang-format off
    rvalue = _ranges_overlap(neurons->ptr, n_bytes, page->x.ptr       , _float_bytes(page->x.len))                              || //
             _ranges_overlap(neurons->ptr, n_bytes, page->w.ptr       , _matrix_bytes(page->w.row , page->w.col))               || //
             _ranges_overlap(neurons->ptr, n_bytes, page->z.ptr       , _float_bytes(page->z.len))                              || //
             _ranges_overlap(neurons->ptr, n_bytes, page->y.ptr       , _float_bytes(page->y.len))                              || //
             _ranges_overlap(neurons->ptr, n_bytes, page->dy_dz.ptr   , _float_bytes(page->dy_dz.len))                          || //
             _ranges_overlap(neurons->ptr, n_bytes, page->de_dy.ptr   , _float_bytes(page->de_dy.len))                          || //
             _ranges_overlap(neurons->ptr, n_bytes, page->velocity.ptr, _matrix_bytes(page->velocity.row , page->velocity.col)) || //
             _ranges_overlap(neurons->ptr, n_bytes, page->af_args.ptr , _float_bytes(page->af_args.len));
    // clang-format on

    return rvalue;
}

/**
 * @brief Check that no two page buffer byte ranges overlap.
 *
 * The page shapes must already be validated (positive lengths) so every byte
 * length is well-defined. NULL optional buffers are ignored.
 *
 * @param[in] page  Page whose buffers are validated.
 * @return true if every pair of non-empty page buffer ranges is disjoint.
 */
static bool _page_buffers_disjoint(const g_page_t *page) {
    // 0=x, 1=z, 2=y, 3=w, 4=dy_dz, 5=de_dy, 6=velocity, 7=af_args
    const void *ptr[8] = {
        page->x.ptr, page->z.ptr, page->y.ptr, page->w.ptr, page->dy_dz.ptr, page->de_dy.ptr, page->velocity.ptr, page->af_args.ptr};
    const size_t len[8] = {_float_bytes(page->x.len),                             //
                           _float_bytes(page->z.len),                             //
                           _float_bytes(page->y.len),                             //
                           _matrix_bytes(page->w.row, page->w.col),               //
                           _float_bytes(page->dy_dz.len),                         //
                           _float_bytes(page->de_dy.len),                         //
                           _matrix_bytes(page->velocity.row, page->velocity.col), //
                           _float_bytes(page->af_args.len)};

    bool rvalue = true;

    for (int i = 0; rvalue && (i < 8); ++i) {
        for (int j = i + 1; rvalue && (j < 8); ++j) {
            if (_ranges_overlap(ptr[i], len[i], ptr[j], len[j])) {
                rvalue = false;
            }
        }
    }

    return rvalue;
}

/**
 * @brief Destroy the neurons in @p self's caller-owned array.
 *
 * Does not free the array or the neuron memory; it only resets each neuron's
 * internal state. The caller remains the owner of the array. Safe to call
 * after every neuron was bound with g_neuron_vtable().
 *
 * @param[in,out] self Layer whose neurons should be reset.
 */
static void _destroy_neurons(g_layer_t *self) {
    if ((self == NULL) || (self->neurons.ptr == NULL)) {
        return;
    }

    for (int j = 0; j < self->neurons.len; ++j) {
        g_neuron_t *neuron = &self->neurons.ptr[j];

        if (neuron->Destroy != NULL) {
            neuron->Destroy(neuron);
        }
    }
}

// -----------------------------------------------------------------------------
// SECTION: public API

/**
 * @brief Create the neurons of @p page's layer and bind the layer to it.
 *
 * Validates the page (g_layer.Check) and the caller-owned neuron array
 * (@c self->neurons: non-NULL, one neuron per @c page->y.len, no overlap with
 * any page buffer), then links every neuron before creating any (so Destroy is
 * safe on partial failure), creates each neuron and stores the page/velocity
 * state. The neuron array and @c page->velocity are caller-owned: this function
 * never allocates or frees them and zeroes a present velocity buffer (matching
 * the old zeroed allocation).
 *
 * Re-Create on a safe standalone layer is unsupported; call Destroy first.
 * A failed Create destroys the partially linked neurons and leaves the layer
 * unsafe but keeps the caller-owned neuron array bound for a retry.
 *
 * @param[in,out] self  Bound layer object (see g_layer_vtable).
 * @param[in]     page  Page to bind to; @c page->l_id must equal @p l_id.
 * @param[in]     l_id  Layer index.
 * @return true on success; false if @p self is NULL, validation or neuron
 *         creation fails (or @p self is already safe).
 */
static bool Create(struct g_layer_t *self, g_page_t *page, int l_id) {
    bool rvalue = self != NULL;

    if (rvalue) {
        // Re-Create on a safe standalone layer is unsupported: the caller must
        // Destroy first so the caller-owned neuron array is explicitly released.
        rvalue = !self->_is_safe;
    }

    if (rvalue) {
        rvalue = self->Check(self, page, l_id);
    }

    if (rvalue) {
        rvalue = (self->neurons.ptr != NULL) &&        //
                 (self->neurons.len == page->y.len) && //
                 !_neurons_overlap_page(&self->neurons, page);
    }

    if (rvalue) {
        const int P = page->y.len;

        // Set page before creating so a partial failure can still destroy the
        // neurons that were linked (the caller array itself is never freed).
        self->page = page;
        self->l_id = l_id;

        // Link every neuron first, so Destroy is safe on any failure below.
        for (int j = 0; j < P; ++j) {
            g_neuron_vtable(&self->neurons.ptr[j]);
        }

        for (int j = 0; j < P; ++j) {
            g_neuron_t *neuron = &self->neurons.ptr[j];

            rvalue = neuron->Create(neuron, page, j);

            if (!rvalue) {
                break; // exit loop if neuron creation fails
            }
        }

        if (rvalue) {
            self->_is_safe = true;

            // Zero the caller-owned momentum buffer (matches the old calloc).
            if (page->velocity.ptr != NULL) {
                const int v_len = page->velocity.row * page->velocity.col;

                for (int v = 0; v < v_len; ++v) {
                    page->velocity.ptr[v] = 0.0f;
                }
            }
        } else {
            _destroy_neurons(self);
            self->page      = NULL;
            self->l_id      = -1;
            self->_is_safe  = false;
            self->_fwd_done = false;
            self->_err_done = false;
            self->_adj_done = false;
        }
    }

    return rvalue;
}

/**
 * @brief Destroy a layer's neurons without freeing the caller-owned array.
 *
 * Resets every neuron in @c self->neurons (if the layer was linked) and clears
 * the layer's page/neuron-view/safety state. The neuron array and
 * @c page->velocity are caller-owned and are never freed or cleared here; the
 * caller owns their lifetime. Safe on partially created layers (all neurons
 * were bound before creation) and idempotent after a successful Destroy.
 *
 * @param[in,out] self  Layer to destroy. NULL is tolerated (no-op).
 */
static void Destroy(struct g_layer_t *self) {
    if (self != NULL) {
        if (self->page != NULL) {
            _destroy_neurons(self);
        }

        _unsafe_reset(self);
    }
}

/**
 * @brief Randomize all weight rows of this layer.
 *
 * He-uniform init for RELU/LEAKY_RELU/PRELU/SWISH/ELU/GELU/HARD_SWISH,
 * Xavier-uniform for LINEAR/TANH/SOFTPLUS/SIGMOID/SOFTMAX (defensive Xavier
 * for any other type, unreachable after Create validation). Each row's last
 * element (bias) is set to @p bias. Samples come from the global generator;
 * see g_mlp Init_Weights_Seeded for reproducible seeding.
 *
 * @param[in,out] self  Layer to initialize.
 * @param[in]     bias  Bias value for every neuron.
 *
 * @note No-op unless the layer is safe. Rows that resolve to NULL (page mutated
 *       after Create) are skipped.
 */
static void Init_Weights(struct g_layer_t *self, float bias) {
    if ((self != NULL) && self->_is_safe) {
        const int fan_in  = self->page->x.len;
        const int fan_out = self->page->y.len;

        const g_act_func_type_t af_type = self->page->af_type;

        switch (af_type) {
            case RELU:
            case LEAKY_RELU:
            case PRELU:
            case SWISH:
            case ELU:
            case GELU:
            case HARD_SWISH: {
                for (int j = 0; j < fan_out; ++j) {
                    float *Wj = f_matrix_row(&self->page->w, j);

                    if (Wj != NULL) {
                        _he_uniform_init(Wj, fan_in, bias);
                    }
                }
            } break;

            case LINEAR:
            case TANH:
            case SOFTPLUS:
            case SIGMOID:
            case SOFTMAX: {
                for (int j = 0; j < fan_out; ++j) {
                    float *Wj = f_matrix_row(&self->page->w, j);

                    if (Wj != NULL) {
                        _xavier_uniform_init(Wj, fan_in, fan_out, bias);
                    }
                }
            } break;

            default: {
                // Unreachable after Create validation (unknown af_type is
                // rejected); Xavier is the safe defensive fallback.
                for (int j = 0; j < fan_out; ++j) {
                    float *Wj = f_matrix_row(&self->page->w, j);

                    if (Wj != NULL) {
                        _xavier_uniform_init(Wj, fan_in, fan_out, bias);
                    }
                }
            } break;
        }

        // zero momentum buffer after re-initializing weights
        if (self->page->velocity.ptr != NULL) {
            const int v_len = self->page->velocity.row * self->page->velocity.col;
            for (int v = 0; v < v_len; ++v) {
                self->page->velocity.ptr[v] = 0.0f;
            }
        }
    }
}

/**
 * @brief Copy this layer's weights into @p dst.
 *
 * Copies @c page->w row-major, with the bias in the last column of each row.
 * Allowed mid-sample; requires a safe layer with a valid weight buffer.
 *
 * @param[in]  self   Safe layer.
 * @param[out] dst    Destination buffer; must be non-NULL.
 * @param[in]  count  Destination length in floats; must equal w.row * w.col.
 * @return true on success; false on invalid arguments, size mismatch or
 *         unsafe layer.
 */
static bool Get_Weights(const g_layer_t *self, float *dst, int count) {
    bool rvalue = (self != NULL) && (dst != NULL) && self->_is_safe && //
                  (self->page != NULL) && (self->page->w.ptr != NULL);

    if (rvalue) {
        const int expected = self->page->w.row * self->page->w.col;

        rvalue = (expected > 0) && (count == expected);

        if (rvalue) {
            memcpy(dst, self->page->w.ptr, (size_t)expected * sizeof(float));
        }
    }

    return rvalue;
}

/**
 * @brief Replace this layer's weights in place.
 *
 * Hot weight update: accepted only at a sample boundary (all step-order flags
 * clear). Validates @p src (non-NULL, exact count, all finite values) before
 * copying into @c page->w. On success clears the momentum velocity buffer.
 * On failure no weights are modified.
 *
 * @param[in,out] self   Layer to update.
 * @param[in]     src    Source weights (same layout as Get_Weights).
 * @param[in]     count  Source length in floats; must equal w.row * w.col.
 * @return true on success; false on invalid arguments, unsafe point, size
 *         mismatch or non-finite source values.
 */
static bool Set_Weights(g_layer_t *self, const float *src, int count) {
    bool rvalue = _update_safe(self) && (src != NULL);

    if (rvalue) {
        const int expected = self->page->w.row * self->page->w.col;

        rvalue = (expected > 0) && (count == expected) && _all_finite(src, count);
    }

    if (rvalue) {
        const int expected = self->page->w.row * self->page->w.col;

        memcpy(self->page->w.ptr, src, (size_t)expected * sizeof(float));

        float *velocity = self->page->velocity.ptr;

        if (velocity != NULL) {
            const int v_len = self->page->velocity.row * self->page->velocity.col;

            for (int i = 0; i < v_len; ++i) {
                velocity[i] = 0.0f;
            }
        }
    }

    return rvalue;
}

/**
 * @brief Run this layer's forward pass (all Z, then all Y).
 *
 * For SOFTMAX pages the scratch values sum-exp (@c af_args.ptr[0]) and max-z
 * (@c af_args.ptr[1]) are computed between the Z and Y phases. On completion
 * sets @c _fwd_done and clears @c _err_done/@c _adj_done.
 *
 * @param[in,out] self  Layer to evaluate.
 *
 * @note No-op unless safe; also no-op for empty layers, NULL z/y buffers, or a
 *       SOFTMAX page whose scratch is missing/short. Always resets the
 *       step-order state for a new sample.
 */
static void Step_Forward(struct g_layer_t *self) {
    if ((self != NULL) && self->_is_safe) {
        const int P = self->neurons.len;

        if ((P <= 0) || (self->page->z.ptr == NULL) || (self->page->y.ptr == NULL)) {
            return;
        }

        if (self->page->af_type == SOFTMAX) {
            // Scratch contract ([0]=sum_exp, [1]=Z_max); re-check in case the
            // page was mutated after Create (Create already validates this).
            if ((self->page->af_args.ptr == NULL) || (self->page->af_args.len < 2)) {
                return;
            }
        }

        g_neuron_t *neuron = self->neurons.ptr;

        for (int j = 0; j < P; ++j) {
            neuron[j].Step_Forward_Z(&neuron[j]);
        }

        if (self->page->af_type == SOFTMAX) {
            const float *Z = self->page->z.ptr;

            float Z_max = Z[0];
            for (int j = 1; j < P; ++j) {
                Z_max = (Z[j] > Z_max) ? Z[j] : Z_max;
            }

            float sum_exp = expf(Z[0] - Z_max);
            for (int j = 1; j < P; ++j) {
                sum_exp += expf(Z[j] - Z_max);
            }

            self->page->af_args.ptr[0] = sum_exp;
            self->page->af_args.ptr[1] = Z_max;
            // Keep the caller's len: only ptr[0]/ptr[1] are layer scratch.
        }

        g_act_func_apply_page(self->page, P);

        self->_fwd_done = true;
        self->_err_done = false;
        self->_adj_done = false;
    }
}

/**
 * @brief Propagate dE/dy from @p next back into this layer.
 *
 * Computes dE/dy_self[j] = sum_i dE/dz_next[i] * W_next[i][j], where
 * dE/dz_next[i] = de_dy_next[i] * dy_dz_next[i] for elementwise activations.
 * For a SOFTMAX next layer the exact Jacobian-vector product dE/dz[j] =
 * y[j]*(de_dy[j] - sum_k de_dy[k]*y[k]) is used instead. Sets @c _err_done on
 * success.
 *
 * @param[in,out] self  Layer receiving the propagated error.
 * @param[in]     next  Successor layer; must differ from @p self.
 *
 * @note No-op unless both layers are safe and forwarded (@c _fwd_done), or
 *       their error buffers are NULL. Weight rows resolving to NULL contribute 0.
 * @note @c self->page and @c next->page buffers must be mutually disjoint (as
 *       g_mlp.Check guarantees); the restrict-qualified locals below rely on it.
 */
static void Step_Errors(struct g_layer_t *self, struct g_layer_t *next) {
    if ((self != NULL) && self->_is_safe) {
        if ((self != next) && (next != NULL) && next->_is_safe && self->_fwd_done && next->_fwd_done) {
            const int P0 = self->page->de_dy.len;
            const int P1 = next->page->de_dy.len;

            float *dE_dy_k0 = self->page->de_dy.ptr;
            float *dE_dy_k1 = next->page->de_dy.ptr;
            float *dy_dz_k1 = next->page->dy_dz.ptr;

            if ((dE_dy_k0 == NULL) || (dE_dy_k1 == NULL) || (dy_dz_k1 == NULL)) {
                return;
            }

            const bool is_softmax = next->page->af_type == SOFTMAX;

            // Exact softmax Jacobian-vector product needs sum_i(dE/dy_i * y_i);
            // the scalar dy_dz only stores the diagonal term y*(1-y).
            float softmax_sum = 0.0f;

            if (is_softmax) {
                if (next->page->y.ptr == NULL) {
                    return;
                }

                for (int i = 0; i < P1; ++i) {
                    softmax_sum += dE_dy_k1[i] * next->page->y.ptr[i];
                }
            }

            // Optimization: i-outer / j-inner AXPY over contiguous weight rows
            // (direct row pointers and restrict enable inner-loop vectorization).
            const int    w_col  = next->page->w.col;
            const int    w_row  = next->page->w.row;
            const float *w_base = next->page->w.ptr;

            float *restrict out       = dE_dy_k0;
            const float *restrict de1 = dE_dy_k1;
            const float *restrict dz1 = dy_dz_k1;
            const float *restrict y1  = next->page->y.ptr;

            // Equivalent to storing +0.0f for each element; guard P0 > 0 so a
            // mutated/negative length cannot wrap size_t.
            if (P0 > 0) {
                memset(out, 0, (size_t)P0 * sizeof(float));
            }

            // Preserve f_matrix_row semantics: NULL ptr / non-positive col ->
            // no rows; out-of-range rows are skipped.
            const int rows = ((w_base != NULL) && (w_col > 0) && (w_row > 0)) ? ((w_row < P1) ? w_row : P1) : 0;

            for (int i = 0; i < rows; ++i) {
                // DIRECT POINTER MATH: replaces f_matrix_row(&next->page->w, i)
                const float *restrict Wi = w_base + (i * w_col);

                const float dE_dz_i = is_softmax ? (y1[i] * (de1[i] - softmax_sum)) : (de1[i] * dz1[i]);

                for (int j = 0; j < P0; ++j) {
                    out[j] += dE_dz_i * Wi[j];
                }
            }

            self->_err_done = true;
        }
    }
}

/**
 * @brief Adapt this layer's learning rate from its gradient magnitude.
 *
 * Computes the mean squared gradient (mean of de_dy^2 -- a heuristic, not the
 * network loss), decreases @c lr by 0.0001 if it dropped since the previous
 * sample or increases it by 0.0005 otherwise, clamps it to [0.0001, 0.1],
 * stores the new mean in @c page->mse, and sets @c _adj_done.
 *
 * @param[in,out] self  Layer to adjust.
 *
 * @note No-op unless safe and @c _err_done (see Step_Errors).
 */
static void Step_Adjust(struct g_layer_t *self) {
    if ((self != NULL) && self->_is_safe && self->_err_done) {
        const int P = self->page->de_dy.len;

        if ((P <= 0) || (self->page->de_dy.ptr == NULL)) {
            return;
        }

        // NOTE: page->mse here is the mean squared *gradient* (de_dy) of this
        // layer, used as a learning-rate heuristic -- not the network loss.
        float grad_sq_mean = 0.0f;
        for (int j = 0; j < P; ++j) {
            float de_dy = self->page->de_dy.ptr[j];
            grad_sq_mean += de_dy * de_dy;
        }
        grad_sq_mean /= P;

        // adjust learning rate
        self->page->lr += (self->page->mse > grad_sq_mean) ? -0.0001f : +0.0005f;

        // bound learning rate
        self->page->lr = fmaxf(0.0001f, fminf(0.1f, self->page->lr));

        // update mean squared gradient
        self->page->mse = grad_sq_mean;

        self->_adj_done = true;
    }
}

/**
 * @brief Apply this layer's SGD weight update for the current sample.
 *
 * Per neuron: W[j][i] -= lr * dE/dz[j] * x[i], and the bias (last column) -= lr
 * * dE/dz[j], with dE/dz[j] = de_dy[j] * dy_dz[j] -- or the exact softmax
 * Jacobian-vector product for SOFTMAX pages. For PRELU pages the slope beta[j]
 * is also updated (-= lr*dE/dz[j]*z[j]) when z[j] <= 0. Clears all step-order
 * flags on completion.
 *
 * @param[in,out] self  Layer to update.
 *
 * @note No-op unless safe and @c _adj_done; neurons whose weight row resolves
 *       to NULL are skipped.
 */
static void Step_Backward(struct g_layer_t *self) {
    if ((self != NULL) && self->_is_safe && self->_adj_done) {
        float *dE_dy = self->page->de_dy.ptr;
        float *dy_dz = self->page->dy_dz.ptr;

        if ((dE_dy == NULL) || (dy_dz == NULL) || (self->page->x.ptr == NULL)) {
            return;
        }

        const int   P  = self->page->y.len; // number of neurons
        const int   N  = self->page->x.len; // number of inputs (all neurons)
        const float lr = self->page->lr;    // learning rate

        const bool is_softmax = self->page->af_type == SOFTMAX;

        // Exact softmax Jacobian-vector product (see Step_Errors)
        float softmax_sum = 0.0f;

        if (is_softmax) {
            if (self->page->y.ptr == NULL) {
                return;
            }

            for (int j = 0; j < P; ++j) {
                softmax_sum += dE_dy[j] * self->page->y.ptr[j];
            }
        }

        const int w_col  = self->page->w.col;
        const int w_row  = self->page->w.row;
        const int v_col  = self->page->velocity.col;
        const int v_row  = self->page->velocity.row;
        float    *w_base = self->page->w.ptr;
        float    *v_base = self->page->velocity.ptr;

        for (int j = 0; j < P; ++j) {
            const float dE_dz_j = is_softmax ? (self->page->y.ptr[j] * (dE_dy[j] - softmax_sum)) : (dE_dy[j] * dy_dz[j]);

            // Preserve f_matrix_row semantics for the weight row.
            if ((w_base == NULL) || (w_col <= 0) || (j >= w_row)) {
                continue;
            }

            const float *restrict Xj = self->page->x.ptr;
            float *restrict Wj       = w_base + (j * w_col);
            float *restrict Vj       = ((v_base != NULL) && (v_col > 0) && (j < v_row)) ? (v_base + (j * v_col)) : NULL;

            if (Vj != NULL) {
                for (int i = 0; i < N; ++i) {
                    Vj[i] = self->page->momentum * Vj[i] + lr * dE_dz_j * Xj[i];
                    Wj[i] -= Vj[i];
                }

                Vj[N] = self->page->momentum * Vj[N] + lr * dE_dz_j;
                Wj[N] -= Vj[N];
            } else {
                // No momentum buffer: plain SGD. (Previously a NULL velocity
                // skipped the row; momentum 0 callers still get the same
                // update, and a missing velocity is now usable.)
                for (int i = 0; i < N; ++i) {
                    Wj[i] -= lr * dE_dz_j * Xj[i];
                }

                Wj[N] -= lr * dE_dz_j;
            }

            // PReLU: learn the per-neuron slope beta_j (gradient:
            // dE_dz_j * z_j for z_j <= 0)
            if ((self->page->af_type == PRELU) && (self->page->af_args.ptr != NULL) && (j < self->page->af_args.len) &&
                (self->page->z.ptr != NULL)) {
                const float z_j = self->page->z.ptr[j];

                if (z_j <= 0.0f) {
                    self->page->af_args.ptr[j] -= lr * dE_dz_j * z_j;
                }
            }
        }

        self->_fwd_done = false;
        self->_err_done = false;
        self->_adj_done = false;
    }
}

/**
 * @brief Validate a page against every layer invariant.
 *
 * Checks (a snapshot at Create time; buffers must not be resized or re-aliased
 * afterwards): @p page and its @c x/@c w/@c z/@c y/@c dy_dz/ @c de_dy buffers
 * are non-NULL; @c page->l_id == @p l_id; no byte-range overlap among @c x,
 * @c z, @c y, @c dy_dz, @c de_dy, @c velocity, @c af_args and the @c w buffer
 * (offset-overlapping views are rejected, not only equal pointers);
 * @c x.len > 0;
 * @c w.col == x.len + 1 (bias in the last column); @c w.row == z.len == y.len
 * > 0; @c dy_dz.len == z.len; @c de_dy.len == y.len; known activation type;
 * finite, non-negative @c lr and @c mse; finite @c momentum in [0, 1); and the
 * per-activation @c af_args requirements (LEAKY_RELU/ELU: len >= 1, PRELU:
 * len == y.len, SOFTMAX: len >= 2, always with a non-NULL pointer).
 *
 * @param[in] self  Layer object (bound via g_layer_vtable).
 * @param[in] page  Page to validate.
 * @param[in] l_id  Expected layer index.
 * @return true if and only if every invariant holds.
 */
static bool Check(const struct g_layer_t *self, const struct g_page_t *page, int l_id) {
    (void)self;
    bool rvalue = page != NULL;

    if (rvalue) {
        rvalue = page->l_id == l_id;
        // forward propagation
        rvalue = rvalue && (page->x.ptr != NULL);
        rvalue = rvalue && (page->w.ptr != NULL);
        rvalue = rvalue && (page->z.ptr != NULL);
        rvalue = rvalue && (page->y.ptr != NULL);

        // backward propagation
        rvalue = rvalue && (page->dy_dz.ptr != NULL);
        rvalue = rvalue && (page->de_dy.ptr != NULL);

        if (rvalue) {
            // every weight row must be addressable
            const int P = page->w.row;

            for (int j = 0; j < P; ++j) {
                rvalue = f_matrix_row(&page->w, j) != NULL;

                if (!rvalue) {
                    break; // exit loop if null pointer
                }
            }
        }

        if (rvalue) {
            // forward propagation
            rvalue = page->x.len > 0;
            rvalue = rvalue && (page->w.col == page->x.len + 1);
            rvalue = rvalue && (page->w.row == page->z.len);
            rvalue = rvalue && (page->w.row == page->y.len);

            // backward propagation
            rvalue = rvalue && (page->dy_dz.len == page->z.len);
            rvalue = rvalue && (page->de_dy.len == page->y.len);

            // momentum buffer (optional only for plain SGD; when present it must
            // match w shape, and momentum > 0 requires it)
            if (page->velocity.ptr != NULL) {
                rvalue = rvalue && (page->velocity.row == page->w.row);
                rvalue = rvalue && (page->velocity.col == page->w.col);
            }

            rvalue = rvalue && ((page->momentum == 0.0f) || (page->velocity.ptr != NULL));
        }

        if (rvalue) {
            // activation must be known (UNKNOWN/out-of-range is rejected),
            // at least one neuron, and learning-rate state must be sane
            rvalue = (page->af_type >= LINEAR) && (page->af_type <= SOFTMAX);
            rvalue = rvalue && (page->w.row > 0);
            rvalue = rvalue && (page->z.len > 0);
            rvalue = rvalue && (page->y.len > 0);
            rvalue = rvalue && isfinite(page->lr) && (page->lr >= 0.0f);
            rvalue = rvalue && isfinite(page->mse) && (page->mse >= 0.0f);
            rvalue = rvalue && isfinite(page->momentum) && (page->momentum >= 0.0f) && (page->momentum < 1.0f);
        }

        if (rvalue) {
            // per-activation af_args requirements (incl. softmax scratch)
            switch (page->af_type) {
                case LEAKY_RELU:
                case ELU: {
                    rvalue = (page->af_args.ptr != NULL) && (page->af_args.len >= 1);
                } break;

                case PRELU: {
                    rvalue = (page->af_args.ptr != NULL) && (page->af_args.len == page->y.len);
                } break;

                case SOFTMAX: {
                    rvalue = (page->af_args.ptr != NULL) && (page->af_args.len >= 2);
                } break;

                default: {
                    rvalue = true;
                } break;
            }
        }

        if (rvalue) {
            // no two page buffer byte ranges may overlap (range-based, so an
            // offset-overlapping view inside another buffer is also rejected)
            rvalue = _page_buffers_disjoint(page);
        }
    }

    return rvalue;
}

/**
 * @brief Bind a layer object's function pointers and reset its state.
 *
 * Must be called exactly once before Create/Destroy (or again after Destroy);
 * re-binding a live layer is unsupported. Clears @c page, sets @c l_id to -1,
 * empties @c neurons and clears @c _is_safe and the step-order flags.
 *
 * @param[in,out] self  Layer object to link. NULL is tolerated (no-op).
 */
void g_layer_vtable(g_layer_t *self) {
    if (self != NULL) {
        // variables & intrinsic
        _unsafe_reset(self);

        // functions
        self->Create        = Create;
        self->Destroy       = Destroy;
        self->Init_Weights  = Init_Weights;
        self->Get_Weights   = Get_Weights;
        self->Set_Weights   = Set_Weights;
        self->Step_Forward  = Step_Forward;
        self->Step_Errors   = Step_Errors;
        self->Step_Adjust   = Step_Adjust;
        self->Step_Backward = Step_Backward;
        self->Check         = Check;
    }
}

// -----------------------------------------------------------------------------
// End of File
