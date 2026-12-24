/**
 * @file g_pool.c
 *
 * @brief 2-D max-pooling layer: forward pass and argmax scatter backward.
 *
 * @date December, 2026
 * @author Gino Francesco Bogo
 * @copyright Copyright (c) 2026 Gino Francesco Bogo. MIT License.
 * @version 1.0.0
 */

#include "g_pool.h"

#include <stddef.h> // NULL
#include <stdint.h> // uintptr_t

// -----------------------------------------------------------------------------
// SECTION: local helpers

/**
 * @brief Clear a pooling layer's data fields, flags and safety state.
 *
 * Function pointers are left untouched. Internal helper of g_pool_vtable() and
 * Destroy.
 *
 * @param[in,out] self  Layer to reset; must be non-NULL (asserted).
 */
static void _unsafe_reset(g_pool_t *self) {
    // configuration
    self->l_id = -1;
    self->in_c = 0;
    self->in_h = 0;
    self->in_w = 0;
    self->kh   = 0;
    self->kw   = 0;
    self->sh   = 0;
    self->sw   = 0;

    // buffers
    self->x      = (f_tensor_t){NULL, 0, 0, 0};
    self->y      = (f_tensor_t){NULL, 0, 0, 0};
    self->de_dy  = (f_tensor_t){NULL, 0, 0, 0};
    self->de_dx  = (f_tensor_t){NULL, 0, 0, 0};
    self->argmax = NULL;

    // computed
    self->out_h = 0;
    self->out_w = 0;

    // intrinsic
    self->_is_safe  = false;
    self->_fwd_done = false;
    self->_err_done = false;
}

/**
 * @brief Check whether a tensor view matches the expected dimensions.
 *
 * @param[in] ten  Tensor to check.
 * @param[in] c    Expected channel count.
 * @param[in] h    Expected height.
 * @param[in] w    Expected width.
 * @return true if the pointer is non-NULL and all dimensions match.
 */
static bool _tensor_matches(const f_tensor_t *ten, int c, int h, int w) {
    return (ten != NULL) && (ten->ptr != NULL) && (ten->c == c) && (ten->h == h) && (ten->w == w);
}

/**
 * @brief Compute a pooling output dimension from its geometry.
 *
 * @param[in] in      Input size.
 * @param[in] k       Kernel size.
 * @param[in] stride  Stride.
 * @return Output size, or 0 if the geometry is invalid.
 */
static int _out_dim(int in, int k, int stride) {
    int rvalue = 0;

    if ((in > 0) && (k > 0) && (stride > 0) && (in >= k)) {
        rvalue = ((in - k) / stride) + 1;
    }

    return rvalue;
}

/**
 * @brief Return the byte length of a float tensor.
 *
 * @param[in] ten Tensor to measure (may be NULL or have invalid dims).
 * @return @c c * @c h * @c w * sizeof(float), or 0 when any dim is <= 0.
 */
static size_t _tensor_bytes(const f_tensor_t *ten) {
    size_t rvalue = 0;

    if ((ten != NULL) && (ten->c > 0) && (ten->h > 0) && (ten->w > 0)) {
        rvalue = (size_t)ten->c * (size_t)ten->h * (size_t)ten->w * sizeof(float);
    }

    return rvalue;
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
 * @brief Check that no two buffer byte ranges overlap.
 *
 * @param[in] ptrs  Array of buffer pointers (non-NULL entries).
 * @param[in] lens  Array of buffer byte lengths (same order as @p ptrs).
 * @param[in] n     Number of entries.
 * @return true if all non-empty entries are pairwise disjoint.
 */
static bool _no_alias(const void *const *ptrs, const size_t *lens, int n) {
    bool rvalue = true;

    for (int i = 0; rvalue && (i < n); ++i) {
        for (int j = i + 1; rvalue && (j < n); ++j) {
            if (_ranges_overlap(ptrs[i], lens[i], ptrs[j], lens[j])) {
                rvalue = false;
            }
        }
    }

    return rvalue;
}

// -----------------------------------------------------------------------------
// SECTION: public API

/**
 * @brief Validate the layer and compute its output dimensions.
 *
 * @param[in,out] self  Linked pooling layer to create.
 * @return true on success; false if validation fails.
 */
static bool Create(struct g_pool_t *self) {
    bool rvalue = (self != NULL);

    if (rvalue) {
        rvalue = self->Check(self);

        if (rvalue) {
            self->out_h = _out_dim(self->in_h, self->kh, self->sh);
            self->out_w = _out_dim(self->in_w, self->kw, self->sw);
            rvalue      = (self->out_h > 0) && (self->out_w > 0);
        }

        if (rvalue) {
            self->_is_safe  = true;
            self->_fwd_done = false;
            self->_err_done = false;
        } else {
            self->Destroy(self);
        }
    }

    return rvalue;
}

/**
 * @brief Reset a pooling layer and clear its state.
 *
 * Buffers are caller-owned and are never freed here. Idempotent.
 *
 * @param[in,out] self  Layer to destroy. NULL is tolerated (no-op).
 */
static void Destroy(struct g_pool_t *self) {
    if (self != NULL) {
        _unsafe_reset(self);
    }
}

/**
 * @brief Run the max-pooling forward pass.
 *
 * Per channel and output position, selects the maximum value over the
 * (unpadded) pooling window; ties resolve to the first element in row-major
 * window order and its flattened input index is stored in @c argmax. A window
 * with no in-bounds element (unreachable with validated geometry) stores
 * @c Y = 0 and @c argmax = -1.
 *
 * @param[in,out] self  Pooling layer to evaluate.
 */
static void Step_Forward(struct g_pool_t *self) {
    if ((self != NULL) && self->_is_safe) {
        const float *X   = self->x.ptr;
        float       *Y   = self->y.ptr;
        int         *arg = self->argmax;

        if ((X == NULL) || (Y == NULL) || (arg == NULL)) {
            return;
        }

        for (int c = 0; c < self->in_c; ++c) {
            for (int oy = 0; oy < self->out_h; ++oy) {
                for (int ox = 0; ox < self->out_w; ++ox) {
                    float best_val = 0.0f;
                    int   best_idx = 0;
                    bool  first    = true;

                    for (int ky = 0; ky < self->kh; ++ky) {
                        const int iy = (oy * self->sh) + ky;

                        if ((iy < 0) || (iy >= self->in_h)) {
                            continue;
                        }

                        for (int kx = 0; kx < self->kw; ++kx) {
                            const int ix = (ox * self->sw) + kx;

                            if ((ix < 0) || (ix >= self->in_w)) {
                                continue;
                            }

                            const int   x_idx = ((c * self->in_h + iy) * self->in_w) + ix;
                            const float val   = X[x_idx];

                            if (first || (val > best_val)) {
                                best_val = val;
                                best_idx = x_idx;
                                first    = false;
                            }
                        }
                    }

                    const int y_idx = ((c * self->out_h + oy) * self->out_w) + ox;
                    Y[y_idx]        = first ? 0.0f : best_val;
                    arg[y_idx]      = first ? -1 : best_idx; // empty window: invalid index
                }
            }
        }

        self->_fwd_done = true;
        self->_err_done = false;
    }
}

/**
 * @brief Scatter the output gradient into the input gradient using argmax.
 *
 * When @c de_dx.ptr is non-NULL it is zeroed first, then every output
 * gradient @c de_dy[t] is accumulated at @c de_dx[argmax[t]] (overlapping
 * windows accumulate). Sets @c _err_done.
 *
 * @param[in,out] self  Pooling layer whose error is propagated.
 */
static void Step_Errors(struct g_pool_t *self) {
    if ((self != NULL) && self->_is_safe && self->_fwd_done) {
        const float *dE_dy = self->de_dy.ptr;
        const int   *arg   = self->argmax;
        float       *dE_dx = self->de_dx.ptr;

        if ((dE_dy == NULL) || (arg == NULL)) {
            return;
        }

        if (dE_dx != NULL) {
            const int n_in  = self->in_c * self->in_h * self->in_w;
            const int n_out = self->in_c * self->out_h * self->out_w;

            for (int idx = 0; idx < n_in; ++idx) {
                dE_dx[idx] = 0.0f;
            }

            for (int t = 0; t < n_out; ++t) {
                const int idx = arg[t];

                if ((idx >= 0) && (idx < n_in)) {
                    dE_dx[idx] += dE_dy[t];
                }
            }
        }

        self->_err_done = true;
    }
}

/**
 * @brief No-op learning-rate adjustment (pooling has no learnable weights).
 *
 * @param[in,out] self  Pooling layer (unused).
 */
static void Step_Adjust(struct g_pool_t *self) {
    (void)self;
}

/**
 * @brief Clear the pooling layer's step state (no weights to update).
 *
 * @param[in,out] self  Pooling layer to reset.
 */
static void Step_Backward(struct g_pool_t *self) {
    if (self != NULL) {
        self->_fwd_done = false;
        self->_err_done = false;
    }
}

/**
 * @brief Validate a pooling layer's configuration and buffer views.
 *
 * @param[in] self  Pooling layer to validate.
 * @return true if and only if every invariant holds.
 */
static bool Check(const struct g_pool_t *self) {
    bool rvalue = self != NULL;

    if (rvalue) {
        rvalue = (self->in_c > 0) && (self->in_h > 0) && (self->in_w > 0) && (self->kh > 0) && (self->kw > 0) && (self->sh > 0) &&
                 (self->sw > 0);
    }

    int out_h = 0;
    int out_w = 0;

    if (rvalue) {
        out_h  = _out_dim(self->in_h, self->kh, self->sh);
        out_w  = _out_dim(self->in_w, self->kw, self->sw);
        rvalue = (out_h > 0) && (out_w > 0);
    }

    if (rvalue) {
        rvalue = _tensor_matches(&self->x, self->in_c, self->in_h, self->in_w);
        rvalue = rvalue && _tensor_matches(&self->y, self->in_c, out_h, out_w);
        rvalue = rvalue && _tensor_matches(&self->de_dy, self->in_c, out_h, out_w);
    }

    if (rvalue && (self->de_dx.ptr != NULL)) {
        rvalue = _tensor_matches(&self->de_dx, self->in_c, self->in_h, self->in_w);
    }

    if (rvalue) {
        rvalue = self->argmax != NULL;
    }

    if (rvalue) {
        const void *ptrs[5];
        size_t      lens[5];
        int         n = 0;

        ptrs[n] = self->x.ptr;
        lens[n] = _tensor_bytes(&self->x);
        ++n;
        ptrs[n] = self->y.ptr;
        lens[n] = _tensor_bytes(&self->y);
        ++n;
        ptrs[n] = self->de_dy.ptr;
        lens[n] = _tensor_bytes(&self->de_dy);
        ++n;

        if (self->de_dx.ptr != NULL) {
            ptrs[n] = self->de_dx.ptr;
            lens[n] = _tensor_bytes(&self->de_dx);
            ++n;
        }

        ptrs[n] = (const void *)self->argmax;
        lens[n] = (size_t)self->in_c * (size_t)out_h * (size_t)out_w * sizeof(int);
        ++n;

        rvalue = _no_alias(ptrs, lens, n);
    }

    return rvalue;
}

/**
 * @brief Bind a pooling object's function pointers and reset its state.
 *
 * Must be called exactly once before Create/Destroy (or again after Destroy);
 * re-binding a live layer is unsupported.
 *
 * @param[in,out] self  Pooling object to link. NULL is tolerated (no-op).
 */
void g_pool_vtable(g_pool_t *self) {
    if (self != NULL) {
        _unsafe_reset(self);

        self->Create        = Create;
        self->Destroy       = Destroy;
        self->Step_Forward  = Step_Forward;
        self->Step_Errors   = Step_Errors;
        self->Step_Adjust   = Step_Adjust;
        self->Step_Backward = Step_Backward;
        self->Check         = Check;
    }
}

// -----------------------------------------------------------------------------
// End of File
