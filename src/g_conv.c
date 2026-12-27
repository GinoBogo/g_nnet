/**
 * @file g_conv.c
 *
 * @brief 2-D convolution layer: forward pass, backpropagation and SGD updates.
 *
 * @date December, 2026
 * @author Gino Francesco Bogo
 * @copyright Copyright (c) 2026 Gino Francesco Bogo. MIT License.
 * @version 1.0.0
 */

#include "g_conv.h"

#include <limits.h> // INT_MAX
#include <math.h>   // fabsf, isfinite, fmaxf, fminf, sqrtf
#include <stddef.h> // NULL
#include <stdint.h> // uintptr_t
#include <string.h> // memcpy

#include "g_act_func.h"
#include "g_random.h" // g_random_range

// -----------------------------------------------------------------------------
// SECTION: local helpers

// Kx block size for the Step_Backward fast path (fixed local accumulators).
#define _CONV_BWD_KX_BLOCK 8

/**
 * @brief Clear a convolution layer's data fields, flags and safety state.
 *
 * Function pointers are left untouched. Internal helper of g_conv_vtable() and
 * Destroy.
 *
 * @param[in,out] self  Layer to reset; must be non-NULL (asserted).
 */
static void _unsafe_reset(g_conv_t *self) {
    // configuration
    self->l_id  = -1;
    self->in_c  = 0;
    self->in_h  = 0;
    self->in_w  = 0;
    self->out_c = 0;
    self->kh    = 0;
    self->kw    = 0;
    self->sh    = 0;
    self->sw    = 0;
    self->ph    = 0;
    self->pw    = 0;

    // buffers
    self->x     = (f_tensor_t){NULL, 0, 0, 0};
    self->z     = (f_tensor_t){NULL, 0, 0, 0};
    self->y     = (f_tensor_t){NULL, 0, 0, 0};
    self->dy_dz = (f_tensor_t){NULL, 0, 0, 0};
    self->de_dy = (f_tensor_t){NULL, 0, 0, 0};
    self->de_dx = (f_tensor_t){NULL, 0, 0, 0};

    // parameters
    self->w        = (f_vector_t){NULL, 0};
    self->b        = (f_vector_t){NULL, 0};
    self->velocity = (f_vector_t){NULL, 0};

    // activation
    self->af_type     = UNKNOWN;
    self->af_args.ptr = NULL;
    self->af_args.len = 0;
    self->af_call     = NULL;

    // learning-rate state
    self->lr  = 0.0f;
    self->mse = 0.0f;

    // momentum / scheduling
    self->momentum      = 0.0f;
    self->lr_base       = 0.0f;
    self->lr_decay      = 1.0f;
    self->lr_multiplier = 1.0f;

    // computed
    self->out_h = 0;
    self->out_w = 0;

    // intrinsic
    self->_is_safe  = false;
    self->_fwd_done = false;
    self->_err_done = false;
    self->_adj_done = false;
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
    return (ten != NULL) &&      //
           (ten->ptr != NULL) && //
           (ten->c == c) &&      //
           (ten->h == h) &&      //
           (ten->w == w);
}

/**
 * @brief Check whether an activation type is allowed on a convolution layer.
 *
 * PRELU (needs per-output learned slopes) and SOFTMAX (not elementwise) are
 * not supported here.
 *
 * @param[in] af_type  Activation type to test.
 * @return true for the supported elementwise activations.
 */
static bool _af_is_supported(g_act_func_type_t af_type) {
    switch (af_type) {
        case LINEAR:
        case TANH:
        case RELU:
        case LEAKY_RELU:
        case SWISH:
        case ELU:
        case SOFTPLUS:
        case GELU:
        case HARD_SWISH:
        case SIGMOID: {
            return true;
        } break;

        default: {
            return false;
        } break;
    }
}

/**
 * @brief Compute a convolution output dimension from its geometry.
 *
 * @param[in] in    Input size.
 * @param[in] k     Kernel size.
 * @param[in] pad   Padding on each side.
 * @param[in] stride Stride.
 * @return Output size, or 0 if the geometry is invalid.
 */
static int _out_dim(int in, int k, int pad, int stride) {
    int rvalue = 0;

    if ((in > 0) && (k > 0) && (pad >= 0) && (stride > 0)) {
        if ((in + 2 * pad) >= k) {
            rvalue = ((in + 2 * pad - k) / stride) + 1;
        }
    }

    return rvalue;
}

/**
 * @brief Check whether the layer uses unit stride with no padding and valid
 *        full-correlation output dimensions.
 *
 * When true, every fast-path kernel offset stays inside the input tensor, so
 * per-position bounds checks can be omitted.
 *
 * @param[in] self  Convolution layer to test; must be non-NULL.
 * @return true if the fast-path geometry applies.
 */
static inline bool _use_unit_stride_nopad(const g_conv_t *self) {
    return (self->ph == 0) && (self->pw == 0) &&           //
           (self->sh == 1) && (self->sw == 1) &&           //
           (self->out_h == (self->in_h - self->kh + 1)) && //
           (self->out_w == (self->in_w - self->kw + 1)) && //
           (self->out_h > 0) && (self->out_w > 0);
}

/**
 * @brief Return the byte length of a float buffer.
 *
 * @param[in] len Number of floats (may be <= 0).
 * @return @p len * sizeof(float), or 0 when @p len <= 0.
 */
static size_t _float_bytes(int len) {
    return (len > 0) ? ((size_t)len * sizeof(float)) : 0;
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

/**
 * @brief Apply this layer's activation elementwise to all output elements.
 *
 * Delegates to the shared g_neuron activation helper; the convolution layer
 * only passes its flat buffers and never touches g_page_t internals.
 *
 * @param[in,out] self  Safe convolution layer.
 */
static void _apply_activation(g_conv_t *self) {
    const int n = f_tensor_len(&self->y);

    g_act_func_apply(self->af_call, self->af_args, self->z.ptr, self->y.ptr, self->dy_dz.ptr, n);
}

/**
 * @brief Check whether a convolution layer is at a sample boundary.
 *
 * @param[in] self  Layer to test; may be NULL.
 * @return true if the layer is safe and all step-order flags are clear.
 */
static bool _update_safe(const g_conv_t *self) {
    return (self != NULL) && self->_is_safe && //
           !self->_fwd_done && !self->_err_done && !self->_adj_done;
}

/**
 * @brief Return this layer's expected parameter count (@c w followed by @c b).
 *
 * @param[in] self  Layer to inspect; may be NULL.
 * @return @c w.len + @c b.len, or 0 if buffers/lengths are invalid or the sum
 *         would overflow @c int.
 */
static int _weights_count(const g_conv_t *self) {
    int rvalue = 0;

    if ((self != NULL) && self->_is_safe && (self->w.ptr != NULL) && //
        (self->b.ptr != NULL) && (self->w.len > 0) && (self->b.len > 0)) {
        if (self->w.len <= (INT_MAX - self->b.len)) {
            rvalue = self->w.len + self->b.len;
        }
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

// -----------------------------------------------------------------------------
// SECTION: public API

/**
 * @brief Validate the layer and resolve its activation callback.
 *
 * On success computes @c out_h/@c out_w and installs @c af_call; on failure
 * the layer is destroyed and left unsafe.
 *
 * @param[in,out] self  Linked convolution layer to create.
 * @return true on success; false if validation fails.
 */
static bool Create(struct g_conv_t *self) {
    bool rvalue = (self != NULL);

    if (rvalue) {
        rvalue = self->Check(self);

        if (rvalue) {
            self->out_h   = _out_dim(self->in_h, self->kh, self->ph, self->sh);
            self->out_w   = _out_dim(self->in_w, self->kw, self->pw, self->sw);
            self->af_call = g_act_func_resolve(self->af_type);

            rvalue = (self->out_h > 0) && (self->out_w > 0) && (self->af_call != NULL);
        }

        if (rvalue) {
            self->_is_safe  = true;
            self->_fwd_done = false;
            self->_err_done = false;
            self->_adj_done = false;
        } else {
            self->Destroy(self);
        }
    }

    return rvalue;
}

/**
 * @brief Reset a convolution layer and clear its state.
 *
 * Buffers are caller-owned and are never freed here. Idempotent.
 *
 * @param[in,out] self  Layer to destroy. NULL is tolerated (no-op).
 */
static void Destroy(struct g_conv_t *self) {
    if (self != NULL) {
        _unsafe_reset(self);
    }
}

/**
 * @brief Randomize all weights and biases of this convolution layer.
 *
 * He-uniform (sqrt(6/fan_in), fan_in = in_c*kh*kw) for RELU/LEAKY_RELU/SWISH/
 * ELU/GELU/HARD_SWISH; Xavier-uniform (sqrt(6/(fan_in+fan_out)),
 * fan_out = out_c*kh*kw) for LINEAR/TANH/SOFTPLUS/SIGMOID. Biases are set to
 * @p bias.
 *
 * @param[in,out] self  Convolution layer to initialize.
 * @param[in]     bias  Bias value written to every output channel.
 */
static void Init_Weights(struct g_conv_t *self, float bias) {
    if ((self != NULL) &&        //
        self->_is_safe &&        //
        (self->w.ptr != NULL) && //
        (self->b.ptr != NULL)) {
        const int fan_in  = self->in_c * self->kh * self->kw;
        const int fan_out = self->out_c * self->kh * self->kw;

        bool he_init = false;

        switch (self->af_type) {
            case RELU:
            case LEAKY_RELU:
            case SWISH:
            case ELU:
            case GELU:
            case HARD_SWISH: {
                he_init = true;
            } break;

            default: {
                he_init = false;
            } break;
        }

        const int   denom   = he_init ? fan_in : (fan_in + fan_out);
        const float std_dev = (denom > 0) ? sqrtf(6.0f / (float)denom) : 0.0f;

        for (int i = 0; i < self->w.len; ++i) {
            self->w.ptr[i] = g_random_range(-std_dev, std_dev);
        }

        for (int o = 0; o < self->out_c; ++o) {
            self->b.ptr[o] = bias;
        }

        // zero the momentum buffer after re-initializing weights
        if (self->velocity.ptr != NULL) {
            for (int i = 0; i < self->velocity.len; ++i) {
                self->velocity.ptr[i] = 0.0f;
            }
        }
    }
}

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
static bool Get_Weights(const g_conv_t *self, float *dst, int count) {
    bool rvalue = (self != NULL) && (dst != NULL) && self->_is_safe;

    if (rvalue) {
        const int expected = _weights_count(self);

        rvalue = (expected > 0) && (count == expected);

        if (rvalue) {
            memcpy(dst, self->w.ptr, (size_t)self->w.len * sizeof(float));
            memcpy(dst + self->w.len, self->b.ptr, (size_t)self->b.len * sizeof(float));
        }
    }

    return rvalue;
}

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
static bool Set_Weights(g_conv_t *self, const float *src, int count) {
    bool rvalue = _update_safe(self) && (src != NULL);

    if (rvalue) {
        const int expected = _weights_count(self);

        rvalue = (expected > 0) && (count == expected) && _all_finite(src, count);
    }

    if (rvalue) {
        memcpy(self->w.ptr, src, (size_t)self->w.len * sizeof(float));
        memcpy(self->b.ptr, src + self->w.len, (size_t)self->b.len * sizeof(float));

        // clear the momentum buffer after a hot weight update
        if (self->velocity.ptr != NULL) {
            for (int i = 0; i < self->velocity.len; ++i) {
                self->velocity.ptr[i] = 0.0f;
            }
        }
    }

    return rvalue;
}

/**
 * @brief Run this layer's forward pass: convolution, bias, then activation.
 *
 * Out-of-bounds input positions contribute zero (zero padding). On completion
 * sets @c _fwd_done and clears @c _err_done/@c _adj_done.
 *
 * @param[in,out] self  Convolution layer to evaluate.
 */
static void Step_Forward(struct g_conv_t *self) {
    if ((self != NULL) && self->_is_safe) {
        const float *X = self->x.ptr;
        const float *W = self->w.ptr;
        const float *B = self->b.ptr;
        float       *Z = self->z.ptr;

        if ((X == NULL) ||           //
            (W == NULL) ||           //
            (B == NULL) ||           //
            (Z == NULL) ||           //
            (self->y.ptr == NULL) || //
            (self->dy_dz.ptr == NULL)) {
            return;
        }

        if (_use_unit_stride_nopad(self)) {
            for (int o = 0; o < self->out_c; ++o) {
                const float bias = B[o];

                for (int oy = 0; oy < self->out_h; ++oy) {
                    float *restrict z_row = Z + ((o * self->out_h + oy) * self->out_w);

                    for (int ox = 0; ox < self->out_w; ++ox) {
                        z_row[ox] = bias;
                    }

                    for (int i = 0; i < self->in_c; ++i) {
                        const float *w_base = W + ((o * self->in_c + i) * self->kh * self->kw);

                        for (int ky = 0; ky < self->kh; ++ky) {
                            const float *restrict w_row = w_base + (ky * self->kw);
                            const float *restrict x_row = X + ((i * self->in_h + (oy + ky)) * self->in_w);

                            for (int kx = 0; kx < self->kw; ++kx) {
                                const float wv = w_row[kx];

                                for (int ox = 0; ox < self->out_w; ++ox) {
                                    z_row[ox] += wv * x_row[ox + kx];
                                }
                            }
                        }
                    }
                }
            }
        } else {
            for (int o = 0; o < self->out_c; ++o) {
                for (int oy = 0; oy < self->out_h; ++oy) {
                    for (int ox = 0; ox < self->out_w; ++ox) {
                        float sum = B[o];

                        for (int i = 0; i < self->in_c; ++i) {
                            const float *Wi = W + ((o * self->in_c + i) * self->kh * self->kw);

                            for (int ky = 0; ky < self->kh; ++ky) {
                                const int iy = (oy * self->sh) + ky - self->ph;

                                if ((iy < 0) || (iy >= self->in_h)) {
                                    continue;
                                }

                                for (int kx = 0; kx < self->kw; ++kx) {
                                    const int ix = (ox * self->sw) + kx - self->pw;

                                    if ((ix < 0) || (ix >= self->in_w)) {
                                        continue;
                                    }

                                    const int x_idx = ((i * self->in_h + iy) * self->in_w) + ix;
                                    sum += Wi[(ky * self->kw) + kx] * X[x_idx];
                                }
                            }
                        }

                        const int z_idx = ((o * self->out_h + oy) * self->out_w) + ox;
                        Z[z_idx]        = sum;
                    }
                }
            }
        }

        _apply_activation(self);

        self->_fwd_done = true;
        self->_err_done = false;
        self->_adj_done = false;
    }
}

/**
 * @brief Compute the input gradient dE/dx from the upstream dE/dy gradient.
 *
 * Uses dE/dz = de_dy * dy_dz and accumulates W * dE/dz over all output
 * positions into @c de_dx (zeroed first). When @c de_dx.ptr is NULL the input
 * gradient is skipped. Sets @c _err_done.
 *
 * @param[in,out] self  Convolution layer whose error is propagated.
 */
static void Step_Errors(struct g_conv_t *self) {
    if ((self != NULL) && self->_is_safe && self->_fwd_done) {
        const float *dE_dy = self->de_dy.ptr;
        const float *dY_dZ = self->dy_dz.ptr;
        const float *W     = self->w.ptr;
        float       *dE_dx = self->de_dx.ptr;

        if ((dE_dy == NULL) || (dY_dZ == NULL) || (W == NULL)) {
            return;
        }

        if (dE_dx != NULL) {
            const int n_in = self->in_c * self->in_h * self->in_w;

            for (int idx = 0; idx < n_in; ++idx) {
                dE_dx[idx] = 0.0f;
            }

            if (_use_unit_stride_nopad(self)) {
                for (int o = 0; o < self->out_c; ++o) {
                    for (int oy = 0; oy < self->out_h; ++oy) {
                        for (int ox = 0; ox < self->out_w; ++ox) {
                            const int   t     = ((o * self->out_h + oy) * self->out_w) + ox;
                            const float dE_dz = dE_dy[t] * dY_dZ[t];

                            if (dE_dz == 0.0f) {
                                continue;
                            }

                            for (int i = 0; i < self->in_c; ++i) {
                                const float *w_base = W + ((o * self->in_c + i) * self->kh * self->kw);

                                for (int ky = 0; ky < self->kh; ++ky) {
                                    const int iy                = oy + ky;
                                    float *restrict dx_row      = dE_dx + ((i * self->in_h + iy) * self->in_w) + ox;
                                    const float *restrict w_row = w_base + (ky * self->kw);

                                    for (int kx = 0; kx < self->kw; ++kx) {
                                        dx_row[kx] += w_row[kx] * dE_dz;
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                for (int o = 0; o < self->out_c; ++o) {
                    for (int oy = 0; oy < self->out_h; ++oy) {
                        for (int ox = 0; ox < self->out_w; ++ox) {
                            const int   t     = ((o * self->out_h + oy) * self->out_w) + ox;
                            const float dE_dz = dE_dy[t] * dY_dZ[t];

                            if (dE_dz == 0.0f) {
                                continue;
                            }

                            for (int i = 0; i < self->in_c; ++i) {
                                const float *Wi = W + ((o * self->in_c + i) * self->kh * self->kw);

                                for (int ky = 0; ky < self->kh; ++ky) {
                                    const int iy = (oy * self->sh) + ky - self->ph;

                                    if ((iy < 0) || (iy >= self->in_h)) {
                                        continue;
                                    }

                                    for (int kx = 0; kx < self->kw; ++kx) {
                                        const int ix = (ox * self->sw) + kx - self->pw;

                                        if ((ix < 0) || (ix >= self->in_w)) {
                                            continue;
                                        }

                                        const int x_idx = ((i * self->in_h + iy) * self->in_w) + ix;
                                        dE_dx[x_idx] += Wi[(ky * self->kw) + kx] * dE_dz;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        self->_err_done = true;
    }
}

/**
 * @brief Adapt this layer's learning rate from its upstream gradient.
 *
 * Mirrors g_layer Step_Adjust: uses the mean squared de_dy over all output
 * elements as the learning-rate heuristic.
 *
 * @param[in,out] self  Convolution layer to adjust.
 */
static void Step_Adjust(struct g_conv_t *self) {
    if ((self != NULL) && self->_is_safe && self->_err_done) {
        const int n = f_tensor_len(&self->de_dy);

        if ((n <= 0) || (self->de_dy.ptr == NULL)) {
            return;
        }

        float grad_sq_mean = 0.0f;

        for (int i = 0; i < n; ++i) {
            const float de_dy = self->de_dy.ptr[i];
            grad_sq_mean += de_dy * de_dy;
        }

        grad_sq_mean /= (float)n;

        self->lr += (self->mse > grad_sq_mean) ? -0.0001f : +0.0005f;
        self->lr  = fmaxf(0.0001f, fminf(0.1f, self->lr));
        self->mse = grad_sq_mean;

        self->_adj_done = true;
    }
}

/**
 * @brief Apply this layer's SGD (optionally momentum) weight and bias updates.
 *
 * Computes dE/dz = de_dy * dy_dz and subtracts the update from every weight
 * and bias. Weights use momentum SGD when a caller-owned @c velocity buffer of
 * the right length is present, and plain SGD otherwise. Bias updates always use
 * plain SGD (the velocity buffer covers @c w only). Clears all step flags on
 * completion.
 *
 * @param[in,out] self  Convolution layer to update.
 */
static void Step_Backward(struct g_conv_t *self) {
    if ((self != NULL) && self->_is_safe && self->_adj_done) {
        const float *X     = self->x.ptr;
        const float *dE_dy = self->de_dy.ptr;
        const float *dY_dZ = self->dy_dz.ptr;
        float       *W     = self->w.ptr;
        float       *B     = self->b.ptr;
        float       *V     = self->velocity.ptr;
        const float  lr    = self->lr;

        if ((X == NULL) ||     //
            (dE_dy == NULL) || //
            (dY_dZ == NULL) || //
            (W == NULL) ||     //
            (B == NULL)) {
            return;
        }

        const bool use_momentum = (V != NULL) && (self->velocity.len == self->w.len);

        if (_use_unit_stride_nopad(self)) {
            for (int o = 0; o < self->out_c; ++o) {
                float bias_grad = 0.0f;

                for (int oy = 0; oy < self->out_h; ++oy) {
                    const float *restrict de_row = dE_dy + ((o * self->out_h + oy) * self->out_w);
                    const float *restrict dz_row = dY_dZ + ((o * self->out_h + oy) * self->out_w);

                    for (int ox = 0; ox < self->out_w; ++ox) {
                        bias_grad += de_row[ox] * dz_row[ox];
                    }
                }

                B[o] -= lr * bias_grad;

                for (int i = 0; i < self->in_c; ++i) {
                    for (int ky = 0; ky < self->kh; ++ky) {
                        int kx0 = 0;

                        // Full blocks: compute dE_dz once per output pixel and
                        // reuse it across all kx lanes in the block.
                        for (; kx0 <= (self->kw - _CONV_BWD_KX_BLOCK); kx0 += _CONV_BWD_KX_BLOCK) {
                            float grad[_CONV_BWD_KX_BLOCK] = {0.0f};

                            for (int oy = 0; oy < self->out_h; ++oy) {
                                const float *restrict de_row = dE_dy + ((o * self->out_h + oy) * self->out_w);
                                const float *restrict dz_row = dY_dZ + ((o * self->out_h + oy) * self->out_w);
                                const float *restrict x_base = X + ((i * self->in_h + (oy + ky)) * self->in_w) + kx0;

                                for (int ox = 0; ox < self->out_w; ++ox) {
                                    const float dE_dz = de_row[ox] * dz_row[ox];

                                    for (int k = 0; k < _CONV_BWD_KX_BLOCK; ++k) {
                                        grad[k] += dE_dz * x_base[ox + k];
                                    }
                                }
                            }

                            for (int k = 0; k < _CONV_BWD_KX_BLOCK; ++k) {
                                const int kx    = kx0 + k;
                                const int w_idx = (((o * self->in_c + i) * self->kh + ky) * self->kw) + kx;

                                if (use_momentum) {
                                    V[w_idx] = (self->momentum * V[w_idx]) + (lr * grad[k]);
                                    W[w_idx] -= V[w_idx];
                                } else {
                                    W[w_idx] -= lr * grad[k];
                                }
                            }
                        }

                        // Remaining columns: keep the original single-kx loop.
                        for (int kx = kx0; kx < self->kw; ++kx) {
                            float grad = 0.0f;

                            for (int oy = 0; oy < self->out_h; ++oy) {
                                const float *restrict de_row = dE_dy + ((o * self->out_h + oy) * self->out_w);
                                const float *restrict dz_row = dY_dZ + ((o * self->out_h + oy) * self->out_w);
                                const float *restrict x_row  = X + ((i * self->in_h + (oy + ky)) * self->in_w) + kx;

                                for (int ox = 0; ox < self->out_w; ++ox) {
                                    const float dE_dz = de_row[ox] * dz_row[ox];
                                    grad += dE_dz * x_row[ox];
                                }
                            }

                            const int w_idx = (((o * self->in_c + i) * self->kh + ky) * self->kw) + kx;

                            if (use_momentum) {
                                V[w_idx] = (self->momentum * V[w_idx]) + (lr * grad);
                                W[w_idx] -= V[w_idx];
                            } else {
                                W[w_idx] -= lr * grad;
                            }
                        }
                    }
                }
            }
        } else {
            for (int o = 0; o < self->out_c; ++o) {
                float bias_grad = 0.0f;

                for (int oy = 0; oy < self->out_h; ++oy) {
                    for (int ox = 0; ox < self->out_w; ++ox) {
                        const int t = ((o * self->out_h + oy) * self->out_w) + ox;
                        bias_grad += dE_dy[t] * dY_dZ[t];
                    }
                }

                B[o] -= lr * bias_grad;

                for (int i = 0; i < self->in_c; ++i) {
                    for (int ky = 0; ky < self->kh; ++ky) {
                        for (int kx = 0; kx < self->kw; ++kx) {
                            float grad = 0.0f;

                            for (int oy = 0; oy < self->out_h; ++oy) {
                                const int iy = (oy * self->sh) + ky - self->ph;

                                if ((iy < 0) || (iy >= self->in_h)) {
                                    continue;
                                }

                                for (int ox = 0; ox < self->out_w; ++ox) {
                                    const int ix = (ox * self->sw) + kx - self->pw;

                                    if ((ix < 0) || (ix >= self->in_w)) {
                                        continue;
                                    }

                                    const int   t     = ((o * self->out_h + oy) * self->out_w) + ox;
                                    const int   x_idx = ((i * self->in_h + iy) * self->in_w) + ix;
                                    const float dE_dz = dE_dy[t] * dY_dZ[t];

                                    grad += dE_dz * X[x_idx];
                                }
                            }

                            const int w_idx = (((o * self->in_c + i) * self->kh + ky) * self->kw) + kx;

                            if (use_momentum) {
                                V[w_idx] = (self->momentum * V[w_idx]) + (lr * grad);
                                W[w_idx] -= V[w_idx];
                            } else {
                                W[w_idx] -= lr * grad;
                            }
                        }
                    }
                }
            }
        }

        self->_fwd_done = false;
        self->_err_done = false;
        self->_adj_done = false;
    }
}

/**
 * @brief Validate a convolution layer's configuration and buffer views.
 *
 * @param[in] self  Convolution layer to validate.
 * @return true if and only if every invariant holds.
 */
static bool Check(const struct g_conv_t *self) {
    bool rvalue = self != NULL;

    if (rvalue) {
        const bool dims_ok = (self->in_c > 0) &&  //
                             (self->in_h > 0) &&  //
                             (self->in_w > 0) &&  //
                             (self->out_c > 0) && //
                             (self->kh > 0) &&    //
                             (self->kw > 0) &&    //
                             (self->sh > 0) &&    //
                             (self->sw > 0) &&    //
                             (self->ph >= 0) &&   //
                             (self->pw >= 0);

        rvalue = dims_ok;
    }

    int out_h = 0;
    int out_w = 0;

    if (rvalue) {
        out_h  = _out_dim(self->in_h, self->kh, self->ph, self->sh);
        out_w  = _out_dim(self->in_w, self->kw, self->pw, self->sw);
        rvalue = (out_h > 0) && (out_w > 0);
    }

    if (rvalue) {
        rvalue = _tensor_matches(&self->x, self->in_c, self->in_h, self->in_w);
        rvalue = rvalue && _tensor_matches(&self->z, self->out_c, out_h, out_w);
        rvalue = rvalue && _tensor_matches(&self->y, self->out_c, out_h, out_w);
        rvalue = rvalue && _tensor_matches(&self->dy_dz, self->out_c, out_h, out_w);
        rvalue = rvalue && _tensor_matches(&self->de_dy, self->out_c, out_h, out_w);
    }

    if (rvalue && (self->de_dx.ptr != NULL)) {
        rvalue = _tensor_matches(&self->de_dx, self->in_c, self->in_h, self->in_w);
    }

    if (rvalue) {
        const int w_len = self->out_c * self->in_c * self->kh * self->kw;

        rvalue = (self->w.ptr != NULL) && (self->w.len == w_len);
        rvalue = rvalue && (self->b.ptr != NULL) && (self->b.len == self->out_c);

        if (self->velocity.ptr != NULL) {
            rvalue = rvalue && (self->velocity.len == w_len);
        }
    }

    if (rvalue) {
        rvalue = _af_is_supported(self->af_type);
        rvalue = rvalue && (g_act_func_resolve(self->af_type) != NULL);
    }

    if (rvalue && ((self->af_type == LEAKY_RELU) || (self->af_type == ELU))) {
        rvalue = (self->af_args.ptr != NULL) && (self->af_args.len >= 1);
    }

    if (rvalue) {
        rvalue = isfinite(self->lr) && (self->lr >= 0.0f);
        rvalue = rvalue && isfinite(self->mse) && (self->mse >= 0.0f);

        // momentum / scheduling state
        rvalue = rvalue && isfinite(self->momentum) && (self->momentum >= 0.0f) && (self->momentum < 1.0f);
        rvalue = rvalue && isfinite(self->lr_base) && (self->lr_base >= 0.0f);
        rvalue = rvalue && isfinite(self->lr_decay) && (self->lr_decay > 0.0f) && (self->lr_decay <= 1.0f);
        rvalue = rvalue && isfinite(self->lr_multiplier) && (self->lr_multiplier >= 0.0f);
    }

    if (rvalue) {
        const void *ptrs[10];
        size_t      lens[10];
        int         n = 0;

        ptrs[n] = self->x.ptr;
        lens[n] = _tensor_bytes(&self->x);
        ++n;
        ptrs[n] = self->z.ptr;
        lens[n] = _tensor_bytes(&self->z);
        ++n;
        ptrs[n] = self->y.ptr;
        lens[n] = _tensor_bytes(&self->y);
        ++n;
        ptrs[n] = self->dy_dz.ptr;
        lens[n] = _tensor_bytes(&self->dy_dz);
        ++n;
        ptrs[n] = self->de_dy.ptr;
        lens[n] = _tensor_bytes(&self->de_dy);
        ++n;
        ptrs[n] = self->w.ptr;
        lens[n] = _float_bytes(self->w.len);
        ++n;
        ptrs[n] = self->b.ptr;
        lens[n] = _float_bytes(self->b.len);
        ++n;

        if (self->de_dx.ptr != NULL) {
            ptrs[n] = self->de_dx.ptr;
            lens[n] = _tensor_bytes(&self->de_dx);
            ++n;
        }

        if (self->velocity.ptr != NULL) {
            ptrs[n] = self->velocity.ptr;
            lens[n] = _float_bytes(self->velocity.len);
            ++n;
        }

        if (((self->af_type == LEAKY_RELU) || (self->af_type == ELU)) && (self->af_args.ptr != NULL)) {
            ptrs[n] = self->af_args.ptr;
            lens[n] = _float_bytes(self->af_args.len);
            ++n;
        }

        rvalue = _no_alias(ptrs, lens, n);
    }

    return rvalue;
}

/**
 * @brief Bind a convolution object's function pointers and reset its state.
 *
 * Must be called exactly once before Create/Destroy (or again after Destroy);
 * re-binding a live layer is unsupported.
 *
 * @param[in,out] self  Convolution object to link. NULL is tolerated (no-op).
 */
void g_conv_vtable(g_conv_t *self) {
    if (self != NULL) {
        _unsafe_reset(self);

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
