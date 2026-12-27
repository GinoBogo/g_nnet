/**
 * @file g_elman.c
 *
 * @brief Vanilla Elman recurrent layer: forward unrolling, BPTT gradient
 *        computation and caller-owned buffer validation.
 *
 * @date December, 2026
 * @author Gino Francesco Bogo
 * @copyright Copyright (c) 2026 Gino Francesco Bogo. MIT License.
 * @version 1.0.0
 */

#include "g_elman.h"

#include <limits.h> // INT_MAX
#include <math.h>   // expf, fmaxf, fminf, isfinite, sqrtf
#include <stddef.h> // NULL
#include <stdint.h> // uintptr_t, uint32_t
#include <string.h> // memcpy

#include "g_random.h" // g_random_range, g_random_seed

// -----------------------------------------------------------------------------
// SECTION: local helpers

/**
 * @brief Clear an Elman layer object's data fields, views, flags and safety.
 *
 * Function pointers are left untouched. Internal helper of g_elman_vtable()
 * and Destroy().
 *
 * @param[in,out] self  Layer to reset; must be non-NULL.
 */
static void _unsafe_reset(g_elman_t *self) {
    // dimensions
    self->in_size     = 0;
    self->hidden_size = 0;
    self->out_size    = 0;
    self->seq_len     = 0;
    self->active_len  = 0;

    // training configuration
    self->act_h_type = UNKNOWN;
    self->act_y_type = UNKNOWN;
    self->act_h_call = NULL;
    self->act_y_call = NULL;
    self->act_h_args = (g_act_func_args_t){NULL, 0};
    self->act_y_args = (g_act_func_args_t){NULL, 0};

    self->lr              = 0.0f;
    self->lr_base         = 0.0f;
    self->lr_decay        = 1.0f;
    self->lr_multiplier   = 1.0f;
    self->momentum        = 0.0f;
    self->mse             = 0.0f;
    self->samples_trained = 0;

    // parameters
    self->W_ih = (f_matrix_t){NULL, 0, 0};
    self->b_h  = (f_vector_t){NULL, 0};
    self->W_hh = (f_matrix_t){NULL, 0, 0};
    self->W_hy = (f_matrix_t){NULL, 0, 0};
    self->b_y  = (f_vector_t){NULL, 0};

    // gradients
    self->gW_ih = (f_matrix_t){NULL, 0, 0};
    self->gb_h  = (f_vector_t){NULL, 0};
    self->gW_hh = (f_matrix_t){NULL, 0, 0};
    self->gW_hy = (f_matrix_t){NULL, 0, 0};
    self->gb_y  = (f_vector_t){NULL, 0};

    // velocities
    self->vW_ih = (f_matrix_t){NULL, 0, 0};
    self->vb_h  = (f_vector_t){NULL, 0};
    self->vW_hh = (f_matrix_t){NULL, 0, 0};
    self->vW_hy = (f_matrix_t){NULL, 0, 0};
    self->vb_y  = (f_vector_t){NULL, 0};

    // hidden state
    self->h_init = (f_vector_t){NULL, 0};
    self->h_prev = (f_vector_t){NULL, 0};

    // per-step buffers
    self->x     = (f_vector_t){NULL, 0};
    self->a     = (f_vector_t){NULL, 0};
    self->h     = (f_vector_t){NULL, 0};
    self->dh_da = (f_vector_t){NULL, 0};
    self->o     = (f_vector_t){NULL, 0};
    self->y     = (f_vector_t){NULL, 0};
    self->dy_do = (f_vector_t){NULL, 0};
    self->de_dy = (f_vector_t){NULL, 0};
    self->de_dx = (f_vector_t){NULL, 0};

    // BPTT scratch
    self->da = (f_vector_t){NULL, 0};
    self->dh = (f_vector_t){NULL, 0};

    // intrinsic
    self->_is_safe  = false;
    self->_fwd_done = false;
    self->_err_done = false;
    self->_adj_done = false;
    self->_steps    = 0;
}

/**
 * @brief Multiply two positive ints with overflow check.
 *
 * @param[in]  a    First factor (> 0).
 * @param[in]  b    Second factor (> 0).
 * @param[out] out  Product on success.
 * @return true if @p out = a*b fits in int; false otherwise.
 */
static bool _mul_int(int a, int b, int *out) {
    bool rvalue = (out != NULL) && (a > 0) && (b > 0) && (a <= (INT_MAX / b));

    if (rvalue) {
        *out = a * b;
    }

    return rvalue;
}

/**
 * @brief Add two non-negative ints with overflow check.
 *
 * @param[in]  a    First term (>= 0).
 * @param[in]  b    Second term (>= 0).
 * @param[out] out  Sum on success.
 * @return true if @p out = a+b fits in int; false otherwise.
 */
static bool _add_int(int a, int b, int *out) {
    bool rvalue = (out != NULL) && (a >= 0) && (b >= 0) && (a <= (INT_MAX - b));

    if (rvalue) {
        *out = a + b;
    }

    return rvalue;
}

/**
 * @brief Compute the total parameter count (W_ih, b_h, W_hh, W_hy, b_y).
 *
 * @param[in]  self   Elman layer (may be NULL).
 * @param[out] total  Total count on success.
 * @return true if dimensions are positive and the total fits in int.
 */
static bool _weights_total(const g_elman_t *self, int *total) {
    bool rvalue = (self != NULL) && (total != NULL);

    if (rvalue) {
        int n_ih = 0;
        int n_hh = 0;
        int n_hy = 0;
        int sum  = 0;

        rvalue = _mul_int(self->hidden_size, self->in_size, &n_ih) &&     //
                 _mul_int(self->hidden_size, self->hidden_size, &n_hh) && //
                 _mul_int(self->out_size, self->hidden_size, &n_hy) &&    //
                 _add_int(sum, n_ih, &sum) &&                             //
                 _add_int(sum, self->hidden_size, &sum) &&                //
                 _add_int(sum, n_hh, &sum) &&                             //
                 _add_int(sum, n_hy, &sum) &&                             //
                 _add_int(sum, self->out_size, &sum);

        if (rvalue) {
            *total = sum;
        }
    }

    return rvalue;
}

/**
 * @brief Check a vector view matches an expected non-zero length.
 */
static bool _vec_matches(const f_vector_t *vec, int len) {
    return (vec != NULL) && (vec->ptr != NULL) && (vec->len == len);
}

/**
 * @brief Check a matrix view matches expected non-zero dimensions.
 */
static bool _mat_matches(const f_matrix_t *mat, int row, int col) {
    return (mat != NULL) && (mat->ptr != NULL) && (mat->row == row) && (mat->col == col);
}

/**
 * @brief Check an activation type allowed on the hidden path.
 *
 * PRELU (needs learned slopes) and SOFTMAX (needs whole-layer distribution)
 * are not supported for hidden layers.
 */
static bool _af_hidden_supported(g_act_func_type_t af_type) {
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
 * @brief Check an activation type allowed on the output path.
 *
 * Same elementwise set as the hidden path, plus SOFTMAX. PRELU is rejected.
 */
static bool _af_output_supported(g_act_func_type_t af_type) {
    return (af_type == SOFTMAX) || _af_hidden_supported(af_type);
}

/**
 * @brief Check activation argument requirements for a type.
 */
static bool _af_args_ok(g_act_func_type_t af_type, g_act_func_args_t args) {
    bool rvalue = (args.len >= 0);

    switch (af_type) {
        case LEAKY_RELU:
        case ELU: {
            rvalue = (args.ptr != NULL) && (args.len >= 1);
        } break;

        case SOFTMAX: {
            rvalue = (args.ptr != NULL) && (args.len >= 2);
        } break;

        default: {
            // no required arguments
        } break;
    }

    return rvalue;
}

/**
 * @brief Check whether two byte ranges overlap.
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
 * @brief Check that every value in a float buffer is finite.
 */
static bool _all_finite(const float *src, int count) {
    bool rvalue = (src != NULL) && (count > 0);

    for (int i = 0; rvalue && (i < count); ++i) {
        rvalue = isfinite(src[i]);
    }

    return rvalue;
}

/**
 * @brief Check whether an Elman layer is at a sample boundary.
 */
static bool _update_safe(const g_elman_t *self) {
    return (self != NULL) && self->_is_safe && //
           !self->_fwd_done && !self->_err_done && !self->_adj_done;
}

/**
 * @brief Return the number of present velocity buffers (0..5).
 */
static int _velocity_present_count(const g_elman_t *self) {
    int n = 0;

    if (self != NULL) {
        n += (self->vW_ih.ptr != NULL) ? 1 : 0;
        n += (self->vb_h.ptr != NULL) ? 1 : 0;
        n += (self->vW_hh.ptr != NULL) ? 1 : 0;
        n += (self->vW_hy.ptr != NULL) ? 1 : 0;
        n += (self->vb_y.ptr != NULL) ? 1 : 0;
    }

    return n;
}

/**
 * @brief Zero a caller-owned float buffer (no-op when NULL or empty).
 */
static void _zero_floats(float *ptr, int count) {
    if ((ptr != NULL) && (count > 0)) {
        for (int i = 0; i < count; ++i) {
            ptr[i] = 0.0f;
        }
    }
}

/**
 * @brief Zero all gradient accumulators.
 */
static void _zero_grads(g_elman_t *self) {
    if (self != NULL) {
        _zero_floats(self->gW_ih.ptr, self->hidden_size * self->in_size);
        _zero_floats(self->gb_h.ptr, self->hidden_size);
        _zero_floats(self->gW_hh.ptr, self->hidden_size * self->hidden_size);
        _zero_floats(self->gW_hy.ptr, self->out_size * self->hidden_size);
        _zero_floats(self->gb_y.ptr, self->out_size);
    }
}

/**
 * @brief Zero every present velocity buffer.
 */
static void _zero_velocities(g_elman_t *self) {
    if (self != NULL) {
        _zero_floats(self->vW_ih.ptr, self->hidden_size * self->in_size);
        _zero_floats(self->vb_h.ptr, self->hidden_size);
        _zero_floats(self->vW_hh.ptr, self->hidden_size * self->hidden_size);
        _zero_floats(self->vW_hy.ptr, self->out_size * self->hidden_size);
        _zero_floats(self->vb_y.ptr, self->out_size);
    }
}

/**
 * @brief Apply one SGD/momentum update to a parameter block.
 *
 * When @p vel is non-NULL: vel = momentum*vel + lr*grad; param -= vel.
 * Otherwise plain SGD: param -= lr*grad.
 */
static void _update_block(float *param, const float *grad, float *vel, int count, float lr, float momentum) {
    if ((param == NULL) || (grad == NULL) || (count <= 0)) {
        return;
    }

    if (vel != NULL) {
        for (int i = 0; i < count; ++i) {
            vel[i] = (momentum * vel[i]) + (lr * grad[i]);

            param[i] -= vel[i];
        }
    } else {
        for (int i = 0; i < count; ++i) {
            param[i] -= lr * grad[i];
        }
    }
}

/**
 * @brief Return whether an activation prefers He initialization.
 */
static bool _use_he(g_act_func_type_t af_type) {
    switch (af_type) {
        case RELU:
        case LEAKY_RELU:
        case PRELU:
        case SWISH:
        case ELU:
        case GELU:
        case HARD_SWISH: {
            return true;
        } break;

        default: {
            return false;
        } break;
    }
}

/**
 * @brief Return whether every parameter buffer is present.
 */
static bool _weight_ptrs_ok(const g_elman_t *self) {
    return (self != NULL) && (self->W_ih.ptr != NULL) && (self->b_h.ptr != NULL) && //
           (self->W_hh.ptr != NULL) && (self->W_hy.ptr != NULL) && (self->b_y.ptr != NULL);
}

/**
 * @brief Copy a parameter block between flat buffers and Elman views.
 */
static void _copy_out_block(float *dst, const float *src, int *offset, int count) {
    memcpy(dst + (*offset), src, (size_t)count * sizeof(float));
    *offset += count;
}

static void _copy_in_block(float *dst, const float *src, int *offset, int count) {
    memcpy(dst, src + (*offset), (size_t)count * sizeof(float));
    *offset += count;
}

// -----------------------------------------------------------------------------
// SECTION: public API

/**
 * @brief Validate configuration, buffer views, activations and settings.
 *
 * @param[in] self  Elman layer to validate.
 * @return true if and only if every invariant holds.
 */
static bool Check(const struct g_elman_t *self) {
    if (self == NULL) {
        return false;
    }

    bool rvalue = true;

    const bool dims_ok = (self->in_size > 0) && (self->hidden_size > 0) && //
                         (self->out_size > 0) && (self->seq_len > 0);

    rvalue = rvalue && dims_ok;

    int n_ih  = 0;
    int n_hh  = 0;
    int n_hy  = 0;
    int n_ti  = 0;
    int n_th  = 0;
    int n_to  = 0;
    int total = 0;

    if (rvalue) {
        const int I = self->in_size;
        const int H = self->hidden_size;
        const int O = self->out_size;
        const int T = self->seq_len;

        rvalue = _mul_int(H, I, &n_ih) && //
                 _mul_int(H, H, &n_hh) && //
                 _mul_int(O, H, &n_hy) && //
                 _mul_int(T, I, &n_ti) && //
                 _mul_int(T, H, &n_th) && //
                 _mul_int(T, O, &n_to) && //
                 _weights_total(self, &total) && (total > 0);
    }

    if (rvalue) {
        // per-sample step count
        rvalue = (self->active_len >= 1) && (self->active_len <= self->seq_len);
    }

    if (rvalue) {
        const g_act_func_type_t af_h = self->act_h_type;
        const g_act_func_type_t af_y = self->act_y_type;

        rvalue = _af_hidden_supported(af_h) && (g_act_func_resolve(af_h) != NULL);
        rvalue = rvalue && _af_output_supported(af_y) && (g_act_func_resolve(af_y) != NULL);
        rvalue = rvalue && _af_args_ok(af_h, self->act_h_args);
        rvalue = rvalue && _af_args_ok(af_y, self->act_y_args);
    }

    if (rvalue) {
        // parameters and gradient accumulators
        rvalue = _mat_matches(&self->W_ih, self->hidden_size, self->in_size) &&     //
                 _vec_matches(&self->b_h, self->hidden_size) &&                     //
                 _mat_matches(&self->W_hh, self->hidden_size, self->hidden_size) && //
                 _mat_matches(&self->W_hy, self->out_size, self->hidden_size) &&    //
                 _vec_matches(&self->b_y, self->out_size);

        rvalue = rvalue &&                                                           //
                 _mat_matches(&self->gW_ih, self->hidden_size, self->in_size) &&     //
                 _vec_matches(&self->gb_h, self->hidden_size) &&                     //
                 _mat_matches(&self->gW_hh, self->hidden_size, self->hidden_size) && //
                 _mat_matches(&self->gW_hy, self->out_size, self->hidden_size) &&    //
                 _vec_matches(&self->gb_y, self->out_size);
    }

    if (rvalue) {
        // momentum velocities: all five or none; present ones must match shapes
        const int v_count = _velocity_present_count(self);

        rvalue = (v_count == 0) || (v_count == 5);

        if (rvalue && (v_count == 5)) {
            rvalue = _mat_matches(&self->vW_ih, self->hidden_size, self->in_size) &&     //
                     _vec_matches(&self->vb_h, self->hidden_size) &&                     //
                     _mat_matches(&self->vW_hh, self->hidden_size, self->hidden_size) && //
                     _mat_matches(&self->vW_hy, self->out_size, self->hidden_size) &&    //
                     _vec_matches(&self->vb_y, self->out_size);
        }

        rvalue = rvalue && ((self->momentum <= 0.0f) || (v_count == 5));
    }

    if (rvalue) {
        // optional initial hidden state
        if (self->h_init.ptr != NULL) {
            rvalue = (self->h_init.len == self->hidden_size);
        }

        // optional input-gradient view
        if (self->de_dx.ptr != NULL) {
            rvalue = rvalue && (self->de_dx.len == n_ti);
        }

        // working hidden state, per-step buffers and BPTT scratch
        rvalue = rvalue && _vec_matches(&self->h_prev, self->hidden_size);
        rvalue = rvalue && _vec_matches(&self->x, n_ti);
        rvalue = rvalue && _vec_matches(&self->a, n_th);
        rvalue = rvalue && _vec_matches(&self->h, n_th);
        rvalue = rvalue && _vec_matches(&self->dh_da, n_th);
        rvalue = rvalue && _vec_matches(&self->o, n_to);
        rvalue = rvalue && _vec_matches(&self->y, n_to);
        rvalue = rvalue && _vec_matches(&self->dy_do, n_to);
        rvalue = rvalue && _vec_matches(&self->de_dy, n_to);
        rvalue = rvalue && _vec_matches(&self->da, self->hidden_size);
        rvalue = rvalue && _vec_matches(&self->dh, self->hidden_size);
    }

    if (rvalue) {
        // numeric settings
        rvalue = isfinite(self->lr) && (self->lr >= 0.0f);
        rvalue = rvalue && isfinite(self->mse) && (self->mse >= 0.0f);
        rvalue = rvalue && isfinite(self->momentum) && (self->momentum >= 0.0f) && (self->momentum < 1.0f);
        rvalue = rvalue && isfinite(self->lr_base) && (self->lr_base >= 0.0f);
        rvalue = rvalue && isfinite(self->lr_decay) && (self->lr_decay > 0.0f) && (self->lr_decay <= 1.0f);
        rvalue = rvalue && isfinite(self->lr_multiplier) && (self->lr_multiplier >= 0.0f);
        rvalue = rvalue && (self->samples_trained >= 0);
        rvalue = rvalue && (self->act_h_args.len >= 0) && (self->act_y_args.len >= 0);
    }

    if (rvalue) {
        // pairwise range-overlap check among all non-empty caller-owned buffers
        const float *ptrs[36];
        size_t       lens[36];
        int          n = 0;

#define G_ELMAN_ADD_BUF(ptr, cnt)                    \
    do {                                             \
        if (((ptr) != NULL) && ((cnt) > 0)) {        \
            ptrs[n] = (const float *)(ptr);          \
            lens[n] = (size_t)(cnt) * sizeof(float); \
            n++;                                     \
        }                                            \
    } while (0)

        G_ELMAN_ADD_BUF(self->W_ih.ptr, n_ih);
        G_ELMAN_ADD_BUF(self->b_h.ptr, self->hidden_size);
        G_ELMAN_ADD_BUF(self->W_hh.ptr, n_hh);
        G_ELMAN_ADD_BUF(self->W_hy.ptr, n_hy);
        G_ELMAN_ADD_BUF(self->b_y.ptr, self->out_size);

        G_ELMAN_ADD_BUF(self->gW_ih.ptr, n_ih);
        G_ELMAN_ADD_BUF(self->gb_h.ptr, self->hidden_size);
        G_ELMAN_ADD_BUF(self->gW_hh.ptr, n_hh);
        G_ELMAN_ADD_BUF(self->gW_hy.ptr, n_hy);
        G_ELMAN_ADD_BUF(self->gb_y.ptr, self->out_size);

        G_ELMAN_ADD_BUF(self->vW_ih.ptr, n_ih);
        G_ELMAN_ADD_BUF(self->vb_h.ptr, self->hidden_size);
        G_ELMAN_ADD_BUF(self->vW_hh.ptr, n_hh);
        G_ELMAN_ADD_BUF(self->vW_hy.ptr, n_hy);
        G_ELMAN_ADD_BUF(self->vb_y.ptr, self->out_size);

        G_ELMAN_ADD_BUF(self->h_init.ptr, self->hidden_size);
        G_ELMAN_ADD_BUF(self->h_prev.ptr, self->hidden_size);

        G_ELMAN_ADD_BUF(self->x.ptr, n_ti);
        G_ELMAN_ADD_BUF(self->a.ptr, n_th);
        G_ELMAN_ADD_BUF(self->h.ptr, n_th);
        G_ELMAN_ADD_BUF(self->dh_da.ptr, n_th);
        G_ELMAN_ADD_BUF(self->o.ptr, n_to);
        G_ELMAN_ADD_BUF(self->y.ptr, n_to);
        G_ELMAN_ADD_BUF(self->dy_do.ptr, n_to);
        G_ELMAN_ADD_BUF(self->de_dy.ptr, n_to);
        G_ELMAN_ADD_BUF(self->de_dx.ptr, n_ti);

        G_ELMAN_ADD_BUF(self->da.ptr, self->hidden_size);
        G_ELMAN_ADD_BUF(self->dh.ptr, self->hidden_size);

        if (self->act_h_args.ptr != NULL) {
            G_ELMAN_ADD_BUF(self->act_h_args.ptr, self->act_h_args.len);
        }

        if (self->act_y_args.ptr != NULL) {
            G_ELMAN_ADD_BUF(self->act_y_args.ptr, self->act_y_args.len);
        }

#undef G_ELMAN_ADD_BUF

        for (int i = 0; rvalue && (i < n); ++i) {
            for (int j = i + 1; j < n; ++j) {
                if (_ranges_overlap(ptrs[i], lens[i], ptrs[j], lens[j])) {
                    rvalue = false;
                    break;
                }
            }
        }
    }

    return rvalue;
}

/**
 * @brief Randomize all weights from the current RNG stream and set biases.
 *
 * Also zeroes gradient accumulators and present velocities. Does not seed the
 * RNG (callers seed once and initialize one or more layers in sequence).
 *
 * @param[in,out] self  Safe Elman layer.
 * @param[in]     bias  Constant bias written to b_h and b_y.
 */
static void _init_weights(g_elman_t *self, float bias) {
    if ((self != NULL) && self->_is_safe && _weight_ptrs_ok(self)) {
        const int I = self->in_size;
        const int H = self->hidden_size;
        const int O = self->out_size;

        const bool he_h = _use_he(self->act_h_type);
        const bool he_y = _use_he(self->act_y_type);

        const float std_ih = sqrtf(6.0f / (float)(he_h ? I : (I + H)));
        const float std_hh = sqrtf(6.0f / (float)(he_h ? H : (H + H)));
        const float std_hy = sqrtf(6.0f / (float)(he_y ? H : (H + O)));

        for (int j = 0; j < H; ++j) {
            for (int i = 0; i < I; ++i) {
                self->W_ih.ptr[(j * I) + i] = g_random_range(-std_ih, std_ih);
            }
        }

        for (int j = 0; j < H; ++j) {
            self->b_h.ptr[j] = bias;
        }

        for (int j = 0; j < H; ++j) {
            for (int i = 0; i < H; ++i) {
                self->W_hh.ptr[(j * H) + i] = g_random_range(-std_hh, std_hh);
            }
        }

        for (int k = 0; k < O; ++k) {
            for (int j = 0; j < H; ++j) {
                self->W_hy.ptr[(k * H) + j] = g_random_range(-std_hy, std_hy);
            }
        }

        for (int k = 0; k < O; ++k) {
            self->b_y.ptr[k] = bias;
        }

        _zero_grads(self);
        _zero_velocities(self);
    }
}

/**
 * @brief Randomize all weights using an explicit seed.
 *
 * @param[in,out] self  Safe Elman layer.
 * @param[in]     bias  Constant bias written to b_h and b_y.
 * @param[in]     seed  Seed for g_random_seed().
 */
static void Init_Weights_Seeded(struct g_elman_t *self, float bias, uint32_t seed) {
    if ((self != NULL) && self->_is_safe && _weight_ptrs_ok(self)) {
        g_random_seed(seed);
        _init_weights(self, bias);
    }
}

/**
 * @brief Randomize all weights from the ongoing RNG stream.
 *
 * @param[in,out] self  Safe Elman layer.
 * @param[in]     bias  Constant bias written to b_h and b_y.
 */
static void Init_Weights(struct g_elman_t *self, float bias) {
    _init_weights(self, bias);
}

/**
 * @brief Validate the configuration and resolve activation callbacks.
 *
 * On success zeroes gradient accumulators and velocities, clears step-order
 * flags and marks the object safe. On failure invokes Destroy() and returns
 * false. Never allocates or frees memory.
 *
 * @param[in,out] self  Linked Elman layer to create.
 * @return true on success; false if validation fails.
 */
static bool Create(struct g_elman_t *self) {
    bool rvalue = (self != NULL);

    if (rvalue) {
        rvalue = self->Check(self);
    }

    if (rvalue) {
        const g_act_func_alone_call_t call_h = g_act_func_resolve(self->act_h_type);
        const g_act_func_alone_call_t call_y = g_act_func_resolve(self->act_y_type);

        rvalue = (call_h != NULL) && (call_y != NULL);

        if (rvalue) {
            self->act_h_call = call_h;
            self->act_y_call = call_y;
        }
    }

    if (rvalue) {
        _zero_grads(self);
        _zero_velocities(self);

        self->_steps    = 0;
        self->_is_safe  = true;
        self->_fwd_done = false;
        self->_err_done = false;
        self->_adj_done = false;
    } else if (self != NULL) {
        self->Destroy(self);
    }

    return rvalue;
}

/**
 * @brief Reset an Elman layer and clear its views.
 *
 * Buffers are caller-owned and are never freed here. Idempotent.
 *
 * @param[in,out] self  Elman layer to destroy. NULL is tolerated (no-op).
 */
static void Destroy(struct g_elman_t *self) {
    if (self != NULL) {
        _unsafe_reset(self);
    }
}

/**
 * @brief Copy all parameters into @p dst.
 *
 * Layout: W_ih row-major, b_h, W_hh row-major, W_hy row-major, b_y.
 *
 * @param[in]  self   Safe Elman layer.
 * @param[out] dst    Destination buffer.
 * @param[in]  count  Destination length; must equal total parameter count.
 * @return true on success; false otherwise.
 */
static bool Get_Weights(const struct g_elman_t *self, float *dst, int count) {
    bool rvalue = (self != NULL) && (dst != NULL) && self->_is_safe;

    int total = 0;

    if (rvalue) {
        rvalue = _weights_total(self, &total) && (total > 0) && (count == total);
    }

    if (rvalue) {
        rvalue = _weight_ptrs_ok(self);
    }

    if (rvalue) {
        const int n_ih = self->hidden_size * self->in_size;
        const int n_hh = self->hidden_size * self->hidden_size;
        const int n_hy = self->out_size * self->hidden_size;

        int offset = 0;

        _copy_out_block(dst, self->W_ih.ptr, &offset, n_ih);
        _copy_out_block(dst, self->b_h.ptr, &offset, self->hidden_size);
        _copy_out_block(dst, self->W_hh.ptr, &offset, n_hh);
        _copy_out_block(dst, self->W_hy.ptr, &offset, n_hy);
        _copy_out_block(dst, self->b_y.ptr, &offset, self->out_size);
    }

    return rvalue;
}

/**
 * @brief Replace all parameters in place at a sample boundary.
 *
 * @param[in,out] self   Elman layer to update.
 * @param[in]     src    Source buffer (layout as Get_Weights).
 * @param[in]     count  Source length; must equal total parameter count.
 * @return true on success; false otherwise.
 */
static bool Set_Weights(struct g_elman_t *self, const float *src, int count) {
    bool rvalue = _update_safe(self) && (src != NULL);

    int total = 0;

    if (rvalue) {
        rvalue = _weights_total(self, &total) && (total > 0) && (count == total) && _all_finite(src, count);
    }

    if (rvalue) {
        rvalue = _weight_ptrs_ok(self);
    }

    if (rvalue) {
        const int n_ih = self->hidden_size * self->in_size;
        const int n_hh = self->hidden_size * self->hidden_size;
        const int n_hy = self->out_size * self->hidden_size;

        int offset = 0;

        _copy_in_block(self->W_ih.ptr, src, &offset, n_ih);
        _copy_in_block(self->b_h.ptr, src, &offset, self->hidden_size);
        _copy_in_block(self->W_hh.ptr, src, &offset, n_hh);
        _copy_in_block(self->W_hy.ptr, src, &offset, n_hy);
        _copy_in_block(self->b_y.ptr, src, &offset, self->out_size);

        _zero_velocities(self);
    }

    return rvalue;
}

/**
 * @brief Run the forward pass over active_len time steps.
 *
 * @param[in,out] self  Elman layer to evaluate.
 */
static void Step_Forward(struct g_elman_t *self) {
    if ((self == NULL) || !self->_is_safe) {
        return;
    }

    const int I     = self->in_size;
    const int H     = self->hidden_size;
    const int O     = self->out_size;
    const int steps = self->active_len;

    if ((steps < 1) || (steps > self->seq_len)) {
        return;
    }

    const bool buffers_ok = (self->x.ptr != NULL) && (self->a.ptr != NULL) &&          //
                            (self->h.ptr != NULL) && (self->dh_da.ptr != NULL) &&      //
                            (self->o.ptr != NULL) && (self->y.ptr != NULL) &&          //
                            (self->dy_do.ptr != NULL) && (self->h_prev.ptr != NULL) && //
                            (self->W_ih.ptr != NULL) && (self->b_h.ptr != NULL) &&     //
                            (self->W_hh.ptr != NULL) && (self->W_hy.ptr != NULL) &&    //
                            (self->b_y.ptr != NULL) && (self->act_h_call != NULL) &&   //
                            (self->act_y_call != NULL);

    if (!buffers_ok) {
        return;
    }

    if (!_af_args_ok(self->act_h_type, self->act_h_args) || //
        !_af_args_ok(self->act_y_type, self->act_y_args)) {
        return;
    }

    // initial hidden state: h_init or zeros
    if (self->h_init.ptr != NULL) {
        if (self->h_init.len != H) {
            return;
        }

        memcpy(self->h_prev.ptr, self->h_init.ptr, (size_t)H * sizeof(float));
    } else {
        for (int j = 0; j < H; ++j) {
            self->h_prev.ptr[j] = 0.0f;
        }
    }

    for (int t = 0; t < steps; ++t) {
        const float *x_t     = self->x.ptr + ((size_t)t * (size_t)I);
        float       *a_t     = self->a.ptr + ((size_t)t * (size_t)H);
        float       *h_t     = self->h.ptr + ((size_t)t * (size_t)H);
        float       *dh_da_t = self->dh_da.ptr + ((size_t)t * (size_t)H);

        // a_t = W_ih * x_t + W_hh * h_prev + b_h
        for (int j = 0; j < H; ++j) {
            const float *restrict W_ih_row = self->W_ih.ptr + (j * I);
            const float *restrict W_hh_row = self->W_hh.ptr + (j * H);
            const float *restrict x        = x_t;
            const float *restrict h        = self->h_prev.ptr;
            float acc                      = self->b_h.ptr[j];

            for (int i = 0; i < I; ++i) {
                acc += W_ih_row[i] * x[i];
            }

            for (int i = 0; i < H; ++i) {
                acc += W_hh_row[i] * h[i];
            }

            a_t[j] = acc;
        }

        // h_t = act_h(a_t), dh_da_t = act_h'(a_t)
        g_act_func_apply(self->act_h_call, self->act_h_args, a_t, h_t, dh_da_t, H);

        // update previous hidden state
        memcpy(self->h_prev.ptr, h_t, (size_t)H * sizeof(float));

        // o_t = W_hy * h_t + b_y
        float *o_t     = self->o.ptr + ((size_t)t * (size_t)O);
        float *y_t     = self->y.ptr + ((size_t)t * (size_t)O);
        float *dyd_o_t = self->dy_do.ptr + ((size_t)t * (size_t)O);

        for (int k = 0; k < O; ++k) {
            const float *restrict W_hy_row = self->W_hy.ptr + (k * H);
            const float *restrict h        = h_t;
            float acc                      = self->b_y.ptr[k];

            for (int j = 0; j < H; ++j) {
                acc += W_hy_row[j] * h[j];
            }

            o_t[k] = acc;
        }

        // SOFTMAX scratch: ptr[0] = sum_exp, ptr[1] = Z_max
        if (self->act_y_type == SOFTMAX) {
            float z_max = o_t[0];

            for (int k = 1; k < O; ++k) {
                z_max = (o_t[k] > z_max) ? o_t[k] : z_max;
            }

            float sum_exp = 0.0f;

            for (int k = 0; k < O; ++k) {
                sum_exp += expf(o_t[k] - z_max);
            }

            self->act_y_args.ptr[0] = sum_exp;
            self->act_y_args.ptr[1] = z_max;
        }

        // y_t = act_y(o_t), dyd_o_t = act_y'(o_t)
        g_act_func_apply(self->act_y_call, self->act_y_args, o_t, y_t, dyd_o_t, O);
    }

    self->_steps    = steps;
    self->_fwd_done = true;
    self->_err_done = false;
    self->_adj_done = false;
}

/**
 * @brief Compute BPTT gradients and optional input gradients from de_dy.
 *
 * de_dy is read-only here (upstream dE/dy). Gradients are accumulated from
 * scratch and written to the caller-owned g* buffers; de_dx is written when
 * non-NULL. Weights are not modified.
 *
 * @param[in,out] self  Elman layer whose gradients are computed.
 */
static void Step_Errors(struct g_elman_t *self) {
    if ((self == NULL) || !self->_is_safe || !self->_fwd_done) {
        return;
    }

    const int I     = self->in_size;
    const int H     = self->hidden_size;
    const int O     = self->out_size;
    const int steps = self->_steps;

    if ((I <= 0) || (H <= 0) || (O <= 0) || (steps < 1) || (steps > self->seq_len)) {
        return;
    }

    const bool buffers_ok = (self->x.ptr != NULL) && (self->h.ptr != NULL) &&         //
                            (self->dh_da.ptr != NULL) && (self->y.ptr != NULL) &&     //
                            (self->dy_do.ptr != NULL) && (self->de_dy.ptr != NULL) && //
                            (self->da.ptr != NULL) && (self->dh.ptr != NULL) &&       //
                            (self->W_ih.ptr != NULL) && (self->b_h.ptr != NULL) &&    //
                            (self->W_hh.ptr != NULL) && (self->W_hy.ptr != NULL) &&   //
                            (self->b_y.ptr != NULL) && (self->gW_ih.ptr != NULL) &&   //
                            (self->gb_h.ptr != NULL) && (self->gW_hh.ptr != NULL) &&  //
                            (self->gW_hy.ptr != NULL) && (self->gb_y.ptr != NULL);

    if (!buffers_ok) {
        return;
    }

    if ((self->h_init.ptr != NULL) && (self->h_init.len != H)) {
        return;
    }

    if ((self->de_dx.ptr != NULL) && (self->de_dx.len != self->seq_len * I)) {
        return;
    }

    _zero_grads(self);

    // BPTT scratch: da_next carries dE/da_{t+1}; dh_work is the working vector
    float *da_next = self->da.ptr;
    float *dh_work = self->dh.ptr;

    for (int j = 0; j < H; ++j) {
        da_next[j] = 0.0f;
    }

    const bool softmax_out = (self->act_y_type == SOFTMAX);

    for (int t = steps - 1; t >= 0; --t) {
        const float *x_t     = self->x.ptr + ((size_t)t * (size_t)I);
        const float *h_t     = self->h.ptr + ((size_t)t * (size_t)H);
        const float *dh_da_t = self->dh_da.ptr + ((size_t)t * (size_t)H);
        const float *y_t     = self->y.ptr + ((size_t)t * (size_t)O);
        const float *dyd_o_t = self->dy_do.ptr + ((size_t)t * (size_t)O);
        const float *de_t    = self->de_dy.ptr + ((size_t)t * (size_t)O);

        // softmax upstream Jacobian-vector sum (de_dy is read-only)
        float sm_sum = 0.0f;

        if (softmax_out) {
            const float *restrict de = de_t;
            const float *restrict y  = y_t;

            for (int k = 0; k < O; ++k) {
                sm_sum += de[k] * y[k];
            }
        }

        const float *restrict de_p  = de_t;
        const float *restrict y_p   = y_t;
        const float *restrict dyd_p = dyd_o_t;
        const float *restrict h_p   = h_t;
        float *restrict dh_p        = dh_work;

        for (int j = 0; j < H; ++j) {
            dh_p[j] = 0.0f;
        }

        // dE/do_t is derived on the fly so de_dy stays intact
        for (int k = 0; k < O; ++k) {
            const float dE_do  = softmax_out ? (y_p[k] * (de_p[k] - sm_sum)) : (de_p[k] * dyd_p[k]);
            const int   row_hy = k * H;

            self->gb_y.ptr[k] += dE_do;

            const float *restrict W_hy_row = self->W_hy.ptr + row_hy;
            float *restrict gW_hy_row      = self->gW_hy.ptr + row_hy;

            for (int j = 0; j < H; ++j) {
                gW_hy_row[j] += dE_do * h_p[j];
            }

            for (int j = 0; j < H; ++j) {
                dh_p[j] += dE_do * W_hy_row[j];
            }
        }

        // add recurrent contribution W_hh^T * da_{t+1}
        for (int j = 0; j < H; ++j) {
            const float *restrict W_hh_col = self->W_hh.ptr + j;
            const float *restrict da       = da_next;
            float sum                      = 0.0f;

            for (int i = 0; i < H; ++i) {
                sum += W_hh_col[i * H] * da[i];
            }

            dh_p[j] += sum;
        }

        // da_t = dh_t * act_h'(a_t)
        for (int j = 0; j < H; ++j) {
            dh_p[j] *= dh_da_t[j];
        }

        // accumulate hidden-layer gradients
        for (int j = 0; j < H; ++j) {
            const float da_j   = dh_p[j];
            const int   row_ih = j * I;

            self->gb_h.ptr[j] += da_j;

            const float *restrict x_row = x_t;
            float *restrict gW_ih_row   = self->gW_ih.ptr + row_ih;

            for (int i = 0; i < I; ++i) {
                gW_ih_row[i] += da_j * x_row[i];
            }
        }

        // hidden state from the previous step (h_init or zeros for t == 0)
        const float *h_prev_t = NULL;

        if (t > 0) {
            h_prev_t = self->h.ptr + ((size_t)(t - 1) * (size_t)H);
        } else if (self->h_init.ptr != NULL) {
            h_prev_t = self->h_init.ptr;
        }

        if (h_prev_t != NULL) {
            for (int j = 0; j < H; ++j) {
                const float da_j   = dh_p[j];
                const int   row_hh = j * H;

                const float *restrict h_row = h_prev_t;
                float *restrict gW_hh_row   = self->gW_hh.ptr + row_hh;

                for (int i = 0; i < H; ++i) {
                    gW_hh_row[i] += da_j * h_row[i];
                }
            }
        }

        // optional dE/dx_t = W_ih^T * da_t
        if (self->de_dx.ptr != NULL) {
            float *restrict dx_t = self->de_dx.ptr + ((size_t)t * (size_t)I);

            for (int i = 0; i < I; ++i) {
                dx_t[i] = 0.0f;
            }

            for (int j = 0; j < H; ++j) {
                const float *restrict W_ih_row = self->W_ih.ptr + (j * I);
                const float da_j               = dh_p[j];

                for (int i = 0; i < I; ++i) {
                    dx_t[i] += da_j * W_ih_row[i];
                }
            }
        }

        // swap scratch buffers: da_next becomes da_t for the next (earlier) step
        float *tmp = da_next;
        da_next    = dh_work;
        dh_work    = tmp;
    }

    self->_err_done = true;
    self->_adj_done = false;
}

/**
 * @brief Adapt the learning rate from the gradient magnitude heuristic.
 *
 * Updates lr by the same +/- step and [0.0001, 0.1] clamp as g_layer, updates
 * mse and increments samples_trained. The composite owns any lr_base *
 * lr_multiplier schedule and lr_decay handling.
 *
 * @param[in,out] self  Elman layer to adjust.
 */
static void Step_Adjust(struct g_elman_t *self) {
    if ((self == NULL) || !self->_is_safe || !self->_err_done) {
        return;
    }

    const int O     = self->out_size;
    const int steps = self->_steps;

    if ((steps < 1) || (steps > self->seq_len) || (self->de_dy.ptr == NULL)) {
        return;
    }

    const int n = steps * O;

    if (n <= 0) {
        return;
    }

    // mean squared de_dy gradient (heuristic, not the network loss)
    float grad_sq_mean = 0.0f;

    for (int i = 0; i < n; ++i) {
        const float de_dy = self->de_dy.ptr[i];

        grad_sq_mean += de_dy * de_dy;
    }

    grad_sq_mean /= (float)n;

    self->lr += (self->mse > grad_sq_mean) ? -0.0001f : +0.0005f;
    self->lr  = fmaxf(0.0001f, fminf(0.1f, self->lr));
    self->mse = grad_sq_mean;

    self->samples_trained++;
    self->_adj_done = true;
}

/**
 * @brief Apply one SGD/momentum update from the accumulated gradients.
 *
 * @param[in,out] self  Elman layer to update.
 */
static void Step_Backward(struct g_elman_t *self) {
    if ((self == NULL) || !self->_is_safe || !self->_adj_done) {
        return;
    }

    const int I     = self->in_size;
    const int H     = self->hidden_size;
    const int O     = self->out_size;
    const int steps = self->_steps;

    if ((steps < 1) || (steps > self->seq_len)) {
        return;
    }

    if (!_weight_ptrs_ok(self)) {
        return;
    }

    if ((self->gW_ih.ptr == NULL) || (self->gb_h.ptr == NULL) ||  //
        (self->gW_hh.ptr == NULL) || (self->gW_hy.ptr == NULL) || //
        (self->gb_y.ptr == NULL)) {
        return;
    }

    const bool use_momentum = (self->vW_ih.ptr != NULL) && (self->vb_h.ptr != NULL) &&  //
                              (self->vW_hh.ptr != NULL) && (self->vW_hy.ptr != NULL) && //
                              (self->vb_y.ptr != NULL);

    if ((self->momentum > 0.0f) && !use_momentum) {
        return;
    }

    const float lr  = self->lr;
    const float mom = self->momentum;

    const int n_ih = H * I;
    const int n_hh = H * H;
    const int n_hy = O * H;

    _update_block(self->W_ih.ptr, self->gW_ih.ptr, use_momentum ? self->vW_ih.ptr : NULL, n_ih, lr, mom);
    _update_block(self->b_h.ptr, self->gb_h.ptr, use_momentum ? self->vb_h.ptr : NULL, H, lr, mom);
    _update_block(self->W_hh.ptr, self->gW_hh.ptr, use_momentum ? self->vW_hh.ptr : NULL, n_hh, lr, mom);
    _update_block(self->W_hy.ptr, self->gW_hy.ptr, use_momentum ? self->vW_hy.ptr : NULL, n_hy, lr, mom);
    _update_block(self->b_y.ptr, self->gb_y.ptr, use_momentum ? self->vb_y.ptr : NULL, O, lr, mom);

    _zero_grads(self);

    self->_fwd_done = false;
    self->_err_done = false;
    self->_adj_done = false;
}

/**
 * @brief Bind an Elman layer object's function pointers and reset its state.
 *
 * @param[in,out] self  Elman layer object to link. NULL is tolerated (no-op).
 */
void g_elman_vtable(g_elman_t *self) {
    if (self != NULL) {
        _unsafe_reset(self);

        self->Create              = Create;
        self->Destroy             = Destroy;
        self->Init_Weights        = Init_Weights;
        self->Init_Weights_Seeded = Init_Weights_Seeded;
        self->Get_Weights         = Get_Weights;
        self->Set_Weights         = Set_Weights;
        self->Step_Forward        = Step_Forward;
        self->Step_Errors         = Step_Errors;
        self->Step_Adjust         = Step_Adjust;
        self->Step_Backward       = Step_Backward;
        self->Check               = Check;
    }
}

// -----------------------------------------------------------------------------
// End of File
