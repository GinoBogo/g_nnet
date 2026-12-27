/**
 * @file g_cnn.c
 *
 * @brief Composite CNN network: convolution/pooling stages with a dense
 *        g_mlp head.
 *
 * @date December, 2026
 * @author Gino Francesco Bogo
 * @copyright Copyright (c) 2026 Gino Francesco Bogo. MIT License.
 * @version 1.0.0
 */

#include "g_cnn.h"

#include <limits.h> // INT_MAX
#include <math.h>   // isfinite
#include <stddef.h> // NULL
#include <stdint.h> // uintptr_t
#include <string.h> // memcpy

// -----------------------------------------------------------------------------
// SECTION: local types

/**
 * @brief Collect the tensor views and safety state of one stage.
 */
typedef struct _stage_ref_t {
    f_tensor_t *x;
    f_tensor_t *y;
    f_tensor_t *de_dy;
    f_tensor_t *de_dx;
} _stage_ref_t;

/**
 * @brief Byte-range descriptor for one caller-owned stage buffer.
 */
typedef struct _buf_ref_t {
    const void *ptr;
    size_t      bytes;
    int         field;
} _buf_ref_t;

enum {
    _ST_F_OTHER = 0,
    _ST_F_Y
};

#define _STAGE_BUF_MAX 10

// -----------------------------------------------------------------------------
// SECTION: local helpers

/**
 * @brief Reset the runner fields and step flags (function pointers untouched).
 *
 * @param[in,out] self  Runner to reset.
 */
static void _unsafe_reset(g_cnn_t *self) {
    self->stages     = NULL;
    self->stages_len = 0;
    self->pages      = NULL;

    self->_is_safe  = false;
    self->_fwd_done = false;
    self->_err_done = false;
    self->_adj_done = false;
}

/**
 * @brief Collect the tensor views and safety state of one stage.
 *
 * @param[in]  stage  Stage descriptor to inspect.
 * @param[out] ref    Receives the stage tensor views.
 * @return true if @p stage is valid, safe and has a known kind.
 */
static bool _stage_ref(const g_cnn_stage_t *stage, _stage_ref_t *ref) {
    bool rvalue = (stage != NULL) && (ref != NULL);

    ref->x     = NULL;
    ref->y     = NULL;
    ref->de_dy = NULL;
    ref->de_dx = NULL;

    if (rvalue) {
        if ((stage->kind == G_CNN_CONV) && (stage->u.conv != NULL) && stage->u.conv->_is_safe) {
            ref->x     = &stage->u.conv->x;
            ref->y     = &stage->u.conv->y;
            ref->de_dy = &stage->u.conv->de_dy;
            ref->de_dx = &stage->u.conv->de_dx;
        } else if ((stage->kind == G_CNN_POOL) && (stage->u.pool != NULL) && stage->u.pool->_is_safe) {
            ref->x     = &stage->u.pool->x;
            ref->y     = &stage->u.pool->y;
            ref->de_dy = &stage->u.pool->de_dy;
            ref->de_dx = &stage->u.pool->de_dx;
        } else {
            rvalue = false;
        }
    }

    return rvalue;
}

/**
 * @brief Check whether two tensors have the same channel/height/width.
 *
 * @param[in] a  First tensor.
 * @param[in] b  Second tensor.
 * @return true if both are non-NULL and their dimensions match.
 */
static bool _tensor_dims_eq(const f_tensor_t *a, const f_tensor_t *b) {
    return (a != NULL) && (b != NULL) && (a->c == b->c) && (a->h == b->h) && (a->w == b->w);
}

/**
 * @brief Compute the dense head's input gradient from its first page.
 *
 * Mirrors g_layer Step_Errors: dE/dx[i] = sum_j W[j][i] * dE/dz[j], with the
 * exact softmax Jacobian-vector product when the first page is SOFTMAX.
 *
 * @param[in]  page  First dense page.
 * @param[out] out   Output buffer with @c page->x.len floats.
 * @return true on success; false if the page or buffers are inconsistent.
 */
static bool _dense_input_grad(const g_page_t *page, float *out) {
    bool rvalue = (page != NULL) && (out != NULL);

    if (rvalue) {
        const int P = page->y.len;
        const int N = page->x.len;

        rvalue = (P > 0) &&                   //
                 (N > 0) &&                   //
                 (page->de_dy.ptr != NULL) && //
                 (page->dy_dz.ptr != NULL) && //
                 (page->w.ptr != NULL) &&     //
                 (page->y.ptr != NULL);
    }

    if (rvalue) {
        const int  P           = page->y.len;
        const int  N           = page->x.len;
        const bool is_softmax  = page->af_type == SOFTMAX;
        float      softmax_sum = 0.0f;

        if (is_softmax) {
            const float *restrict de = page->de_dy.ptr;
            const float *restrict y  = page->y.ptr;

            for (int j = 0; j < P; ++j) {
                softmax_sum += de[j] * y[j];
            }
        }

        for (int i = 0; i < N; ++i) {
            out[i] = 0.0f;
        }

        const int    w_col  = page->w.col;
        const int    w_row  = page->w.row;
        const float *w_base = page->w.ptr;

        // Preserve f_matrix_row semantics: NULL ptr / non-positive col -> no rows.
        const int rows = ((w_base != NULL) && (w_col > 0) && (w_row > 0)) ? ((w_row < P) ? w_row : P) : 0;

        const float *restrict y_p  = page->y.ptr;
        const float *restrict de_p = page->de_dy.ptr;
        const float *restrict dz_p = page->dy_dz.ptr;
        float *restrict dst        = out;

        for (int j = 0; j < rows; ++j) {
            const float *restrict Wj = w_base + (j * w_col);
            const float dE_dz        = is_softmax ? (y_p[j] * (de_p[j] - softmax_sum)) : (de_p[j] * dz_p[j]);

            for (int i = 0; i < N; ++i) {
                dst[i] += dE_dz * Wj[i];
            }
        }
    }

    return rvalue;
}

/**
 * @brief Check whether a CNN network is at a sample boundary.
 *
 * @param[in] self  Runner to test; may be NULL.
 * @return true if the runner, dense head and every stage are safe and all
 *         step-order flags are clear.
 */
static bool _update_safe(const g_cnn_t *self) {
    bool rvalue = (self != NULL) && self->_is_safe &&                                 //
                  (self->stages != NULL) && (self->stages_len > 0) &&                 //
                  self->dense._is_safe &&                                             //
                  (self->dense.layers.ptr != NULL) && (self->dense.layers.len > 0) && //
                  !self->_fwd_done && !self->_err_done && !self->_adj_done;

    for (int k = 0; rvalue && (k < self->dense.layers.len); ++k) {
        const g_layer_t *layer = &self->dense.layers.ptr[k];

        rvalue = layer->_is_safe && (layer->page != NULL) && //
                 !layer->_fwd_done && !layer->_err_done && !layer->_adj_done;
    }

    for (int k = 0; rvalue && (k < self->stages_len); ++k) {
        const g_cnn_stage_t *stage = &self->stages[k];
        _stage_ref_t         ref;

        rvalue = _stage_ref(stage, &ref);

        if (rvalue) {
            if (stage->kind == G_CNN_CONV) {
                const g_conv_t *conv = stage->u.conv;

                rvalue = conv->_is_safe && //
                         !conv->_fwd_done && !conv->_err_done && !conv->_adj_done;
            } else if (stage->kind == G_CNN_POOL) {
                const g_pool_t *pool = stage->u.pool;

                rvalue = pool->_is_safe && !pool->_fwd_done && !pool->_err_done;
            } else {
                rvalue = false;
            }
        }
    }

    return rvalue;
}

/**
 * @brief Return the total number of weights in a CNN network.
 *
 * Counts convolution-stage @c w and @c b lengths (pool stages contribute 0)
 * plus all dense-head layer weights.
 *
 * @param[in] self  Runner to inspect; may be NULL.
 * @return Total parameter count, or 0 if invalid or the total would overflow
 *         @c int.
 */
static int _weights_count(const g_cnn_t *self) {
    int  rvalue = 0;
    bool valid  = (self != NULL) && self->_is_safe &&                 //
                  (self->stages != NULL) && (self->stages_len > 0) && //
                  self->dense._is_safe &&                             //
                  (self->dense.layers.ptr != NULL) && (self->dense.layers.len > 0);
    int  total  = 0;

    for (int k = 0; valid && (k < self->stages_len); ++k) {
        const g_cnn_stage_t *stage = &self->stages[k];

        if ((stage->kind == G_CNN_CONV) && (stage->u.conv != NULL) &&       //
            stage->u.conv->_is_safe && (stage->u.conv->w.ptr != NULL) &&    //
            (stage->u.conv->b.ptr != NULL) && (stage->u.conv->w.len > 0) && //
            (stage->u.conv->b.len > 0)) {
            const g_conv_t *conv = stage->u.conv;

            if (conv->w.len > (INT_MAX - conv->b.len)) {
                valid = false;
            } else {
                const int lcount = conv->w.len + conv->b.len;

                if (lcount > (INT_MAX - total)) {
                    valid = false;
                } else {
                    total += lcount;
                }
            }
        } else if ((stage->kind == G_CNN_POOL) && (stage->u.pool != NULL) && //
                   stage->u.pool->_is_safe) {
            // pooling layers have no learnable weights
        } else {
            valid = false;
        }
    }

    for (int k = 0; valid && (k < self->dense.layers.len); ++k) {
        const g_layer_t *layer = &self->dense.layers.ptr[k];

        if ((layer->page == NULL) || !layer->_is_safe || //
            (layer->page->w.ptr == NULL) ||              //
            (layer->page->w.row <= 0) || (layer->page->w.col <= 0)) {
            valid = false;
        } else if (layer->page->w.row > (INT_MAX / layer->page->w.col)) {
            valid = false;
        } else {
            const int lcount = layer->page->w.row * layer->page->w.col;

            if (lcount > (INT_MAX - total)) {
                valid = false;
            } else {
                total += lcount;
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

    // clang-format off
    rvalue = _ranges_overlap(ptr , n_bytes , page->x.ptr       , _float_bytes(page->x.len))                          ||
             _ranges_overlap(ptr , n_bytes , page->w.ptr       , _matrix_bytes(page->w.row, page->w.col))            ||
             _ranges_overlap(ptr , n_bytes , page->z.ptr       , _float_bytes(page->z.len))                          ||
             _ranges_overlap(ptr , n_bytes , page->y.ptr       , _float_bytes(page->y.len))                          ||
             _ranges_overlap(ptr , n_bytes , page->dy_dz.ptr   , _float_bytes(page->dy_dz.len))                      ||
             _ranges_overlap(ptr , n_bytes , page->de_dy.ptr   , _float_bytes(page->de_dy.len))                      ||
             _ranges_overlap(ptr , n_bytes , page->velocity.ptr, _matrix_bytes(page->velocity.row, page->velocity.col)) ||
             _ranges_overlap(ptr , n_bytes , page->af_args.ptr , _float_bytes(page->af_args.len));
    // clang-format on

    return rvalue;
}

/**
 * @brief Append a non-empty byte-range descriptor to a stage buffer list.
 *
 * @param[out] bufs   Destination descriptor array.
 * @param[in,out] n   Current entry count; incremented on append.
 * @param[in]  max    Capacity of @p bufs.
 * @param[in]  ptr    Buffer pointer (NULL skips the append).
 * @param[in]  bytes  Buffer byte length (0 skips the append).
 * @param[in]  field  Field tag used to recognize intended aliases.
 */
static void _buf_add(_buf_ref_t *bufs, int *n, int max, const void *ptr, size_t bytes, int field) {
    if ((bufs != NULL) && (n != NULL) && (ptr != NULL) && (bytes > 0) && (*n < max)) {
        bufs[*n].ptr   = ptr;
        bufs[*n].bytes = bytes;
        bufs[*n].field = field;
        (*n)++;
    }
}

/**
 * @brief Collect every non-empty buffer view owned by one CNN stage.
 *
 * Convolution stages contribute all tensors, parameters, momentum, velocity
 * and activation arguments; pooling stages contribute tensors and argmax.
 *
 * @param[in]  stage  Stage descriptor to inspect.
 * @param[out] bufs   Destination descriptor array.
 * @param[in]  max    Capacity of @p bufs.
 * @return Number of descriptors appended.
 */
static int _stage_bufs(const g_cnn_stage_t *stage, _buf_ref_t *bufs, int max) {
    int n = 0;

    if ((stage == NULL) || (bufs == NULL) || (max <= 0)) {
        return 0;
    }

    if ((stage->kind == G_CNN_CONV) && (stage->u.conv != NULL) && stage->u.conv->_is_safe) {
        const g_conv_t *conv = stage->u.conv;

        _buf_add(bufs, &n, max, conv->x.ptr, _tensor_bytes(&conv->x), _ST_F_OTHER);
        _buf_add(bufs, &n, max, conv->z.ptr, _tensor_bytes(&conv->z), _ST_F_OTHER);
        _buf_add(bufs, &n, max, conv->y.ptr, _tensor_bytes(&conv->y), _ST_F_Y);
        _buf_add(bufs, &n, max, conv->dy_dz.ptr, _tensor_bytes(&conv->dy_dz), _ST_F_OTHER);
        _buf_add(bufs, &n, max, conv->de_dy.ptr, _tensor_bytes(&conv->de_dy), _ST_F_OTHER);
        _buf_add(bufs, &n, max, conv->de_dx.ptr, _tensor_bytes(&conv->de_dx), _ST_F_OTHER);
        _buf_add(bufs, &n, max, conv->w.ptr, _float_bytes(conv->w.len), _ST_F_OTHER);
        _buf_add(bufs, &n, max, conv->b.ptr, _float_bytes(conv->b.len), _ST_F_OTHER);
        _buf_add(bufs, &n, max, conv->velocity.ptr, _float_bytes(conv->velocity.len), _ST_F_OTHER);
        _buf_add(bufs, &n, max, conv->af_args.ptr, _float_bytes(conv->af_args.len), _ST_F_OTHER);
    } else if ((stage->kind == G_CNN_POOL) && (stage->u.pool != NULL) && stage->u.pool->_is_safe) {
        const g_pool_t *pool = stage->u.pool;

        _buf_add(bufs, &n, max, pool->x.ptr, _tensor_bytes(&pool->x), _ST_F_OTHER);
        _buf_add(bufs, &n, max, pool->y.ptr, _tensor_bytes(&pool->y), _ST_F_Y);
        _buf_add(bufs, &n, max, pool->de_dy.ptr, _tensor_bytes(&pool->de_dy), _ST_F_OTHER);
        _buf_add(bufs, &n, max, pool->de_dx.ptr, _tensor_bytes(&pool->de_dx), _ST_F_OTHER);

        if ((pool->argmax != NULL) && (pool->in_c > 0) && (pool->out_h > 0) && (pool->out_w > 0)) {
            const size_t bytes = (size_t)pool->in_c * (size_t)pool->out_h * (size_t)pool->out_w * sizeof(int);

            _buf_add(bufs, &n, max, pool->argmax, bytes, _ST_F_OTHER);
        }
    }

    return n;
}

/**
 * @brief Check one stage buffer against all dense page buffers.
 *
 * Only the exact last-stage @c y / first-page @c x alias is permitted when
 * @p allow_x_alias is true; any other byte-range overlap is a conflict.
 *
 * @param[in] buf           Stage buffer descriptor.
 * @param[in] page          Dense page to test.
 * @param[in] allow_x_alias True for the intended last-stage/page0 y/x alias.
 * @return true if @p buf overlaps any page buffer not covered by the alias.
 */
static bool _stage_page_conflict(const _buf_ref_t *buf, const g_page_t *page, bool allow_x_alias) {
    bool rvalue = false;

    if ((buf != NULL) && (page != NULL) && (buf->ptr != NULL) && (buf->bytes > 0)) {
        if (_page_bytes_overlap(buf->ptr, buf->bytes, page)) {
            const bool intended = allow_x_alias && (buf->field == _ST_F_Y) && (page->x.ptr != NULL) && (buf->ptr == page->x.ptr) &&
                                  (buf->bytes == _float_bytes(page->x.len));

            rvalue = !intended;
        }
    }

    return rvalue;
}

/**
 * @brief Validate the caller-owned dense resources for a page array.
 *
 * @param[in] res   Dense resources to validate (may be NULL).
 * @param[in] pages Dense head pages.
 * @return true if and only if the resources are usable for @p pages.
 */
static bool _dense_resources_valid(const g_mlp_resources_t *res, const g_pages_t *pages) {
    bool rvalue = (res != NULL) && (pages != NULL) && (pages->ptr != NULL) && (pages->len > 0);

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
 * @brief Validate the chain, dense resources and create the dense head.
 *
 * Validates the stage/page chain and the caller-owned dense resources before
 * releasing any previous safe configuration, so an invalid re-Create leaves a
 * valid runner intact. It then copies dense_resources into the embedded MLP's
 * resources and creates the dense head. The dense layer/neuron arrays and
 * velocity are never allocated or freed here.
 *
 * @param[in,out] self         Runner to create.
 * @param[in]     stages       Caller-owned, already-created stage array.
 * @param[in]     stages_len   Number of stages.
 * @param[in]     pages        Caller-owned dense head pages.
 * @return true on success; false if validation or dense creation fails.
 */
static bool Create(struct g_cnn_t *self, g_cnn_stage_t *stages, int stages_len, g_pages_t *pages) {
    bool rvalue   = (self != NULL);
    bool released = false;

    if (rvalue) {
        rvalue = (stages != NULL) && (stages_len > 0) && (pages != NULL);
    }

    if (rvalue) {
        rvalue = self->Check(self, stages, stages_len, pages);
    }

    if (rvalue) {
        rvalue = _dense_resources_valid(&self->dense_resources, pages);
    }

    if (rvalue && self->_is_safe) {
        self->Destroy(self); // re-Create: release previous dense configuration
        released = true;
    }

    if (rvalue) {
        self->dense.resources = self->dense_resources;
        rvalue                = self->dense.Create(&self->dense, pages);
    }

    if (rvalue) {
        self->stages     = stages;
        self->stages_len = stages_len;
        self->pages      = pages;
        self->_is_safe   = true;
        self->_fwd_done  = false;
        self->_err_done  = false;
        self->_adj_done  = false;
    } else if (released) {
        self->Destroy(self);
    }

    return rvalue;
}

/**
 * @brief Destroy the dense head and reset the runner without freeing caller memory.
 *
 * Calls the dense MLP Destroy (which resets its layers but does not free the
 * caller-owned layer/neuron arrays or velocity). dense_resources is preserved
 * (caller-owned configuration; re-supply it via g_cnn_vtable if re-linking).
 * Stage objects remain caller-owned and are not destroyed here. Idempotent.
 *
 * @param[in,out] self  Runner to destroy. NULL is tolerated (no-op).
 */
static void Destroy(struct g_cnn_t *self) {
    if (self != NULL) {
        if (self->dense.Destroy != NULL) {
            self->dense.Destroy(&self->dense);
        }

        _unsafe_reset(self);
    }
}

/**
 * @brief Initialize the dense head (which seeds the generator), then stages.
 *
 * @param[in,out] self  Runner to initialize.
 * @param[in]     bias  Bias value passed to every weighted layer.
 * @param[in]     seed  Seed for g_random_seed().
 */
static void Init_Weights_Seeded(struct g_cnn_t *self, float bias, uint32_t seed) {
    if ((self != NULL) && self->_is_safe) {
        self->dense.Init_Weights_Seeded(&self->dense, bias, seed);

        for (int k = 0; k < self->stages_len; ++k) {
            g_cnn_stage_t *stage = &self->stages[k];

            if ((stage->kind == G_CNN_CONV) && (stage->u.conv != NULL) && stage->u.conv->_is_safe) {
                stage->u.conv->Init_Weights(stage->u.conv, bias);
            }
        }
    }
}

/**
 * @brief Randomize every weight using the dense head's time-based seeding.
 *
 * @param[in,out] self  Runner to initialize.
 * @param[in]     bias  Bias value passed to every weighted layer.
 */
static void Init_Weights(struct g_cnn_t *self, float bias) {
    if ((self != NULL) && self->_is_safe) {
        self->dense.Init_Weights(&self->dense, bias);

        for (int k = 0; k < self->stages_len; ++k) {
            g_cnn_stage_t *stage = &self->stages[k];

            if ((stage->kind == G_CNN_CONV) && (stage->u.conv != NULL) && stage->u.conv->_is_safe) {
                stage->u.conv->Init_Weights(stage->u.conv, bias);
            }
        }
    }
}

/**
 * @brief Copy all CNN weights into @p dst.
 *
 * Layout: convolution stages in stage order (each @c w then @c b), then the
 * dense head layers in order (row-major, bias in the last column). Pool stages
 * contribute no values. Allowed mid-sample; requires a safe runner.
 *
 * @param[in]  self   Safe CNN network.
 * @param[out] dst    Destination buffer; must be non-NULL.
 * @param[in]  count  Destination length in floats; must equal the total
 *                    weight count.
 * @return true on success; false on invalid arguments, size mismatch or
 *         unsafe runner/stages/dense head.
 */
static bool Get_Weights(const g_cnn_t *self, float *dst, int count) {
    bool rvalue = (self != NULL) && (dst != NULL) && self->_is_safe;

    if (rvalue) {
        const int expected = _weights_count(self);

        rvalue = (expected > 0) && (count == expected);
    }

    if (rvalue) {
        int offset = 0;

        for (int k = 0; k < self->stages_len; ++k) {
            const g_cnn_stage_t *stage = &self->stages[k];

            if (stage->kind == G_CNN_CONV) {
                const g_conv_t *conv = stage->u.conv;

                memcpy(dst + offset, conv->w.ptr, (size_t)conv->w.len * sizeof(float));
                offset += conv->w.len;

                memcpy(dst + offset, conv->b.ptr, (size_t)conv->b.len * sizeof(float));
                offset += conv->b.len;
            }
        }

        for (int k = 0; k < self->dense.layers.len; ++k) {
            const g_layer_t *layer  = &self->dense.layers.ptr[k];
            const int        lcount = layer->page->w.row * layer->page->w.col;

            memcpy(dst + offset, layer->page->w.ptr, (size_t)lcount * sizeof(float));
            offset += lcount;
        }
    }

    return rvalue;
}

/**
 * @brief Replace all CNN weights in place.
 *
 * Hot weight update: accepted only at a sample boundary. Validates the whole
 * source buffer (exact count, all finite values) before copying into
 * convolution stages and dense head. On success clears the momentum velocity
 * buffers of every weighted layer (convolution stages and dense head). On
 * failure no weights are modified.
 *
 * @param[in,out] self   CNN network to update.
 * @param[in]     src    Source weights (same layout as Get_Weights).
 * @param[in]     count  Source length in floats; must equal the total weight
 *                       count.
 * @return true on success; false on invalid arguments, unsafe point, size
 *         mismatch or non-finite source values.
 */
static bool Set_Weights(g_cnn_t *self, const float *src, int count) {
    bool rvalue = _update_safe(self) && (src != NULL);

    if (rvalue) {
        const int expected = _weights_count(self);

        rvalue = (expected > 0) && (count == expected) && _all_finite(src, count);
    }

    if (rvalue) {
        int offset = 0;

        for (int k = 0; k < self->stages_len; ++k) {
            g_cnn_stage_t *stage = &self->stages[k];

            if (stage->kind == G_CNN_CONV) {
                g_conv_t *conv = stage->u.conv;

                memcpy(conv->w.ptr, src + offset, (size_t)conv->w.len * sizeof(float));
                offset += conv->w.len;

                memcpy(conv->b.ptr, src + offset, (size_t)conv->b.len * sizeof(float));
                offset += conv->b.len;

                float *velocity = conv->velocity.ptr;

                if (velocity != NULL) {
                    for (int i = 0; i < conv->velocity.len; ++i) {
                        velocity[i] = 0.0f;
                    }
                }
            }
        }

        for (int k = 0; k < self->dense.layers.len; ++k) {
            g_layer_t *layer  = &self->dense.layers.ptr[k];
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
 * @brief Run every stage forward in order, then the dense head.
 *
 * @param[in,out] self  Runner to evaluate.
 */
static void Step_Forward(struct g_cnn_t *self) {
    if ((self != NULL) && self->_is_safe) {
        for (int k = 0; k < self->stages_len; ++k) {
            _stage_ref_t ref;

            if (!_stage_ref(&self->stages[k], &ref)) {
                return;
            }

            if (self->stages[k].kind == G_CNN_CONV) {
                self->stages[k].u.conv->Step_Forward(self->stages[k].u.conv);
            } else {
                self->stages[k].u.pool->Step_Forward(self->stages[k].u.pool);
            }
        }

        self->dense.Step_Forward(&self->dense);

        self->_fwd_done = true;
        self->_err_done = false;
        self->_adj_done = false;
    }
}

/**
 * @brief Seed the output gradient, backprop the dense head, then stages.
 *
 * @param[in,out] self             Runner whose error is propagated.
 * @param[in]     actual_outputs   Target vector matching the dense output.
 */
static void Step_Errors(struct g_cnn_t *self, f_vector_t *actual_outputs) {
    if ((self == NULL) || !self->_is_safe || !self->_fwd_done) {
        return;
    }

    if ((actual_outputs == NULL) ||      //
        (actual_outputs->ptr == NULL) || //
        (self->pages == NULL)) {
        return;
    }

    const int L = self->dense.layers.len;

    if ((L <= 0) || (self->pages->ptr == NULL)) {
        return;
    }

    if (self->pages->ptr[L - 1].y.len != actual_outputs->len) {
        return;
    }

    _stage_ref_t last;

    if (!_stage_ref(&self->stages[self->stages_len - 1], &last)) {
        return;
    }

    g_page_t *p0 = &self->pages->ptr[0];

    if ((last.de_dy->ptr == NULL) || (p0->x.len != f_tensor_len(last.y))) {
        return;
    }

    self->dense.Step_Errors(&self->dense, actual_outputs);

    if (!_dense_input_grad(p0, last.de_dy->ptr)) {
        return;
    }

    for (int k = self->stages_len - 1; k >= 0; --k) {
        _stage_ref_t ref;

        if (!_stage_ref(&self->stages[k], &ref)) {
            return;
        }

        if (self->stages[k].kind == G_CNN_CONV) {
            self->stages[k].u.conv->Step_Errors(self->stages[k].u.conv);
        } else {
            self->stages[k].u.pool->Step_Errors(self->stages[k].u.pool);
        }
    }

    self->_err_done = true;
}

/**
 * @brief Adjust the dense head and stage learning rates.
 *
 * The dense head applies its own lr_base * lr_multiplier schedule. Convolution
 * stages with @c lr_base > 0 apply the same schedule before their local
 * heuristic and decay @c lr_multiplier afterwards; stages with @c lr_base == 0
 * keep the legacy heuristic-only behavior.
 *
 * @param[in,out] self  Runner to adjust.
 */
static void Step_Adjust(struct g_cnn_t *self) {
    if ((self != NULL) && self->_is_safe && self->_err_done) {
        self->dense.Step_Adjust(&self->dense);

        for (int k = 0; k < self->stages_len; ++k) {
            if (self->stages[k].kind == G_CNN_CONV) {
                g_conv_t *conv = self->stages[k].u.conv;

                if (conv->lr_base > 0.0f) {
                    conv->lr = conv->lr_base * conv->lr_multiplier;
                }

                conv->Step_Adjust(conv);

                if (conv->lr_base > 0.0f) {
                    conv->lr_multiplier *= conv->lr_decay;
                }
            } else {
                self->stages[k].u.pool->Step_Adjust(self->stages[k].u.pool);
            }
        }

        self->_adj_done = true;
    }
}

/**
 * @brief Apply SGD updates to the dense head, then stages in reverse order.
 *
 * @param[in,out] self  Runner to update.
 */
static void Step_Backward(struct g_cnn_t *self) {
    if ((self != NULL) && self->_is_safe && self->_adj_done) {
        self->dense.Step_Backward(&self->dense);

        for (int k = self->stages_len - 1; k >= 0; --k) {
            if (self->stages[k].kind == G_CNN_CONV) {
                self->stages[k].u.conv->Step_Backward(self->stages[k].u.conv);
            } else {
                self->stages[k].u.pool->Step_Backward(self->stages[k].u.pool);
            }
        }

        self->_fwd_done = false;
        self->_err_done = false;
        self->_adj_done = false;
    }
}

/**
 * @brief Validate forward and backward buffer chaining for a stage stack.
 *
 * @param[in] self        CNN network (dense head's Check validates the pages).
 * @param[in] stages      Stage array.
 * @param[in] stages_len  Number of stages.
 * @param[in] pages       Dense head pages.
 * @return true if every chain invariant holds.
 */
static bool Check(const struct g_cnn_t *self, g_cnn_stage_t *stages, int stages_len, g_pages_t *pages) {
    bool rvalue = (stages != NULL) && (stages_len > 0) && self->dense.Check(&self->dense, pages);

    _stage_ref_t prev      = {NULL, NULL, NULL, NULL};
    bool         have_prev = false;

    for (int k = 0; rvalue && (k < stages_len); ++k) {
        _stage_ref_t cur;

        rvalue = _stage_ref(&stages[k], &cur);

        if (rvalue && have_prev) {
            rvalue = (cur.x->ptr != NULL) && (cur.x->ptr == prev.y->ptr) && _tensor_dims_eq(cur.x, prev.y);
        }

        if (rvalue && have_prev) {
            rvalue = (prev.de_dy->ptr != NULL) &&           //
                     (cur.de_dx->ptr != NULL) &&            //
                     (prev.de_dy->ptr == cur.de_dx->ptr) && //
                     _tensor_dims_eq(prev.de_dy, cur.de_dx);
        }

        if (rvalue) {
            prev      = cur;
            have_prev = true;
        }
    }

    if (rvalue) {
        // No unintended byte-range overlap between distinct stages: only the
        // exact chain aliases y[k] == x[k+1] and de_dy[k] == de_dx[k+1] are
        // allowed. Offset-overlapping stage buffers are rejected.
        for (int i = 0; rvalue && (i < stages_len); ++i) {
            _stage_ref_t ri;

            rvalue = _stage_ref(&stages[i], &ri);

            for (int j = i + 1; rvalue && (j < stages_len); ++j) {
                _stage_ref_t rj;

                rvalue = _stage_ref(&stages[j], &rj);

                if (rvalue) {
                    const f_tensor_t *bi[4] = {ri.x, ri.y, ri.de_dy, ri.de_dx};
                    const f_tensor_t *bj[4] = {rj.x, rj.y, rj.de_dy, rj.de_dx};

                    for (int a = 0; rvalue && (a < 4); ++a) {
                        for (int b = 0; rvalue && (b < 4); ++b) {
                            const bool intended = (j == i + 1) && (((a == 1) && (b == 0)) || ((a == 2) && (b == 3)));

                            if (!intended && _ranges_overlap(bi[a]->ptr, _tensor_bytes(bi[a]), bj[b]->ptr, _tensor_bytes(bj[b]))) {
                                rvalue = false;
                            }
                        }
                    }
                }
            }
        }
    }

    if (rvalue && (pages != NULL) && (pages->ptr != NULL)) {
        // Reject unintended sharing between stage buffers and dense pages:
        // only the exact last-stage y / first-page x alias is permitted.
        const int S = stages_len;
        const int P = pages->len;

        for (int k = 0; rvalue && (k < S); ++k) {
            _buf_ref_t sb[_STAGE_BUF_MAX];
            const int  ns = _stage_bufs(&stages[k], sb, _STAGE_BUF_MAX);

            for (int p = 0; rvalue && (p < P); ++p) {
                const bool allow_alias = (k == (S - 1)) && (p == 0);

                for (int b = 0; rvalue && (b < ns); ++b) {
                    if (_stage_page_conflict(&sb[b], &pages->ptr[p], allow_alias)) {
                        rvalue = false;
                    }
                }
            }
        }
    }

    if (rvalue && have_prev) {
        const int last_len = f_tensor_len(prev.y);

        rvalue = (prev.y->ptr != NULL) && (prev.de_dy->ptr != NULL) && (last_len > 0);
        rvalue = rvalue && (pages->ptr[0].x.ptr == prev.y->ptr);
        rvalue = rvalue && (pages->ptr[0].x.len == last_len);
    }

    return rvalue;
}

/**
 * @brief Bind a CNN network object's function pointers and reset its state.
 *
 * @param[in,out] self  CNN network object to link. NULL is tolerated (no-op).
 */
void g_cnn_vtable(g_cnn_t *self) {
    if (self != NULL) {
        _unsafe_reset(self);
        g_mlp_vtable(&self->dense);

        // vtable re-links: dense_resources is caller-owned configuration and
        // must be re-supplied after re-linking (Destroy preserves it).
        self->dense_resources.layers     = NULL;
        self->dense_resources.neurons    = NULL;
        self->dense_resources.layers_len = 0;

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
