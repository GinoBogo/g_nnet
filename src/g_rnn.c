/**
 * @file g_rnn.c
 *
 * @brief Composite RNN network: stacked Elman layers with an optional dense
 *        g_mlp head.
 *
 * @date December, 2026
 * @author Gino Francesco Bogo
 * @copyright Copyright (c) 2026 Gino Francesco Bogo. MIT License.
 * @version 1.0.0
 */

#include "g_rnn.h"

#include <limits.h> // INT_MAX
#include <math.h>   // isfinite
#include <stddef.h> // NULL
#include <stdint.h> // uintptr_t
#include <string.h> // memcpy
#include <time.h>   // time

// -----------------------------------------------------------------------------
// SECTION: local types

typedef struct _buf_ref_t {
    const void *ptr;
    size_t      len;
    int         field;
} _buf_ref_t;

enum {
    _EL_F_W_IH = 0,
    _EL_F_B_H,
    _EL_F_W_HH,
    _EL_F_W_HY,
    _EL_F_B_Y,
    _EL_F_GW_IH,
    _EL_F_GB_H,
    _EL_F_GW_HH,
    _EL_F_GW_HY,
    _EL_F_GB_Y,
    _EL_F_VW_IH,
    _EL_F_VB_H,
    _EL_F_VW_HH,
    _EL_F_VW_HY,
    _EL_F_VB_Y,
    _EL_F_H_INIT,
    _EL_F_H_PREV,
    _EL_F_X,
    _EL_F_A,
    _EL_F_H,
    _EL_F_DH_DA,
    _EL_F_O,
    _EL_F_Y,
    _EL_F_DY_DO,
    _EL_F_DE_DY,
    _EL_F_DE_DX,
    _EL_F_DA,
    _EL_F_DH,
    _EL_F_ACT_H_ARGS,
    _EL_F_ACT_Y_ARGS
};

enum {
    _PG_F_X = 0,
    _PG_F_W,
    _PG_F_Z,
    _PG_F_Y,
    _PG_F_DY_DZ,
    _PG_F_DE_DY,
    _PG_F_VELOCITY,
    _PG_F_AF_ARGS
};

#define _BUF_MAX      40
#define _PAGE_BUF_MAX 8

// -----------------------------------------------------------------------------
// SECTION: local helpers

/**
 * @brief Reset the runner's views and step flags (function pointers and
 *        caller-owned configuration remain untouched).
 */
static void _unsafe_reset(g_rnn_t *self) {
    self->layers     = NULL;
    self->layers_len = 0;
    self->pages      = NULL;

    self->_is_safe  = false;
    self->_fwd_done = false;
    self->_err_done = false;
    self->_adj_done = false;
}

/**
 * @brief Multiply two positive ints with overflow check.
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
 */
static bool _add_int(int a, int b, int *out) {
    bool rvalue = (out != NULL) && (a >= 0) && (b >= 0) && (a <= (INT_MAX - b));

    if (rvalue) {
        *out = a + b;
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
 * @brief Return the byte length of a float buffer.
 */
static size_t _float_bytes(size_t len) {
    return (len > 0) ? (len * sizeof(float)) : 0;
}

/**
 * @brief Return the byte length of a matrix float buffer (0 if invalid).
 */
static size_t _matrix_bytes(const f_matrix_t *mat) {
    if ((mat == NULL) || (mat->ptr == NULL) || (mat->row <= 0) || (mat->col <= 0)) {
        return 0;
    }

    return _float_bytes((size_t)mat->row * (size_t)mat->col);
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
 * @brief Check whether a buffer range overlaps any page float buffer.
 */
static bool _page_bytes_overlap(const void *ptr, size_t n_bytes, const g_page_t *page) {
    if ((ptr == NULL) || (n_bytes == 0) || (page == NULL)) {
        return false;
    }

    bool rvalue = false;

    rvalue = rvalue || _ranges_overlap(ptr, n_bytes, page->x.ptr, _float_bytes((size_t)(page->x.len > 0 ? page->x.len : 0)));
    rvalue = rvalue || _ranges_overlap(ptr, n_bytes, page->w.ptr, _matrix_bytes(&page->w));
    rvalue = rvalue || _ranges_overlap(ptr, n_bytes, page->z.ptr, _float_bytes((size_t)(page->z.len > 0 ? page->z.len : 0)));
    rvalue = rvalue || _ranges_overlap(ptr, n_bytes, page->y.ptr, _float_bytes((size_t)(page->y.len > 0 ? page->y.len : 0)));
    rvalue = rvalue || _ranges_overlap(ptr, n_bytes, page->dy_dz.ptr, _float_bytes((size_t)(page->dy_dz.len > 0 ? page->dy_dz.len : 0)));
    rvalue = rvalue || _ranges_overlap(ptr, n_bytes, page->de_dy.ptr, _float_bytes((size_t)(page->de_dy.len > 0 ? page->de_dy.len : 0)));
    rvalue = rvalue || _ranges_overlap(ptr, n_bytes, page->velocity.ptr, _matrix_bytes(&page->velocity));
    rvalue =
        rvalue || _ranges_overlap(ptr, n_bytes, page->af_args.ptr, _float_bytes((size_t)(page->af_args.len > 0 ? page->af_args.len : 0)));

    return rvalue;
}

/**
 * @brief Validate the caller-owned dense resources for a page array.
 */
static bool _dense_resources_valid(const g_mlp_resources_t *res, const g_pages_t *pages) {
    bool rvalue = (res != NULL) && (pages != NULL) && (pages->ptr != NULL) && (pages->len > 1);

    if (rvalue) {
        rvalue = (res->layers != NULL) && (res->neurons != NULL) && (res->layers_len == pages->len);
    }

    if (rvalue) {
        const size_t layer_bytes = (size_t)res->layers_len * sizeof(g_layer_t);

        for (int k = 0; rvalue && (k < res->layers_len); ++k) {
            const g_neurons_t *neurons = &res->neurons[k];
            const g_page_t    *page    = &pages->ptr[k];

            rvalue = !_page_bytes_overlap(res->layers, layer_bytes, page);

            if (rvalue) {
                rvalue = (neurons->ptr != NULL) && (neurons->len == page->y.len);
            }

            if (rvalue && (neurons->ptr != NULL) && (neurons->len > 0)) {
                rvalue = !_page_bytes_overlap(neurons->ptr, (size_t)neurons->len * sizeof(g_neuron_t), page);
            }
        }
    }

    return rvalue;
}

/**
 * @brief Compute the dense head's input gradient from its first page.
 *
 * Mirrors g_layer Step_Errors: dE/dx[i] = sum_j W[j][i] * dE/dz[j], with the
 * exact softmax Jacobian-vector product when the first page is SOFTMAX.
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
 * @brief Check whether a dense page is ready for _dense_input_grad().
 */
static bool _dense_input_precheck(const g_page_t *page, const g_elman_t *last) {
    return (page != NULL) && (last != NULL) &&                                //
           (page->x.ptr != NULL) && (page->x.len > 0) &&                      //
           (page->y.ptr != NULL) && (page->y.len > 0) &&                      //
           (page->w.ptr != NULL) && (page->w.row > 0) && (page->w.col > 0) && //
           (page->dy_dz.ptr != NULL) && (page->de_dy.ptr != NULL) &&          //
           (last->y.ptr != NULL) && (last->de_dy.ptr != NULL) &&              //
           (page->x.len == last->y.len) && (last->de_dy.len == last->y.len);
}

/**
 * @brief Append a non-empty float buffer descriptor.
 */
static void _buf_add(_buf_ref_t *bufs, int *n, int max, const void *ptr, size_t floats, int field) {
    if ((bufs != NULL) && (n != NULL) && (ptr != NULL) && (floats > 0) && (*n < max)) {
        bufs[*n].ptr   = ptr;
        bufs[*n].len   = floats * sizeof(float);
        bufs[*n].field = field;
        (*n)++;
    }
}

/**
 * @brief Collect every non-empty buffer owned by one Elman layer view.
 */
static int _layer_bufs(const g_elman_t *layer, _buf_ref_t *bufs, int max) {
    int n = 0;

    if ((layer == NULL) || (bufs == NULL) || (max <= 0)) {
        return 0;
    }

    const size_t I = (layer->in_size > 0) ? (size_t)layer->in_size : 0;
    const size_t H = (layer->hidden_size > 0) ? (size_t)layer->hidden_size : 0;
    const size_t O = (layer->out_size > 0) ? (size_t)layer->out_size : 0;
    const size_t T = (layer->seq_len > 0) ? (size_t)layer->seq_len : 0;

    _buf_add(bufs, &n, max, layer->W_ih.ptr, H * I, _EL_F_W_IH);
    _buf_add(bufs, &n, max, layer->b_h.ptr, H, _EL_F_B_H);
    _buf_add(bufs, &n, max, layer->W_hh.ptr, H * H, _EL_F_W_HH);
    _buf_add(bufs, &n, max, layer->W_hy.ptr, O * H, _EL_F_W_HY);
    _buf_add(bufs, &n, max, layer->b_y.ptr, O, _EL_F_B_Y);

    _buf_add(bufs, &n, max, layer->gW_ih.ptr, H * I, _EL_F_GW_IH);
    _buf_add(bufs, &n, max, layer->gb_h.ptr, H, _EL_F_GB_H);
    _buf_add(bufs, &n, max, layer->gW_hh.ptr, H * H, _EL_F_GW_HH);
    _buf_add(bufs, &n, max, layer->gW_hy.ptr, O * H, _EL_F_GW_HY);
    _buf_add(bufs, &n, max, layer->gb_y.ptr, O, _EL_F_GB_Y);

    _buf_add(bufs, &n, max, layer->vW_ih.ptr, H * I, _EL_F_VW_IH);
    _buf_add(bufs, &n, max, layer->vb_h.ptr, H, _EL_F_VB_H);
    _buf_add(bufs, &n, max, layer->vW_hh.ptr, H * H, _EL_F_VW_HH);
    _buf_add(bufs, &n, max, layer->vW_hy.ptr, O * H, _EL_F_VW_HY);
    _buf_add(bufs, &n, max, layer->vb_y.ptr, O, _EL_F_VB_Y);

    _buf_add(bufs, &n, max, layer->h_init.ptr, H, _EL_F_H_INIT);
    _buf_add(bufs, &n, max, layer->h_prev.ptr, H, _EL_F_H_PREV);

    _buf_add(bufs, &n, max, layer->x.ptr, T * I, _EL_F_X);
    _buf_add(bufs, &n, max, layer->a.ptr, T * H, _EL_F_A);
    _buf_add(bufs, &n, max, layer->h.ptr, T * H, _EL_F_H);
    _buf_add(bufs, &n, max, layer->dh_da.ptr, T * H, _EL_F_DH_DA);
    _buf_add(bufs, &n, max, layer->o.ptr, T * O, _EL_F_O);
    _buf_add(bufs, &n, max, layer->y.ptr, T * O, _EL_F_Y);
    _buf_add(bufs, &n, max, layer->dy_do.ptr, T * O, _EL_F_DY_DO);
    _buf_add(bufs, &n, max, layer->de_dy.ptr, T * O, _EL_F_DE_DY);
    _buf_add(bufs, &n, max, layer->de_dx.ptr, T * I, _EL_F_DE_DX);

    _buf_add(bufs, &n, max, layer->da.ptr, H, _EL_F_DA);
    _buf_add(bufs, &n, max, layer->dh.ptr, H, _EL_F_DH);

    if ((layer->act_h_args.ptr != NULL) && (layer->act_h_args.len > 0)) {
        _buf_add(bufs, &n, max, layer->act_h_args.ptr, (size_t)layer->act_h_args.len, _EL_F_ACT_H_ARGS);
    }

    if ((layer->act_y_args.ptr != NULL) && (layer->act_y_args.len > 0)) {
        _buf_add(bufs, &n, max, layer->act_y_args.ptr, (size_t)layer->act_y_args.len, _EL_F_ACT_Y_ARGS);
    }

    return n;
}

/**
 * @brief Collect every non-empty buffer owned by one page view.
 */
static int _page_bufs(const g_page_t *page, _buf_ref_t *bufs, int max) {
    int n = 0;

    if ((page == NULL) || (bufs == NULL) || (max <= 0)) {
        return 0;
    }

    _buf_add(bufs, &n, max, page->x.ptr, (page->x.len > 0) ? (size_t)page->x.len : 0, _PG_F_X);
    _buf_add(
        bufs, &n, max, page->w.ptr, ((page->w.row > 0) && (page->w.col > 0)) ? ((size_t)page->w.row * (size_t)page->w.col) : 0, _PG_F_W);
    _buf_add(bufs, &n, max, page->z.ptr, (page->z.len > 0) ? (size_t)page->z.len : 0, _PG_F_Z);
    _buf_add(bufs, &n, max, page->y.ptr, (page->y.len > 0) ? (size_t)page->y.len : 0, _PG_F_Y);
    _buf_add(bufs, &n, max, page->dy_dz.ptr, (page->dy_dz.len > 0) ? (size_t)page->dy_dz.len : 0, _PG_F_DY_DZ);
    _buf_add(bufs, &n, max, page->de_dy.ptr, (page->de_dy.len > 0) ? (size_t)page->de_dy.len : 0, _PG_F_DE_DY);
    _buf_add(bufs,
             &n,
             max,
             page->velocity.ptr,
             ((page->velocity.row > 0) && (page->velocity.col > 0)) ? ((size_t)page->velocity.row * (size_t)page->velocity.col) : 0,
             _PG_F_VELOCITY);
    _buf_add(bufs, &n, max, page->af_args.ptr, (page->af_args.len > 0) ? (size_t)page->af_args.len : 0, _PG_F_AF_ARGS);

    return n;
}

/**
 * @brief Check whether two layers overlap beyond intended chain aliases.
 */
static bool _layer_conflict(const _buf_ref_t *a, int na, const _buf_ref_t *b, int nb, bool adjacent) {
    for (int i = 0; i < na; ++i) {
        for (int j = 0; j < nb; ++j) {
            if (!_ranges_overlap(a[i].ptr, a[i].len, b[j].ptr, b[j].len)) {
                continue;
            }

            bool intended = false;

            if (adjacent && (a[i].field == _EL_F_Y) && (b[j].field == _EL_F_X) && //
                (a[i].ptr == b[j].ptr) && (a[i].len == b[j].len)) {
                intended = true;
            }

            if (adjacent && (a[i].field == _EL_F_DE_DY) && (b[j].field == _EL_F_DE_DX) && //
                (a[i].ptr == b[j].ptr) && (a[i].len == b[j].len)) {
                intended = true;
            }

            if (!intended) {
                return true;
            }
        }
    }

    return false;
}

/**
 * @brief Check whether two pages overlap beyond the intended y->x chain alias.
 */
static bool _page_conflict(const _buf_ref_t *a, int na, const _buf_ref_t *b, int nb, bool adjacent) {
    for (int i = 0; i < na; ++i) {
        for (int j = 0; j < nb; ++j) {
            if (!_ranges_overlap(a[i].ptr, a[i].len, b[j].ptr, b[j].len)) {
                continue;
            }

            bool intended = false;

            if (adjacent && (a[i].field == _PG_F_Y) && (b[j].field == _PG_F_X) && //
                (a[i].ptr == b[j].ptr) && (a[i].len == b[j].len)) {
                intended = true;
            }

            if (!intended) {
                return true;
            }
        }
    }

    return false;
}

/**
 * @brief Check whether a layer and a page overlap beyond the dense input alias.
 */
static bool _layer_page_conflict(const _buf_ref_t *lay, int nlay, const _buf_ref_t *pg, int npg, bool allow_alias) {
    for (int i = 0; i < nlay; ++i) {
        for (int j = 0; j < npg; ++j) {
            if (!_ranges_overlap(lay[i].ptr, lay[i].len, pg[j].ptr, pg[j].len)) {
                continue;
            }

            bool intended = false;

            if (allow_alias && (lay[i].field == _EL_F_Y) && (pg[j].field == _PG_F_X) && //
                (lay[i].ptr == pg[j].ptr) && (lay[i].len == pg[j].len)) {
                intended = true;
            }

            if (!intended) {
                return true;
            }
        }
    }

    return false;
}

/**
 * @brief Count one Elman layer's weights with overflow checks.
 */
static bool _layer_weight_count(const g_elman_t *layer, int *out) {
    bool rvalue = (layer != NULL) && (out != NULL) && layer->_is_safe &&    //
                  (layer->W_ih.ptr != NULL) && (layer->b_h.ptr != NULL) &&  //
                  (layer->W_hh.ptr != NULL) && (layer->W_hy.ptr != NULL) && //
                  (layer->b_y.ptr != NULL) && (layer->in_size > 0) &&       //
                  (layer->hidden_size > 0) && (layer->out_size > 0);

    if (rvalue) {
        int n_ih = 0;
        int n_hh = 0;
        int n_hy = 0;
        int sum  = 0;

        rvalue = _mul_int(layer->hidden_size, layer->in_size, &n_ih) &&     //
                 _mul_int(layer->hidden_size, layer->hidden_size, &n_hh) && //
                 _mul_int(layer->out_size, layer->hidden_size, &n_hy) &&    //
                 _add_int(sum, n_ih, &sum) &&                               //
                 _add_int(sum, layer->hidden_size, &sum) &&                 //
                 _add_int(sum, n_hh, &sum) &&                               //
                 _add_int(sum, n_hy, &sum) &&                               //
                 _add_int(sum, layer->out_size, &sum);

        if (rvalue) {
            *out = sum;
        }
    }

    return rvalue;
}

/**
 * @brief Return the total number of weights in the composite.
 */
static int _weights_count(const g_rnn_t *self) {
    int  rvalue = 0;
    bool valid  = (self != NULL) && self->_is_safe && (self->layers != NULL) && (self->layers_len > 0);
    int  total  = 0;

    for (int k = 0; valid && (k < self->layers_len); ++k) {
        int lcount = 0;

        if (!_layer_weight_count(&self->layers[k], &lcount) || (lcount > (INT_MAX - total))) {
            valid = false;
        } else {
            total += lcount;
        }
    }

    if (valid && (self->pages != NULL)) {
        valid = self->dense._is_safe && (self->dense.layers.ptr != NULL) && (self->dense.layers.len > 0);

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
    }

    if (valid) {
        rvalue = total;
    }

    return rvalue;
}

/**
 * @brief Check whether the composite and all owned sub-objects are at a sample
 *        boundary.
 */
static bool _update_safe(const g_rnn_t *self) {
    bool rvalue = (self != NULL) && self->_is_safe && (self->layers != NULL) && //
                  (self->layers_len > 0) && !self->_fwd_done &&                 //
                  !self->_err_done && !self->_adj_done;

    for (int k = 0; rvalue && (k < self->layers_len); ++k) {
        const g_elman_t *layer = &self->layers[k];

        rvalue = layer->_is_safe && !layer->_fwd_done && //
                 !layer->_err_done && !layer->_adj_done;
    }

    if (rvalue && (self->pages != NULL)) {
        rvalue = self->dense._is_safe && (self->dense.layers.ptr != NULL) && (self->dense.layers.len > 0);

        for (int k = 0; rvalue && (k < self->dense.layers.len); ++k) {
            const g_layer_t *layer = &self->dense.layers.ptr[k];

            rvalue = layer->_is_safe && (layer->page != NULL) && !layer->_fwd_done && //
                     !layer->_err_done && !layer->_adj_done;
        }
    }

    return rvalue;
}

// -----------------------------------------------------------------------------
// SECTION: public API

/**
 * @brief Validate the chain, mode configuration and dense pages.
 */
static bool Check(const struct g_rnn_t *self, g_elman_t *layers, int layers_len, g_pages_t *pages) {
    bool rvalue = (self != NULL) && (layers != NULL) && (layers_len >= 1);

    // Validate every layer and common seq_len
    for (int k = 0; rvalue && (k < layers_len); ++k) {
        const g_elman_t *layer = &layers[k];

        rvalue = layer->_is_safe && (layer->Check != NULL) && layer->Check(layer);

        if (rvalue && (k > 0)) {
            rvalue = (layer->seq_len == layers[0].seq_len);
        }
    }

    if (rvalue) {
        const int seq_len = layers[0].seq_len;

        rvalue = (seq_len > 0) && (self->active_len >= 1) && (self->active_len <= seq_len);
    }

    // Consecutive layer chaining (forward x/y and backward de_dx/de_dy)
    for (int k = 1; rvalue && (k < layers_len); ++k) {
        const g_elman_t *prev = &layers[k - 1];
        const g_elman_t *cur  = &layers[k];

        rvalue = (cur->in_size == prev->out_size) &&                                             //
                 (cur->x.ptr != NULL) && (prev->y.ptr != NULL) && (cur->x.ptr == prev->y.ptr) && //
                 (cur->x.len == prev->y.len) &&                                                  //
                 (cur->de_dx.ptr != NULL) && (prev->de_dy.ptr != NULL) &&                        //
                 (cur->de_dx.ptr == prev->de_dy.ptr) &&                                          //
                 (cur->de_dx.len == prev->de_dy.len);
    }

    // Reject unintended buffer sharing across distinct layers
    if (rvalue) {
        for (int k0 = 0; rvalue && (k0 < layers_len); ++k0) {
            _buf_ref_t b0[_BUF_MAX];
            const int  n0 = _layer_bufs(&layers[k0], b0, _BUF_MAX);

            for (int k1 = k0 + 1; rvalue && (k1 < layers_len); ++k1) {
                _buf_ref_t b1[_BUF_MAX];
                const int  n1 = _layer_bufs(&layers[k1], b1, _BUF_MAX);

                if (_layer_conflict(b0, n0, b1, n1, (k1 == k0 + 1))) {
                    rvalue = false;
                }
            }
        }
    }

    if (rvalue) {
        if (pages == NULL) {
            // RNN-only mode
            rvalue = (self->loss_type == LOSS_MSE) || (self->loss_type == LOSS_CROSS_ENTROPY);
        } else {
            // Dense-head mode
            rvalue = (pages->ptr != NULL) && (pages->len > 1) && //
                     (self->dense.Check != NULL) && (self->dense.Create != NULL);

            if (rvalue) {
                rvalue = self->dense.Check(&self->dense, pages);
            }

            if (rvalue) {
                rvalue = _dense_resources_valid(&self->dense_resources, pages);
            }

            if (rvalue) {
                const g_elman_t *last = &layers[layers_len - 1];

                rvalue = (last->y.ptr != NULL) && (last->y.len > 0) && //
                         (pages->ptr[0].x.ptr == last->y.ptr) &&       //
                         (pages->ptr[0].x.len == last->y.len) &&       //
                         (self->active_len == layers[0].seq_len);

                int expected_len = 0;
                rvalue           = rvalue && _mul_int(last->seq_len, last->out_size, &expected_len) && //
                                   (expected_len > 0) && (last->y.len == expected_len);
            }

            // Reject unintended cross-page buffer sharing (beyond y[k]/x[k+1])
            if (rvalue) {
                const int P = pages->len;

                for (int p0 = 0; rvalue && (p0 < P); ++p0) {
                    _buf_ref_t pb0[_PAGE_BUF_MAX];
                    const int  np0 = _page_bufs(&pages->ptr[p0], pb0, _PAGE_BUF_MAX);

                    for (int p1 = p0 + 1; rvalue && (p1 < P); ++p1) {
                        _buf_ref_t pb1[_PAGE_BUF_MAX];
                        const int  np1 = _page_bufs(&pages->ptr[p1], pb1, _PAGE_BUF_MAX);

                        if (_page_conflict(pb0, np0, pb1, np1, (p1 == p0 + 1))) {
                            rvalue = false;
                        }
                    }
                }
            }

            // Reject unintended sharing between RNN layers and dense pages
            if (rvalue) {
                const int L = layers_len;
                const int P = pages->len;

                for (int k = 0; rvalue && (k < L); ++k) {
                    _buf_ref_t lb[_BUF_MAX];
                    const int  nl = _layer_bufs(&layers[k], lb, _BUF_MAX);

                    for (int p = 0; rvalue && (p < P); ++p) {
                        _buf_ref_t pb[_PAGE_BUF_MAX];
                        const int  np    = _page_bufs(&pages->ptr[p], pb, _PAGE_BUF_MAX);
                        const bool allow = (k == (L - 1)) && (p == 0);

                        if (_layer_page_conflict(lb, nl, pb, np, allow)) {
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
 * @brief Validate the chain/pages and create the embedded dense head.
 */
static bool Create(struct g_rnn_t *self, g_elman_t *layers, int layers_len, g_pages_t *pages) {
    bool rvalue = (self != NULL) && (self->Check != NULL);

    if (rvalue) {
        rvalue = (layers != NULL) && (layers_len >= 1);
    }

    if (rvalue && (pages != NULL)) {
        rvalue = (self->dense.Create != NULL) && (self->dense.Destroy != NULL);
    }

    if (rvalue) {
        rvalue = self->Check(self, layers, layers_len, pages);
    }

    if (rvalue && (pages != NULL)) {
        rvalue = _dense_resources_valid(&self->dense_resources, pages);
    }

    if (!rvalue) {
        return false; // keep any previous safe configuration intact
    }

    if (self->_is_safe) {
        self->Destroy(self); // re-Create: release previous dense configuration
    }

    if (pages != NULL) {
        self->dense.resources = self->dense_resources;
        rvalue                = self->dense.Create(&self->dense, pages);
    }

    if (rvalue) {
        self->layers     = layers;
        self->layers_len = layers_len;
        self->pages      = pages;
        self->_is_safe   = true;
        self->_fwd_done  = false;
        self->_err_done  = false;
        self->_adj_done  = false;
    } else {
        self->Destroy(self);
    }

    return rvalue;
}

/**
 * @brief Destroy the embedded dense head and reset the runner.
 */
static void Destroy(struct g_rnn_t *self) {
    if (self != NULL) {
        if (self->dense.Destroy != NULL) {
            self->dense.Destroy(&self->dense);
        }

        _unsafe_reset(self);
    }
}

/**
 * @brief Initialize the dense head (which seeds the generator), then layers.
 */
static void Init_Weights_Seeded(struct g_rnn_t *self, float bias, uint32_t seed) {
    if ((self != NULL) && self->_is_safe && (self->layers != NULL) && (self->layers_len > 0)) {
        if (self->pages != NULL) {
            self->dense.Init_Weights_Seeded(&self->dense, bias, seed);

            for (int k = 0; k < self->layers_len; ++k) {
                if (self->layers[k].Init_Weights != NULL) {
                    self->layers[k].Init_Weights(&self->layers[k], bias);
                }
            }
        } else {
            if (self->layers[0].Init_Weights_Seeded != NULL) {
                self->layers[0].Init_Weights_Seeded(&self->layers[0], bias, seed);
            }

            for (int k = 1; k < self->layers_len; ++k) {
                if (self->layers[k].Init_Weights != NULL) {
                    self->layers[k].Init_Weights(&self->layers[k], bias);
                }
            }
        }
    }
}

/**
 * @brief Randomize weights using legacy time(NULL) seeding.
 */
static void Init_Weights(struct g_rnn_t *self, float bias) {
    if ((self != NULL) && self->_is_safe && (self->layers != NULL) && (self->layers_len > 0)) {
        if (self->pages != NULL) {
            self->dense.Init_Weights(&self->dense, bias);

            for (int k = 0; k < self->layers_len; ++k) {
                if (self->layers[k].Init_Weights != NULL) {
                    self->layers[k].Init_Weights(&self->layers[k], bias);
                }
            }
        } else {
            Init_Weights_Seeded(self, bias, (uint32_t)time(NULL));
        }
    }
}

/**
 * @brief Copy all composite weights into @p dst.
 */
static bool Get_Weights(const struct g_rnn_t *self, float *dst, int count) {
    bool rvalue = (self != NULL) && (dst != NULL) && self->_is_safe;

    if (rvalue) {
        const int expected = _weights_count(self);

        rvalue = (expected > 0) && (count == expected);
    }

    if (rvalue) {
        int offset = 0;

        for (int k = 0; k < self->layers_len; ++k) {
            const g_elman_t *layer = &self->layers[k];
            const int        H     = layer->hidden_size;
            const int        I     = layer->in_size;
            const int        O     = layer->out_size;

            memcpy(dst + offset, layer->W_ih.ptr, (size_t)(H * I) * sizeof(float));
            offset += H * I;

            memcpy(dst + offset, layer->b_h.ptr, (size_t)H * sizeof(float));
            offset += H;

            memcpy(dst + offset, layer->W_hh.ptr, (size_t)(H * H) * sizeof(float));
            offset += H * H;

            memcpy(dst + offset, layer->W_hy.ptr, (size_t)(O * H) * sizeof(float));
            offset += O * H;

            memcpy(dst + offset, layer->b_y.ptr, (size_t)O * sizeof(float));
            offset += O;
        }

        if (self->pages != NULL) {
            for (int k = 0; k < self->dense.layers.len; ++k) {
                const g_layer_t *layer  = &self->dense.layers.ptr[k];
                const int        lcount = layer->page->w.row * layer->page->w.col;

                memcpy(dst + offset, layer->page->w.ptr, (size_t)lcount * sizeof(float));
                offset += lcount;
            }
        }
    }

    return rvalue;
}

/**
 * @brief Replace all composite weights at a sample boundary.
 */
static bool Set_Weights(struct g_rnn_t *self, const float *src, int count) {
    bool rvalue = _update_safe(self) && (src != NULL);

    if (rvalue) {
        const int expected = _weights_count(self);

        rvalue = (expected > 0) && (count == expected) && _all_finite(src, count);
    }

    if (rvalue) {
        int offset = 0;

        for (int k = 0; k < self->layers_len; ++k) {
            g_elman_t *layer = &self->layers[k];
            const int  H     = layer->hidden_size;
            const int  I     = layer->in_size;
            const int  O     = layer->out_size;

            memcpy(layer->W_ih.ptr, src + offset, (size_t)(H * I) * sizeof(float));
            offset += H * I;

            memcpy(layer->b_h.ptr, src + offset, (size_t)H * sizeof(float));
            offset += H;

            memcpy(layer->W_hh.ptr, src + offset, (size_t)(H * H) * sizeof(float));
            offset += H * H;

            memcpy(layer->W_hy.ptr, src + offset, (size_t)(O * H) * sizeof(float));
            offset += O * H;

            memcpy(layer->b_y.ptr, src + offset, (size_t)O * sizeof(float));
            offset += O;

            // clear every layer velocity buffer
            if (layer->vW_ih.ptr != NULL) {
                for (int i = 0; i < (H * I); ++i) {
                    layer->vW_ih.ptr[i] = 0.0f;
                }
                for (int i = 0; i < H; ++i) {
                    layer->vb_h.ptr[i] = 0.0f;
                }
                for (int i = 0; i < (H * H); ++i) {
                    layer->vW_hh.ptr[i] = 0.0f;
                }
                for (int i = 0; i < (O * H); ++i) {
                    layer->vW_hy.ptr[i] = 0.0f;
                }
                for (int i = 0; i < O; ++i) {
                    layer->vb_y.ptr[i] = 0.0f;
                }
            }
        }

        if (self->pages != NULL) {
            for (int k = 0; k < self->dense.layers.len; ++k) {
                g_layer_t *layer  = &self->dense.layers.ptr[k];
                const int  lcount = layer->page->w.row * layer->page->w.col;

                memcpy(layer->page->w.ptr, src + offset, (size_t)lcount * sizeof(float));
                offset += lcount;

                if (layer->page->velocity.ptr != NULL) {
                    const int v_len = layer->page->velocity.row * layer->page->velocity.col;

                    for (int i = 0; i < v_len; ++i) {
                        layer->page->velocity.ptr[i] = 0.0f;
                    }
                }
            }
        }
    }

    return rvalue;
}

/**
 * @brief Forward pass through layers in order, then the dense head.
 */
static void Step_Forward(struct g_rnn_t *self) {
    bool rvalue = (self != NULL) && self->_is_safe && (self->layers != NULL) && //
                  (self->layers_len >= 1);

    if (rvalue) {
        const int seq_len = self->layers[0].seq_len;

        rvalue = (self->active_len >= 1) && (self->active_len <= seq_len);

        if (rvalue && (self->pages != NULL)) {
            rvalue = (self->active_len == seq_len) && self->dense._is_safe;
        }
    }

    if (!rvalue) {
        return;
    }

    for (int k = 0; k < self->layers_len; ++k) {
        self->layers[k].active_len = self->active_len;
        self->layers[k].Step_Forward(&self->layers[k]);
    }

    if (self->pages != NULL) {
        self->dense.Step_Forward(&self->dense);
    }

    self->_fwd_done = true;
    self->_err_done = false;
    self->_adj_done = false;
}

/**
 * @brief Seed upstream gradients and propagate errors through the network.
 */
static void Step_Errors(struct g_rnn_t *self, f_vector_t *targets) {
    if ((self == NULL) || !self->_is_safe || !self->_fwd_done || //
        (targets == NULL) || (targets->ptr == NULL) ||           //
        (self->layers == NULL) || (self->layers_len < 1)) {
        return;
    }

    if (self->pages != NULL) {
        // Dense-head mode
        const int P_len = self->pages->len;

        if ((self->pages->ptr == NULL) || (P_len <= 1)) {
            return;
        }

        if (targets->len != self->pages->ptr[P_len - 1].y.len) {
            return;
        }

        g_page_t  *p0   = &self->pages->ptr[0];
        g_elman_t *last = &self->layers[self->layers_len - 1];

        if (!_dense_input_precheck(p0, last)) {
            return;
        }

        self->dense.Step_Errors(&self->dense, targets);

        if (!self->dense._err_done) {
            return;
        }

        if (!_dense_input_grad(p0, last->de_dy.ptr)) {
            return;
        }

        for (int k = self->layers_len - 1; k >= 0; --k) {
            self->layers[k].Step_Errors(&self->layers[k]);

            if (!self->layers[k]._err_done) {
                return;
            }
        }

        self->_err_done = true;
        self->_adj_done = false;
        return;
    }

    // RNN-only mode
    if ((self->loss_type != LOSS_MSE) && (self->loss_type != LOSS_CROSS_ENTROPY)) {
        return;
    }

    g_elman_t *last = &self->layers[self->layers_len - 1];

    if ((self->loss_type == LOSS_CROSS_ENTROPY) && (last->act_y_type != SOFTMAX)) {
        return;
    }

    int expected_len = 0;

    if (!_mul_int(self->active_len, last->out_size, &expected_len) || (targets->len != expected_len)) {
        return;
    }

    if ((last->y.ptr == NULL) || (last->de_dy.ptr == NULL)) {
        return;
    }

    const int O     = last->out_size;
    const int steps = self->active_len;

    for (int t = 0; t < steps; ++t) {
        const float *y_t   = last->y.ptr + ((size_t)t * (size_t)O);
        float       *de_t  = last->de_dy.ptr + ((size_t)t * (size_t)O);
        const float *tgt_t = targets->ptr + ((size_t)t * (size_t)O);

        for (int k = 0; k < O; ++k) {
            if (self->loss_type == LOSS_CROSS_ENTROPY) {
                de_t[k] = (y_t[k] > 0.0f) ? (-tgt_t[k] / y_t[k]) : 0.0f;
            } else {
                de_t[k] = 2.0f * (y_t[k] - tgt_t[k]);
            }
        }
    }

    for (int k = self->layers_len - 1; k >= 0; --k) {
        self->layers[k].Step_Errors(&self->layers[k]);

        if (!self->layers[k]._err_done) {
            return;
        }
    }

    self->_err_done = true;
    self->_adj_done = false;
}

/**
 * @brief Adjust the dense head and every layer's learning rate.
 */
static void Step_Adjust(struct g_rnn_t *self) {
    if ((self == NULL) || !self->_is_safe || !self->_err_done || //
        (self->layers == NULL) || (self->layers_len < 1)) {
        return;
    }

    if (self->pages != NULL) {
        self->dense.Step_Adjust(&self->dense);
    }

    for (int k = 0; k < self->layers_len; ++k) {
        g_elman_t *layer = &self->layers[k];

        if (layer->lr_base > 0.0f) {
            layer->lr = layer->lr_base * layer->lr_multiplier;
        }

        layer->Step_Adjust(layer);

        if (layer->lr_base > 0.0f) {
            layer->lr_multiplier *= layer->lr_decay;
        }
    }

    self->_adj_done = true;
}

/**
 * @brief Apply SGD updates to the dense head and layers in reverse order.
 */
static void Step_Backward(struct g_rnn_t *self) {
    if ((self == NULL) || !self->_is_safe || !self->_adj_done || //
        (self->layers == NULL) || (self->layers_len < 1)) {
        return;
    }

    if (self->pages != NULL) {
        self->dense.Step_Backward(&self->dense);
    }

    for (int k = self->layers_len - 1; k >= 0; --k) {
        self->layers[k].Step_Backward(&self->layers[k]);
    }

    self->_fwd_done = false;
    self->_err_done = false;
    self->_adj_done = false;
}

/**
 * @brief Bind a composite RNN object's functions and reset its state.
 */
void g_rnn_vtable(g_rnn_t *self) {
    if (self != NULL) {
        _unsafe_reset(self);
        g_mlp_vtable(&self->dense);

        // vtable re-links: dense_resources is caller-owned configuration and
        // must be re-supplied after re-linking (Destroy preserves it).
        self->dense_resources.layers     = NULL;
        self->dense_resources.neurons    = NULL;
        self->dense_resources.layers_len = 0;

        self->active_len = 0;
        self->loss_type  = LOSS_MSE;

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
