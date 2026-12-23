/**
 * @file test_g_rnn.c
 *
 * @brief Regression tests for the composite g_rnn runner.
 *
 * @date December, 2026
 * @author Gino Francesco Bogo
 * @copyright Copyright (c) 2026 Gino Francesco Bogo. MIT License.
 * @version 1.0.0
 */

// -----------------------------------------------------------------------------
// Build & run:
//   gcc -std=c11 -Wall -Wextra -pedantic -fsanitize=address,undefined -I src
//       src/g_act_func.c src/g_container.c src/g_elman.c src/g_layer.c
//       src/g_mlp.c src/g_neuron.c src/g_page.c src/g_random.c src/g_rnn.c
//       tests/test_g_rnn.c -lm -o /tmp/opencode/test_g_rnn
//   /tmp/opencode/test_g_rnn
// -----------------------------------------------------------------------------

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "g_rnn.h"

// -----------------------------------------------------------------------------

static int g_checks   = 0;
static int g_failures = 0;

#define CHECK(cond, msg)                                          \
    do {                                                          \
        g_checks++;                                               \
        if (!(cond)) {                                            \
            g_failures++;                                         \
            printf("FAIL [%s:%d] %s\n", __FILE__, __LINE__, msg); \
        }                                                         \
    } while (0)

#define CHECK_NEAR(a, b, tol, msg)                                               \
    do {                                                                         \
        const float _a = (a);                                                    \
        const float _b = (b);                                                    \
        g_checks++;                                                              \
        if (!(fabsf(_a - _b) <= (tol))) {                                        \
            g_failures++;                                                        \
            printf("FAIL [%s:%d] %s (got %g, expected %g)\n", __FILE__, __LINE__, \
                   msg, (double)_a, (double)_b);                                 \
        }                                                                        \
    } while (0)

// -----------------------------------------------------------------------------
// Layer and composite fixtures

#define MAX_LAYERS   2
#define MAX_DENSE_P  8
#define MAX_WEIGHTS  256

typedef struct LayerFixture {
    int I, H, O, T;
    int total; // parameter count for this layer

    float *pool;

    float *W_ih, *b_h, *W_hh, *W_hy, *b_y;
    float *gW_ih, *gb_h, *gW_hh, *gW_hy, *gb_y;
    float *vW_ih, *vb_h, *vW_hh, *vW_hy, *vb_y;
    float *h_prev;
    float *x, *a, *h, *dh_da, *o, *y, *dy_do, *de_dy, *de_dx;
    float *da, *dh;
    float *af_h, *af_y;
    int    af_h_len, af_y_len;
} LayerFixture;

typedef struct RnnFixture {
    LayerFixture lf[MAX_LAYERS];
    g_elman_t    layers[MAX_LAYERS];
    int          layers_len;
    g_rnn_t      rnn;

    bool dense;
    int  P0, P1;

    g_page_t    pages[2];
    g_pages_t   pages_wrap;
    g_layer_t   dense_layers[2];
    g_neuron_t  dense_neurons0[MAX_DENSE_P];
    g_neuron_t  dense_neurons1[MAX_DENSE_P];
    g_neurons_t dense_desc[2];
    float      *dense_pool;

    float *targets;
    int    target_len;
} RnnFixture;

static bool any_nonzero(const float *p, int n) {
    bool rvalue = (p != NULL) && (n > 0);

    for (int i = 0; rvalue && (i < n); ++i) {
        rvalue = (p[i] != 0.0f);
    }

    return rvalue;
}

static bool all_zero(const float *p, int n) {
    bool rvalue = (p != NULL) && (n > 0);

    for (int i = 0; rvalue && (i < n); ++i) {
        rvalue = (p[i] == 0.0f);
    }

    return rvalue;
}

static bool all_finite_buf(const float *p, int n) {
    bool rvalue = (p != NULL) && (n > 0);

    for (int i = 0; rvalue && (i < n); ++i) {
        rvalue = isfinite(p[i]);
    }

    return rvalue;
}

static bool layer_fixture_prepare(LayerFixture    *lf,
                                  g_elman_t        *net,
                                  int               I,
                                  int               H,
                                  int               O,
                                  int               T,
                                  g_act_func_type_t act_h,
                                  g_act_func_type_t act_y,
                                  bool              with_velocity) {
    memset(lf, 0, sizeof(*lf));

    lf->I = I;
    lf->H = H;
    lf->O = O;
    lf->T = T;

    const int n_ih = H * I;
    const int n_hh = H * H;
    const int n_hy = O * H;
    const int n_w  = n_ih + H + n_hh + n_hy + O;

    lf->total = n_w;

    lf->af_h_len = ((act_h == LEAKY_RELU) || (act_h == ELU)) ? 1 : 0;
    lf->af_y_len = ((act_y == SOFTMAX) ? 2 : (((act_y == LEAKY_RELU) || (act_y == ELU)) ? 1 : 0));

    int n = (2 * n_w) + (with_velocity ? n_w : 0) + H + (T * I) + (3 * T * H) + (4 * T * O) +
            (T * I) + (2 * H) + lf->af_h_len + lf->af_y_len;

    lf->pool = calloc((size_t)(n > 0 ? n : 1), sizeof(float));

    if (lf->pool == NULL) {
        return false;
    }

    float *cur = lf->pool;

#define LF_TAKE(field, count)        \
    do {                             \
        lf->field = cur;             \
        cur += (count);              \
    } while (0)

    LF_TAKE(W_ih, n_ih);
    LF_TAKE(b_h, H);
    LF_TAKE(W_hh, n_hh);
    LF_TAKE(W_hy, n_hy);
    LF_TAKE(b_y, O);

    LF_TAKE(gW_ih, n_ih);
    LF_TAKE(gb_h, H);
    LF_TAKE(gW_hh, n_hh);
    LF_TAKE(gW_hy, n_hy);
    LF_TAKE(gb_y, O);

    if (with_velocity) {
        LF_TAKE(vW_ih, n_ih);
        LF_TAKE(vb_h, H);
        LF_TAKE(vW_hh, n_hh);
        LF_TAKE(vW_hy, n_hy);
        LF_TAKE(vb_y, O);
    }

    LF_TAKE(h_prev, H);

    LF_TAKE(x, T * I);
    LF_TAKE(a, T * H);
    LF_TAKE(h, T * H);
    LF_TAKE(dh_da, T * H);
    LF_TAKE(o, T * O);
    LF_TAKE(y, T * O);
    LF_TAKE(dy_do, T * O);
    LF_TAKE(de_dy, T * O);
    LF_TAKE(de_dx, T * I);

    LF_TAKE(da, H);
    LF_TAKE(dh, H);

    if (lf->af_h_len > 0) {
        LF_TAKE(af_h, lf->af_h_len);
        lf->af_h[0] = 0.1f;
    }

    if (lf->af_y_len > 0) {
        LF_TAKE(af_y, lf->af_y_len);

        if (act_y != SOFTMAX) {
            lf->af_y[0] = 0.1f;
        }
    }

#undef LF_TAKE

    g_elman_vtable(net);

    net->in_size    = I;
    net->hidden_size = H;
    net->out_size   = O;
    net->seq_len    = T;
    net->active_len = T;

    net->act_h_type = act_h;
    net->act_y_type = act_y;

    net->act_h_args = (g_act_func_args_t){lf->af_h, lf->af_h_len};
    net->act_y_args = (g_act_func_args_t){lf->af_y, lf->af_y_len};

    net->lr              = 0.01f;
    net->lr_base         = 0.0f;
    net->lr_decay        = 1.0f;
    net->lr_multiplier   = 1.0f;
    net->momentum        = with_velocity ? 0.9f : 0.0f;
    net->mse             = 0.0f;
    net->samples_trained = 0;

    net->W_ih = (f_matrix_t){lf->W_ih, H, I};
    net->b_h  = (f_vector_t){lf->b_h, H};
    net->W_hh = (f_matrix_t){lf->W_hh, H, H};
    net->W_hy = (f_matrix_t){lf->W_hy, O, H};
    net->b_y  = (f_vector_t){lf->b_y, O};

    net->gW_ih = (f_matrix_t){lf->gW_ih, H, I};
    net->gb_h  = (f_vector_t){lf->gb_h, H};
    net->gW_hh = (f_matrix_t){lf->gW_hh, H, H};
    net->gW_hy = (f_matrix_t){lf->gW_hy, O, H};
    net->gb_y  = (f_vector_t){lf->gb_y, O};

    if (with_velocity) {
        net->vW_ih = (f_matrix_t){lf->vW_ih, H, I};
        net->vb_h  = (f_vector_t){lf->vb_h, H};
        net->vW_hh = (f_matrix_t){lf->vW_hh, H, H};
        net->vW_hy = (f_matrix_t){lf->vW_hy, O, H};
        net->vb_y  = (f_vector_t){lf->vb_y, O};
    } else {
        net->vW_ih = (f_matrix_t){NULL, 0, 0};
        net->vb_h  = (f_vector_t){NULL, 0};
        net->vW_hh = (f_matrix_t){NULL, 0, 0};
        net->vW_hy = (f_matrix_t){NULL, 0, 0};
        net->vb_y  = (f_vector_t){NULL, 0};
    }

    net->h_init = (f_vector_t){NULL, 0};
    net->h_prev = (f_vector_t){lf->h_prev, H};

    net->x     = (f_vector_t){lf->x, T * I};
    net->a     = (f_vector_t){lf->a, T * H};
    net->h     = (f_vector_t){lf->h, T * H};
    net->dh_da = (f_vector_t){lf->dh_da, T * H};
    net->o     = (f_vector_t){lf->o, T * O};
    net->y     = (f_vector_t){lf->y, T * O};
    net->dy_do = (f_vector_t){lf->dy_do, T * O};
    net->de_dy = (f_vector_t){lf->de_dy, T * O};
    net->de_dx = (f_vector_t){lf->de_dx, T * I};

    net->da = (f_vector_t){lf->da, H};
    net->dh = (f_vector_t){lf->dh, H};

    return true;
}

static void layer_fixture_free(LayerFixture *lf) {
    free(lf->pool);
    lf->pool = NULL;
}

static g_pages_t *rnn_pages_arg(RnnFixture *f) {
    return f->dense ? &f->pages_wrap : NULL;
}

static int rnn_fixture_total(const RnnFixture *f) {
    int total = 0;

    for (int k = 0; k < f->layers_len; ++k) {
        total += f->lf[k].total;
    }

    if (f->dense) {
        for (int p = 0; p < 2; ++p) {
            total += f->pages[p].w.row * f->pages[p].w.col;
        }
    }

    return total;
}

static float *rnn_fixture_take(float **cur, int count) {
    float *p = *cur;
    *cur += count;
    return p;
}

static bool rnn_fixture_setup(RnnFixture        *f,
                              int                layers_len,
                              int                I,
                              int                H,
                              int                O,
                              int                T,
                              g_act_func_type_t  act_h,
                              g_act_func_type_t  act_y,
                              g_loss_type_t      loss,
                              bool               with_velocity,
                              bool               dense,
                              int                P0,
                              int                P1,
                              g_act_func_type_t  dense_af,
                              g_loss_type_t      dense_loss) {
    memset(f, 0, sizeof(*f));

    if ((layers_len < 1) || (layers_len > MAX_LAYERS)) {
        return false;
    }

    f->layers_len = layers_len;
    f->dense      = dense;
    f->P0         = P0;
    f->P1         = P1;

    int in = I;

    for (int k = 0; k < layers_len; ++k) {
        if (!layer_fixture_prepare(&f->lf[k], &f->layers[k], in, H, O, T, act_h, act_y, with_velocity)) {
            return false;
        }

        in = O;
    }

    // Zero-copy chaining before layer creation (views are fixed by Create).
    for (int k = 1; k < layers_len; ++k) {
        f->layers[k].x              = f->layers[k - 1].y;
        f->lf[k].x                  = f->layers[k - 1].y.ptr;
        f->layers[k].de_dx          = f->layers[k - 1].de_dy;
        f->lf[k].de_dx              = f->layers[k - 1].de_dy.ptr;
    }

    for (int k = 0; k < layers_len; ++k) {
        if (!f->layers[k].Create(&f->layers[k])) {
            return false;
        }
    }

    f->targets = calloc(64, sizeof(float));

    if (f->targets == NULL) {
        return false;
    }

    f->target_len = dense ? P1 : (T * O);

    if (dense) {
        const int N    = T * O;
        const int n_w0 = P0 * (N + 1);
        const int n_w1 = P1 * (P0 + 1);
        const int n_d  = n_w0 + (4 * P0) + n_w0 + n_w1 + (4 * P1) + n_w1 + 2;

        f->dense_pool = calloc((size_t)(n_d > 0 ? n_d : 1), sizeof(float));

        if (f->dense_pool == NULL) {
            return false;
        }

        float *cur = f->dense_pool;

        float *p0_w  = rnn_fixture_take(&cur, n_w0);
        float *p0_z  = rnn_fixture_take(&cur, P0);
        float *p0_y  = rnn_fixture_take(&cur, P0);
        float *p0_dz = rnn_fixture_take(&cur, P0);
        float *p0_ed = rnn_fixture_take(&cur, P0);
        float *p0_v  = rnn_fixture_take(&cur, n_w0);

        float *p1_w  = rnn_fixture_take(&cur, n_w1);
        float *p1_z  = rnn_fixture_take(&cur, P1);
        float *p1_y  = rnn_fixture_take(&cur, P1);
        float *p1_dz = rnn_fixture_take(&cur, P1);
        float *p1_ed = rnn_fixture_take(&cur, P1);
        float *p1_v  = rnn_fixture_take(&cur, n_w1);

        float *p1_af = rnn_fixture_take(&cur, 2);

        const int af_len = (dense_af == SOFTMAX) ? 2 : (((dense_af == LEAKY_RELU) || (dense_af == ELU)) ? 1 : 0);

        if (af_len == 1) {
            p1_af[0] = 0.1f;
        }

        g_elman_t *last = &f->layers[layers_len - 1];

        f->pages[0].l_id = 0;
        f->pages[0].x    = (f_vector_t){last->y.ptr, N};
        f->pages[0].w    = (f_matrix_t){p0_w, P0, N + 1};
        f->pages[0].z    = (f_vector_t){p0_z, P0};
        f->pages[0].y    = (f_vector_t){p0_y, P0};
        f->pages[0].dy_dz = (f_vector_t){p0_dz, P0};
        f->pages[0].de_dy = (f_vector_t){p0_ed, P0};
        f->pages[0].velocity = (f_matrix_t){p0_v, P0, N + 1};
        f->pages[0].lr        = 0.01f;
        f->pages[0].lr_base   = 0.01f;
        f->pages[0].mse       = 0.0f;
        f->pages[0].momentum  = 0.0f;
        f->pages[0].af_type   = TANH;
        f->pages[0].af_args   = (g_act_func_args_t){NULL, 0};

        f->pages[1].l_id = 1;
        f->pages[1].x    = (f_vector_t){f->pages[0].y.ptr, P0};
        f->pages[1].w    = (f_matrix_t){p1_w, P1, P0 + 1};
        f->pages[1].z    = (f_vector_t){p1_z, P1};
        f->pages[1].y    = (f_vector_t){p1_y, P1};
        f->pages[1].dy_dz = (f_vector_t){p1_dz, P1};
        f->pages[1].de_dy = (f_vector_t){p1_ed, P1};
        f->pages[1].velocity = (f_matrix_t){p1_v, P1, P0 + 1};
        f->pages[1].lr        = 0.01f;
        f->pages[1].lr_base   = 0.01f;
        f->pages[1].mse       = 0.0f;
        f->pages[1].momentum  = 0.0f;
        f->pages[1].af_type   = dense_af;
        f->pages[1].af_args   = (g_act_func_args_t){(af_len > 0) ? p1_af : NULL, af_len};

        f->dense_desc[0] = (g_neurons_t){f->dense_neurons0, P0};
        f->dense_desc[1] = (g_neurons_t){f->dense_neurons1, P1};
        f->pages_wrap    = (g_pages_t){f->pages, 2};
    }

    g_rnn_vtable(&f->rnn);

    f->rnn.active_len = T;
    f->rnn.loss_type  = loss;

    if (dense) {
        f->rnn.dense_resources.layers     = f->dense_layers;
        f->rnn.dense_resources.neurons    = f->dense_desc;
        f->rnn.dense_resources.layers_len = 2;
        f->rnn.dense.loss_type            = dense_loss;
        f->rnn.dense.lr_decay             = 1.0f;
        f->rnn.dense.lr_multiplier        = 1.0f;
    }

    return true;
}

static bool rnn_fixture_create(RnnFixture *f) {
    return f->rnn.Create(&f->rnn, f->layers, f->layers_len, rnn_pages_arg(f));
}

static void rnn_fixture_free(RnnFixture *f) {
    if (f->rnn.Destroy != NULL) {
        f->rnn.Destroy(&f->rnn);
    }

    free(f->targets);
    free(f->dense_pool);

    for (int k = 0; k < f->layers_len; ++k) {
        if (f->layers[k].Destroy != NULL) {
            f->layers[k].Destroy(&f->layers[k]);
        }

        layer_fixture_free(&f->lf[k]);
    }

    memset(f, 0, sizeof(*f));
}

static void rnn_load_flat_layers(RnnFixture *f, const float *w) {
    int off = 0;

    for (int k = 0; k < f->layers_len; ++k) {
        LayerFixture *lf = &f->lf[k];

        const int n_ih = lf->H * lf->I;
        const int n_hh = lf->H * lf->H;
        const int n_hy = lf->O * lf->H;

        memcpy(lf->W_ih, w + off, sizeof(float) * (size_t)n_ih);
        off += n_ih;
        memcpy(lf->b_h, w + off, sizeof(float) * (size_t)lf->H);
        off += lf->H;
        memcpy(lf->W_hh, w + off, sizeof(float) * (size_t)n_hh);
        off += n_hh;
        memcpy(lf->W_hy, w + off, sizeof(float) * (size_t)n_hy);
        off += n_hy;
        memcpy(lf->b_y, w + off, sizeof(float) * (size_t)lf->O);
        off += lf->O;
    }
}

static float rnn_fixture_loss(RnnFixture *f, const f_vector_t *targets) {
    f->rnn.Step_Forward(&f->rnn);

    const float      *out = NULL;
    int               n   = 0;
    g_loss_type_t     lt  = LOSS_MSE;

    if (f->dense) {
        out = f->pages[1].y.ptr;
        n   = f->pages[1].y.len;
        lt  = f->rnn.dense.loss_type;
    } else {
        const g_elman_t *last = &f->layers[f->layers_len - 1];
        out = last->y.ptr;
        n   = f->rnn.active_len * last->out_size;
        lt  = f->rnn.loss_type;
    }

    float loss = 0.0f;

    for (int i = 0; i < n; ++i) {
        const float y   = out[i];
        const float tgt = targets->ptr[i];

        if (lt == LOSS_CROSS_ENTROPY) {
            const float yy = (y > 0.0f) ? y : 1e-30f;

            if (tgt != 0.0f) {
                loss -= tgt * logf(yy);
            }
        } else {
            const float d = y - tgt;
            loss += d * d;
        }
    }

    return loss;
}

// -----------------------------------------------------------------------------
// Tests

static void test_lifecycle_validation(void) {
    RnnFixture f;

    // valid baseline, Destroy resets runner but keeps caller layers intact
    CHECK(rnn_fixture_setup(&f, 1, 2, 2, 1, 2, TANH, LINEAR, LOSS_MSE, false, false, 0, 0, LINEAR, LOSS_MSE),
          "life: setup baseline");
    CHECK(f.rnn.Check(&f.rnn, f.layers, f.layers_len, NULL), "life: baseline Check");
    CHECK(rnn_fixture_create(&f), "life: baseline Create");
    CHECK(f.rnn._is_safe, "life: safe after Create");

    f.rnn.Destroy(&f.rnn);
    CHECK(!f.rnn._is_safe && (f.rnn.layers == NULL) && (f.rnn.pages == NULL), "life: Destroy clears views");
    CHECK((f.rnn.active_len == 2) && (f.rnn.loss_type == LOSS_MSE), "life: Destroy preserves config");
    CHECK(f.layers[0]._is_safe && (f.lf[0].W_ih != NULL), "life: layers remain caller-owned safe");
    rnn_fixture_free(&f);

    // layers_len == 0
    CHECK(rnn_fixture_setup(&f, 1, 2, 2, 1, 2, TANH, LINEAR, LOSS_MSE, false, false, 0, 0, LINEAR, LOSS_MSE),
          "life: setup zero layers");
    CHECK(!f.rnn.Check(&f.rnn, f.layers, 0, NULL), "life: zero layers Check rejected");
    CHECK(!f.rnn.Create(&f.rnn, f.layers, 0, NULL), "life: zero layers Create rejected");
    CHECK(!f.rnn._is_safe, "life: zero layers not safe");
    rnn_fixture_free(&f);

    // unsafe layer
    CHECK(rnn_fixture_setup(&f, 1, 2, 2, 1, 2, TANH, LINEAR, LOSS_MSE, false, false, 0, 0, LINEAR, LOSS_MSE),
          "life: setup unsafe layer");
    f.layers[0].Destroy(&f.layers[0]);
    CHECK(!f.rnn.Check(&f.rnn, f.layers, f.layers_len, NULL), "life: unsafe layer Check rejected");
    CHECK(!rnn_fixture_create(&f), "life: unsafe layer Create rejected");
    rnn_fixture_free(&f);

    // invalid RNN-only loss
    CHECK(rnn_fixture_setup(&f, 1, 2, 2, 1, 2, TANH, LINEAR, LOSS_MSE, false, false, 0, 0, LINEAR, LOSS_MSE),
          "life: setup bad loss");
    f.rnn.loss_type = (g_loss_type_t)99;
    CHECK(!f.rnn.Check(&f.rnn, f.layers, f.layers_len, NULL), "life: unknown loss rejected");
    CHECK(!rnn_fixture_create(&f), "life: unknown loss Create rejected");
    rnn_fixture_free(&f);

    // active_len bounds
    CHECK(rnn_fixture_setup(&f, 1, 2, 2, 1, 2, TANH, LINEAR, LOSS_MSE, false, false, 0, 0, LINEAR, LOSS_MSE),
          "life: setup active bounds");
    f.rnn.active_len = 0;
    CHECK(!f.rnn.Check(&f.rnn, f.layers, f.layers_len, NULL), "life: active_len 0 rejected");
    CHECK(!rnn_fixture_create(&f), "life: active_len 0 Create rejected");
    f.rnn.active_len = 3;
    CHECK(!f.rnn.Check(&f.rnn, f.layers, f.layers_len, NULL), "life: active_len > seq_len rejected");
    rnn_fixture_free(&f);

    // mismatched seq_len
    CHECK(rnn_fixture_setup(&f, 2, 2, 2, 2, 2, TANH, LINEAR, LOSS_MSE, false, false, 0, 0, LINEAR, LOSS_MSE),
          "life: setup seq mismatch");
    f.layers[1].seq_len = 3;
    CHECK(!f.rnn.Check(&f.rnn, f.layers, f.layers_len, NULL), "life: seq_len mismatch rejected");
    CHECK(!rnn_fixture_create(&f), "life: seq_len mismatch Create rejected");
    rnn_fixture_free(&f);

    // mismatched layer widths
    CHECK(rnn_fixture_setup(&f, 2, 2, 2, 2, 2, TANH, LINEAR, LOSS_MSE, false, false, 0, 0, LINEAR, LOSS_MSE),
          "life: setup width mismatch");
    f.layers[1].in_size = 3;
    CHECK(!f.rnn.Check(&f.rnn, f.layers, f.layers_len, NULL), "life: width mismatch rejected");
    rnn_fixture_free(&f);

    // missing forward alias
    CHECK(rnn_fixture_setup(&f, 2, 2, 2, 2, 2, TANH, LINEAR, LOSS_MSE, false, false, 0, 0, LINEAR, LOSS_MSE),
          "life: setup missing x/y alias");
    f.layers[1].x = f.layers[0].x;
    CHECK(!f.rnn.Check(&f.rnn, f.layers, f.layers_len, NULL), "life: missing x/y alias rejected");
    CHECK(!rnn_fixture_create(&f), "life: missing x/y alias Create rejected");
    rnn_fixture_free(&f);

    // missing backward alias
    CHECK(rnn_fixture_setup(&f, 2, 2, 2, 2, 2, TANH, LINEAR, LOSS_MSE, false, false, 0, 0, LINEAR, LOSS_MSE),
          "life: setup missing de alias");
    f.layers[1].de_dx = f.layers[0].de_dx;
    CHECK(!f.rnn.Check(&f.rnn, f.layers, f.layers_len, NULL), "life: missing de_dx/de_dy alias rejected");
    CHECK(!rnn_fixture_create(&f), "life: missing de alias Create rejected");
    rnn_fixture_free(&f);

    // unintended cross-layer sharing
    CHECK(rnn_fixture_setup(&f, 2, 2, 2, 2, 2, TANH, LINEAR, LOSS_MSE, false, false, 0, 0, LINEAR, LOSS_MSE),
          "life: setup shared layer buffer");
    f.layers[1].dh = f.layers[0].dh;
    CHECK(!f.rnn.Check(&f.rnn, f.layers, f.layers_len, NULL), "life: shared layer buffer rejected");
    CHECK(!rnn_fixture_create(&f), "life: shared layer buffer Create rejected");
    rnn_fixture_free(&f);

    // dense mode requires active_len == seq_len
    CHECK(rnn_fixture_setup(&f, 1, 2, 2, 1, 2, TANH, LINEAR, LOSS_MSE, false, true, 3, 2, LINEAR, LOSS_MSE),
          "life: setup dense active");
    f.rnn.active_len = 1;
    CHECK(!f.rnn.Check(&f.rnn, f.layers, f.layers_len, &f.pages_wrap), "life: dense active_len < seq_len rejected");
    CHECK(!rnn_fixture_create(&f), "life: dense short active_len Create rejected");
    rnn_fixture_free(&f);

    // invalid dense resources
    CHECK(rnn_fixture_setup(&f, 1, 2, 2, 1, 2, TANH, LINEAR, LOSS_MSE, false, true, 3, 2, LINEAR, LOSS_MSE),
          "life: setup bad dense resources");
    f.rnn.dense_resources.layers_len = 1;
    CHECK(!f.rnn.Check(&f.rnn, f.layers, f.layers_len, &f.pages_wrap), "life: bad dense resources rejected");
    CHECK(!rnn_fixture_create(&f), "life: bad dense resources Create rejected");
    rnn_fixture_free(&f);

    // invalid dense page count
    CHECK(rnn_fixture_setup(&f, 1, 2, 2, 2, 2, TANH, LINEAR, LOSS_MSE, false, true, 3, 2, LINEAR, LOSS_MSE),
          "life: setup bad dense pages");
    f.pages_wrap.len = 1;
    CHECK(!f.rnn.Check(&f.rnn, f.layers, f.layers_len, &f.pages_wrap), "life: one dense page rejected");
    CHECK(!rnn_fixture_create(&f), "life: one dense page Create rejected");
    rnn_fixture_free(&f);

    // missing dense flattened-input alias
    CHECK(rnn_fixture_setup(&f, 1, 2, 2, 2, 2, TANH, LINEAR, LOSS_MSE, false, true, 3, 2, LINEAR, LOSS_MSE),
          "life: setup dense alias");
    f.pages[0].x = f.layers[0].x;
    CHECK(!f.rnn.Check(&f.rnn, f.layers, f.layers_len, &f.pages_wrap), "life: dense x/y alias rejected");
    CHECK(!rnn_fixture_create(&f), "life: dense x/y alias Create rejected");
    rnn_fixture_free(&f);

    g_rnn_vtable(NULL);
    CHECK(1, "life: vtable NULL tolerated");
}

static void determinism_case(const char *label,
                             int         layers_len,
                             bool        dense,
                             int         I,
                             int         H,
                             int         O,
                             int         T,
                             int         P0,
                             int         P1) {
    RnnFixture a;
    RnnFixture b;

    CHECK(rnn_fixture_setup(&a, layers_len, I, H, O, T, TANH, SIGMOID, LOSS_MSE, false, dense, P0, P1, SIGMOID, LOSS_MSE),
          label);
    CHECK(rnn_fixture_setup(&b, layers_len, I, H, O, T, TANH, SIGMOID, LOSS_MSE, false, dense, P0, P1, SIGMOID, LOSS_MSE),
          label);
    CHECK(rnn_fixture_create(&a), label);
    CHECK(rnn_fixture_create(&b), label);

    const int total = rnn_fixture_total(&a);

    CHECK((total > 0) && (total == rnn_fixture_total(&b)), label);

    float *wa = calloc((size_t)total, sizeof(float));
    float *wb = calloc((size_t)total, sizeof(float));

    if ((wa == NULL) || (wb == NULL)) {
        CHECK(0, "det: alloc");
        free(wa);
        free(wb);
        rnn_fixture_free(&a);
        rnn_fixture_free(&b);
        return;
    }

    a.rnn.Init_Weights_Seeded(&a.rnn, 0.25f, 1234u);
    b.rnn.Init_Weights_Seeded(&b.rnn, 0.25f, 1234u);

    CHECK(a.rnn.Get_Weights(&a.rnn, wa, total), label);
    CHECK(b.rnn.Get_Weights(&b.rnn, wb, total), label);
    CHECK(memcmp(wa, wb, sizeof(float) * (size_t)total) == 0, label);

    b.rnn.Init_Weights_Seeded(&b.rnn, 0.25f, 5678u);
    CHECK(b.rnn.Get_Weights(&b.rnn, wb, total), label);
    CHECK(memcmp(wa, wb, sizeof(float) * (size_t)total) != 0, label);

    free(wa);
    free(wb);
    rnn_fixture_free(&a);
    rnn_fixture_free(&b);
}

static void test_seeded_init(void) {
    determinism_case("init single same", 1, false, 2, 2, 2, 2, 0, 0);
    determinism_case("init stacked same", 2, false, 2, 2, 2, 2, 0, 0);
    determinism_case("init dense same", 1, true, 2, 2, 2, 2, 2, 2);
}

static void test_order_lr_and_active_sync(void) {
    RnnFixture f;

    CHECK(rnn_fixture_setup(&f, 1, 1, 1, 1, 1, LINEAR, LINEAR, LOSS_MSE, false, false, 0, 0, LINEAR, LOSS_MSE),
          "order: setup");
    CHECK(rnn_fixture_create(&f), "order: Create");

    const float flat[5] = {1.0f, 0.0f, 0.0f, 1.0f, 0.0f};
    CHECK(f.layers[0].Set_Weights(&f.layers[0], flat, 5), "order: Set_Weights");
    f.lf[0].x[0]        = 1.0f;
    f.targets[0]        = 2.0f;
    f.layers[0].lr      = 0.01f;
    f.layers[0].lr_base = 0.02f;
    f.layers[0].lr_decay = 0.5f;
    f.layers[0].lr_multiplier = 1.0f;
    f.layers[0].mse     = 0.0f;

    f_vector_t tgt = {f.targets, 1};

    float snap[5];
    CHECK(f.rnn.Get_Weights(&f.rnn, snap, 5), "order: snapshot");

    f.rnn.Step_Errors(&f.rnn, &tgt);
    CHECK(!f.rnn._err_done, "order: Errors before Forward ignored");
    f.rnn.Step_Adjust(&f.rnn);
    CHECK(!f.rnn._adj_done, "order: Adjust before Errors ignored");
    f.rnn.Step_Backward(&f.rnn);
    CHECK(memcmp(snap, f.lf[0].W_ih, sizeof(float)) == 0, "order: Backward before Adjust ignored");

    f.rnn.Step_Forward(&f.rnn);
    CHECK(f.rnn._fwd_done && !f.rnn._err_done && !f.rnn._adj_done, "order: fwd flags");
    f.rnn.Step_Adjust(&f.rnn);
    CHECK(!f.rnn._adj_done, "order: Adjust without Errors ignored");
    f.rnn.Step_Backward(&f.rnn);
    CHECK((f.lf[0].W_ih[0] == snap[0]) && (f.lf[0].b_y[0] == snap[4]), "order: Backward without Adjust ignored");

    f.rnn.Step_Errors(&f.rnn, &tgt);
    CHECK(f.rnn._err_done && !f.rnn._adj_done, "order: errors set");
    CHECK_NEAR(f.layers[0].de_dy.ptr[0], -2.0f, 1e-6f, "order: seeded de_dy");
    CHECK_NEAR(f.layers[0].de_dx.ptr[0], -2.0f, 1e-6f, "order: de_dx computed");

    f.rnn.Step_Backward(&f.rnn);
    CHECK(f.lf[0].W_ih[0] == snap[0], "order: Backward before Adjust ignored after Errors");

    // composite applies lr_base * lr_multiplier before layer heuristic, then decays
    f.rnn.Step_Adjust(&f.rnn);
    CHECK(f.rnn._adj_done, "lr: composite Adjust done");
    CHECK_NEAR(f.layers[0].lr, 0.0205f, 1e-6f, "lr: scheduled + heuristic");
    CHECK_NEAR(f.layers[0].mse, 4.0f, 1e-6f, "lr: mse updated");
    CHECK_NEAR(f.layers[0].lr_multiplier, 0.5f, 1e-6f, "lr: multiplier decayed");
    CHECK(f.layers[0].samples_trained == 1, "lr: samples_trained");

    f.rnn.Step_Backward(&f.rnn);
    CHECK(!f.rnn._fwd_done && !f.rnn._err_done && !f.rnn._adj_done, "order: composite flags cleared");
    CHECK(!f.layers[0]._fwd_done && !f.layers[0]._err_done && !f.layers[0]._adj_done,
          "order: layer flags cleared");
    CHECK_NEAR(f.lf[0].b_y[0], 0.041f, 1e-5f, "order: b_y updated");
    CHECK_NEAR(f.lf[0].W_hy[0], 1.041f, 1e-5f, "order: W_hy updated");
    rnn_fixture_free(&f);

    // active_len is copied into every layer at Step_Forward
    CHECK(rnn_fixture_setup(&f, 1, 1, 1, 1, 3, TANH, LINEAR, LOSS_MSE, false, false, 0, 0, LINEAR, LOSS_MSE),
          "active: setup");
    f.rnn.active_len = 2;
    CHECK(rnn_fixture_create(&f), "active: Create");
    CHECK(f.layers[0].active_len == 3, "active: layer initially seq_len");
    f.rnn.Step_Forward(&f.rnn);
    CHECK((f.layers[0].active_len == 2) && (f.layers[0]._steps == 2), "active: synced to 2");
    f.rnn.active_len = 3;
    f.rnn.Step_Forward(&f.rnn);
    CHECK((f.layers[0].active_len == 3) && (f.layers[0]._steps == 3), "active: synced to 3");
    rnn_fixture_free(&f);

    // dense mode rejects shorter active_len at Step_Forward without sync
    CHECK(rnn_fixture_setup(&f, 1, 2, 2, 2, 2, TANH, LINEAR, LOSS_MSE, false, true, 3, 2, LINEAR, LOSS_MSE),
          "active: dense setup");
    CHECK(rnn_fixture_create(&f), "active: dense Create");
    f.rnn.active_len = 1;
    f.rnn.Step_Forward(&f.rnn);
    CHECK(!f.rnn._fwd_done && (f.layers[0].active_len == 2), "active: dense short active_len no-op");
    rnn_fixture_free(&f);
}

static void test_single_layer_forward_and_loss(void) {
    RnnFixture f;

    // MSE single layer, hand-checked forward
    CHECK(rnn_fixture_setup(&f, 1, 1, 1, 1, 2, LINEAR, LINEAR, LOSS_MSE, false, false, 0, 0, LINEAR, LOSS_MSE),
          "single: setup mse");
    CHECK(rnn_fixture_create(&f), "single: Create mse");

    const float flat[5] = {2.0f, 0.5f, 3.0f, 4.0f, -1.0f};
    CHECK(f.layers[0].Set_Weights(&f.layers[0], flat, 5), "single: Set_Weights");

    f.lf[0].x[0] = 1.0f;
    f.lf[0].x[1] = 2.0f;
    f.targets[0] = 1.0f;
    f.targets[1] = 2.0f;

    f.rnn.Step_Forward(&f.rnn);
    CHECK(f.rnn._fwd_done && (f.layers[0]._steps == 2), "single: forward flags/steps");
    CHECK_NEAR(f.lf[0].a[0], 2.5f, 1e-5f, "single: a0");
    CHECK_NEAR(f.lf[0].a[1], 12.0f, 1e-5f, "single: a1");
    CHECK_NEAR(f.lf[0].h[0], 2.5f, 1e-5f, "single: h0");
    CHECK_NEAR(f.lf[0].h[1], 12.0f, 1e-5f, "single: h1");
    CHECK_NEAR(f.lf[0].y[0], 9.0f, 1e-5f, "single: y0");
    CHECK_NEAR(f.lf[0].y[1], 47.0f, 1e-5f, "single: y1");

    // wrong target length is a no-op and leaves flags unchanged
    f_vector_t bad_tgt = {f.targets, 3};
    f.rnn.Step_Errors(&f.rnn, &bad_tgt);
    CHECK(f.rnn._fwd_done && !f.rnn._err_done && !f.layers[0]._err_done, "single: bad target length no-op");

    f_vector_t tgt = {f.targets, 2};
    f.rnn.Step_Errors(&f.rnn, &tgt);
    CHECK(f.rnn._err_done && f.layers[0]._err_done, "single: errors set");
    CHECK_NEAR(f.layers[0].de_dy.ptr[0], 16.0f, 1e-5f, "single: de_dy0");
    CHECK_NEAR(f.layers[0].de_dy.ptr[1], 90.0f, 1e-5f, "single: de_dy1");

    float saved[5];
    CHECK(f.rnn.Get_Weights(&f.rnn, saved, 5), "single: Get before update");
    f.rnn.Step_Adjust(&f.rnn);
    f.rnn.Step_Backward(&f.rnn);
    float updated[5];
    CHECK(f.rnn.Get_Weights(&f.rnn, updated, 5), "single: Get after update");
    CHECK(!f.rnn._fwd_done && !f.rnn._err_done && !f.rnn._adj_done, "single: flags cleared");
    CHECK(memcmp(saved, updated, sizeof(saved)) != 0, "single: weights updated");
    CHECK(all_finite_buf(updated, 5), "single: updated weights finite");
    rnn_fixture_free(&f);

    // variable active_len shorter than seq_len
    CHECK(rnn_fixture_setup(&f, 1, 1, 1, 1, 2, LINEAR, LINEAR, LOSS_MSE, false, false, 0, 0, LINEAR, LOSS_MSE),
          "single: setup short active");
    f.rnn.active_len = 1;
    CHECK(rnn_fixture_create(&f), "single: Create short active");
    CHECK(f.layers[0].Set_Weights(&f.layers[0], flat, 5), "single: short Set_Weights");
    f.lf[0].x[0] = 1.0f;
    f.lf[0].x[1] = 2.0f;
    f.targets[0] = 5.0f;
    f_vector_t short_tgt = {f.targets, 1};
    f.rnn.Step_Forward(&f.rnn);
    CHECK((f.layers[0].active_len == 1) && (f.layers[0]._steps == 1), "single: short steps");
    CHECK_NEAR(f.lf[0].y[0], 9.0f, 1e-5f, "single: short y0");
    CHECK_NEAR(f.lf[0].y[1], 0.0f, 1e-6f, "single: short y1 untouched");
    f.rnn.Step_Errors(&f.rnn, &short_tgt);
    CHECK(f.rnn._err_done, "single: short errors done");
    CHECK_NEAR(f.layers[0].de_dy.ptr[0], 8.0f, 1e-5f, "single: short de_dy");
    rnn_fixture_free(&f);

    // CE + SOFTMAX output
    CHECK(rnn_fixture_setup(&f, 1, 1, 2, 2, 2, TANH, SOFTMAX, LOSS_CROSS_ENTROPY, false, false, 0, 0, LINEAR, LOSS_MSE),
          "single: setup ce");
    CHECK(rnn_fixture_create(&f), "single: Create ce");
    f.rnn.Init_Weights_Seeded(&f.rnn, 0.0f, 99u);
    f.lf[0].x[0] = 0.3f;
    f.lf[0].x[1] = -0.4f;
    f.targets[0] = 1.0f;
    f.targets[1] = 0.0f;
    f.targets[2] = 0.0f;
    f.targets[3] = 1.0f;
    f_vector_t ce_tgt = {f.targets, 4};
    f.rnn.Step_Forward(&f.rnn);
    for (int t = 0; t < 2; ++t) {
        const float y0 = f.lf[0].y[(t * 2) + 0];
        const float y1 = f.lf[0].y[(t * 2) + 1];
        CHECK((y0 > 0.0f) && (y1 > 0.0f), "single ce: positive softmax");
        CHECK_NEAR(y0 + y1, 1.0f, 1e-5f, "single ce: sum to 1");
    }
    f.rnn.Step_Errors(&f.rnn, &ce_tgt);
    CHECK(f.rnn._err_done, "single ce: errors done");
    CHECK_NEAR(f.layers[0].de_dy.ptr[0], -1.0f / f.lf[0].y[0], 1e-5f, "single ce: seeded de_dy0");
    CHECK_NEAR(f.layers[0].de_dy.ptr[1], 0.0f, 1e-6f, "single ce: seeded de_dy1");
    f.rnn.Step_Adjust(&f.rnn);
    f.rnn.Step_Backward(&f.rnn);
    CHECK(!f.rnn._fwd_done && !f.rnn._err_done && !f.rnn._adj_done, "single ce: flags cleared");
    rnn_fixture_free(&f);

    // CE without SOFTMAX output is a no-op
    CHECK(rnn_fixture_setup(&f, 1, 1, 2, 2, 1, TANH, LINEAR, LOSS_CROSS_ENTROPY, false, false, 0, 0, LINEAR, LOSS_MSE),
          "single: setup ce mismatch");
    CHECK(rnn_fixture_create(&f), "single: Create ce mismatch");
    f.rnn.Init_Weights_Seeded(&f.rnn, 0.0f, 7u);
    f.lf[0].x[0] = 0.25f;
    f.targets[0] = 1.0f;
    f.targets[1] = 0.0f;
    f_vector_t mism_tgt = {f.targets, 2};
    f.rnn.Step_Forward(&f.rnn);
    float snap[MAX_WEIGHTS];
    const int total = rnn_fixture_total(&f);
    CHECK(f.rnn.Get_Weights(&f.rnn, snap, total), "single ce mismatch: snapshot");
    f.rnn.Step_Errors(&f.rnn, &mism_tgt);
    CHECK(f.rnn._fwd_done && !f.rnn._err_done && !f.layers[0]._err_done, "single ce mismatch: no-op");
    f.rnn.Step_Adjust(&f.rnn);
    CHECK(!f.rnn._adj_done, "single ce mismatch: adjust no-op");
    f.rnn.Step_Backward(&f.rnn);
    float after[MAX_WEIGHTS];
    CHECK(f.rnn.Get_Weights(&f.rnn, after, total), "single ce mismatch: after Get");
    CHECK(memcmp(snap, after, sizeof(float) * (size_t)total) == 0, "single ce mismatch: weights unchanged");
    rnn_fixture_free(&f);
}

static void test_stacked_forward_backward(void) {
    RnnFixture f;

    CHECK(rnn_fixture_setup(&f, 2, 2, 2, 2, 2, LINEAR, LINEAR, LOSS_MSE, false, false, 0, 0, LINEAR, LOSS_MSE),
          "stack: setup");
    CHECK(rnn_fixture_create(&f), "stack: Create");
    f.rnn.Init_Weights_Seeded(&f.rnn, 0.0f, 321u);

    f.lf[0].x[0] = 0.2f;
    f.lf[0].x[1] = -0.1f;
    f.lf[0].x[2] = 0.4f;
    f.lf[0].x[3] = -0.3f;

    f.targets[0] = 0.5f;
    f.targets[1] = -0.4f;
    f.targets[2] = 0.2f;
    f.targets[3] = 0.1f;

    CHECK(f.layers[1].x.ptr == f.layers[0].y.ptr, "stack: x/y alias");
    CHECK(f.layers[1].x.len == f.layers[0].y.len, "stack: x/y length alias");
    CHECK(f.layers[1].de_dx.ptr == f.layers[0].de_dy.ptr, "stack: de_dx/de_dy alias");
    CHECK(f.layers[1].de_dx.len == f.layers[0].de_dy.len, "stack: de length alias");

    const int total = rnn_fixture_total(&f);
    float     saved[MAX_WEIGHTS];

    CHECK(f.rnn.Get_Weights(&f.rnn, saved, total), "stack: Get saved");
    f.rnn.Step_Forward(&f.rnn);

    // Recompute layer 1 forward from layer 0's chained y (LINEAR everywhere)
    const LayerFixture *l1 = &f.lf[1];
    float               hprev[4] = {0.0f};
    float               hcur[4]  = {0.0f};

    for (int t = 0; t < l1->T; ++t) {
        for (int j = 0; j < l1->H; ++j) {
            float sum = l1->b_h[j];

            for (int i = 0; i < l1->I; ++i) {
                sum += l1->W_ih[(j * l1->I) + i] * f.layers[0].y.ptr[(t * l1->I) + i];
            }

            for (int i = 0; i < l1->H; ++i) {
                sum += l1->W_hh[(j * l1->H) + i] * hprev[i];
            }

            CHECK_NEAR(f.layers[1].a.ptr[(t * l1->H) + j], sum, 1e-5f, "stack: layer1 a");
            hcur[j] = sum;
        }

        for (int k = 0; k < l1->O; ++k) {
            float sum = l1->b_y[k];

            for (int j = 0; j < l1->H; ++j) {
                sum += l1->W_hy[(k * l1->H) + j] * hcur[j];
            }

            CHECK_NEAR(f.layers[1].y.ptr[(t * l1->O) + k], sum, 1e-5f, "stack: layer1 y");
        }

        memcpy(hprev, hcur, sizeof(float) * (size_t)l1->H);
    }

    f_vector_t tgt = {f.targets, 4};
    f.rnn.Step_Errors(&f.rnn, &tgt);
    CHECK(f.rnn._err_done && f.layers[0]._err_done && f.layers[1]._err_done, "stack: errors done");
    CHECK(f.layers[0].de_dy.ptr == f.layers[1].de_dx.ptr, "stack: backward propagation pointer");
    CHECK(any_nonzero(f.layers[0].de_dy.ptr, 4), "stack: layer0 receives upstream from layer1");
    CHECK_NEAR(f.layers[1].de_dy.ptr[0], 2.0f * (f.layers[1].y.ptr[0] - f.targets[0]), 1e-5f,
               "stack: layer1 de_dy seeded");

    f.rnn.Step_Adjust(&f.rnn);
    f.rnn.Step_Backward(&f.rnn);
    CHECK(!f.rnn._fwd_done && !f.rnn._err_done && !f.rnn._adj_done, "stack: composite flags cleared");
    CHECK(!f.layers[0]._fwd_done && !f.layers[1]._fwd_done, "stack: layer flags cleared");

    float updated[MAX_WEIGHTS];
    CHECK(f.rnn.Get_Weights(&f.rnn, updated, total), "stack: Get updated");
    CHECK(memcmp(saved, updated, sizeof(float) * (size_t)total) != 0, "stack: weights updated");
    rnn_fixture_free(&f);
}

static void test_stacked_gradients(void) {
    RnnFixture f;

    CHECK(rnn_fixture_setup(&f, 2, 2, 2, 2, 2, TANH, LINEAR, LOSS_MSE, false, false, 0, 0, LINEAR, LOSS_MSE),
          "sgrad: setup");
    CHECK(rnn_fixture_create(&f), "sgrad: Create");
    f.rnn.Init_Weights_Seeded(&f.rnn, 0.0f, 777u);

    f.lf[0].x[0] = 0.25f;
    f.lf[0].x[1] = -0.5f;
    f.lf[0].x[2] = 0.75f;
    f.lf[0].x[3] = 0.1f;

    f.targets[0] = 0.3f;
    f.targets[1] = -0.2f;
    f.targets[2] = 0.4f;
    f.targets[3] = 0.15f;

    const int total = rnn_fixture_total(&f);
    float    *saved   = calloc((size_t)total, sizeof(float));
    float    *updated = calloc((size_t)total, sizeof(float));
    float    *flat    = calloc((size_t)total, sizeof(float));

    if ((saved == NULL) || (updated == NULL) || (flat == NULL)) {
        CHECK(0, "sgrad: alloc");
        free(saved);
        free(updated);
        free(flat);
        rnn_fixture_free(&f);
        return;
    }

    CHECK(f.rnn.Get_Weights(&f.rnn, saved, total), "sgrad: Get saved");
    f_vector_t tgt = {f.targets, 4};
    f.rnn.Step_Forward(&f.rnn);
    f.rnn.Step_Errors(&f.rnn, &tgt);
    f.rnn.Step_Adjust(&f.rnn);

    float lr_used[MAX_LAYERS] = {0.0f};

    for (int k = 0; k < f.layers_len; ++k) {
        lr_used[k] = f.layers[k].lr;
        CHECK(isfinite(lr_used[k]) && (lr_used[k] > 0.0f), "sgrad: lr used");
    }

    f.rnn.Step_Backward(&f.rnn);
    CHECK(f.rnn.Get_Weights(&f.rnn, updated, total), "sgrad: Get updated");

    const float eps = 1e-3f;
    int         mismatches = 0;
    int         off = 0;

    for (int p = 0; p < total; ++p) {
        const float w0 = saved[p];

        memcpy(flat, saved, sizeof(float) * (size_t)total);
        flat[p] = w0 + eps;
        rnn_load_flat_layers(&f, flat);
        const float e_plus = rnn_fixture_loss(&f, &tgt);

        memcpy(flat, saved, sizeof(float) * (size_t)total);
        flat[p] = w0 - eps;
        rnn_load_flat_layers(&f, flat);
        const float e_minus = rnn_fixture_loss(&f, &tgt);

        if ((p >= off) && (p >= (off + f.lf[0].total))) {
            // placed after off update check below
        }

        const int layer_idx = (p < f.lf[0].total) ? 0 : 1;
        const float num  = (e_plus - e_minus) / (2.0f * eps);
        const float ana  = (w0 - updated[p]) / lr_used[layer_idx];
        const float diff = fabsf(num - ana);
        const float tol  = 3e-3f + 2e-2f * fabsf(ana);

        if (!(diff <= tol)) {
            mismatches++;
            printf("FAIL sgrad: param %d num=%g ana=%g diff=%g\n", p, (double)num, (double)ana, (double)diff);
        }

        off += 0;
    }

    rnn_load_flat_layers(&f, saved);
    CHECK(mismatches == 0, "sgrad: stacked numerical gradients");

    free(saved);
    free(updated);
    free(flat);
    rnn_fixture_free(&f);
}

static void test_dense_mse(void) {
    RnnFixture f;

    CHECK(rnn_fixture_setup(&f, 1, 2, 2, 2, 2, TANH, LINEAR, LOSS_MSE, false, true, 3, 2, LINEAR, LOSS_MSE),
          "dmse: setup");
    CHECK(rnn_fixture_create(&f), "dmse: Create");
    f.rnn.Init_Weights_Seeded(&f.rnn, 0.0f, 444u);

    f.lf[0].x[0] = 0.2f;
    f.lf[0].x[1] = -0.3f;
    f.lf[0].x[2] = 0.5f;
    f.lf[0].x[3] = 0.1f;
    f.targets[0] = 0.4f;
    f.targets[1] = -0.2f;

    CHECK(f.rnn.pages == &f.pages_wrap, "dmse: pages bound");
    CHECK(f.rnn.dense._is_safe && (f.rnn.dense.layers.len == 2), "dmse: dense head created");
    CHECK(f.pages[0].x.ptr == f.layers[0].y.ptr, "dmse: flattened input alias");
    CHECK(f.pages[0].x.len == f.layers[0].y.len, "dmse: flattened input length");

    const int total = rnn_fixture_total(&f);
    float     saved[MAX_WEIGHTS];

    CHECK(f.rnn.Get_Weights(&f.rnn, saved, total), "dmse: Get saved");
    f.rnn.Step_Forward(&f.rnn);
    CHECK(f.rnn._fwd_done && f.rnn.dense._fwd_done && f.layers[0]._fwd_done, "dmse: forward flags");

    // wrong dense target length is a no-op
    f_vector_t bad_tgt = {f.targets, 3};
    f.rnn.Step_Errors(&f.rnn, &bad_tgt);
    CHECK(f.rnn._fwd_done && !f.rnn._err_done && !f.rnn.dense._err_done && !f.layers[0]._err_done,
          "dmse: bad target length no-op");

    f_vector_t tgt = {f.targets, 2};
    f.rnn.Step_Errors(&f.rnn, &tgt);
    CHECK(f.rnn._err_done && f.rnn.dense._err_done && f.layers[0]._err_done, "dmse: errors done");
    CHECK(any_nonzero(f.pages[0].de_dy.ptr, f.pages[0].de_dy.len), "dmse: dense layer0 de_dy populated");
    CHECK(any_nonzero(f.layers[0].de_dy.ptr, f.layers[0].de_dy.len), "dmse: RNN receives dense input grad");

    f.rnn.Step_Adjust(&f.rnn);
    CHECK(f.rnn._adj_done && f.rnn.dense._adj_done && f.layers[0]._adj_done, "dmse: adjust done");

    f.rnn.Step_Backward(&f.rnn);
    CHECK(!f.rnn._fwd_done && !f.rnn._err_done && !f.rnn._adj_done, "dmse: composite flags cleared");
    CHECK(!f.rnn.dense._fwd_done && !f.rnn.dense._err_done && !f.rnn.dense._adj_done,
          "dmse: dense flags cleared");
    CHECK(!f.layers[0]._fwd_done && !f.layers[0]._err_done && !f.layers[0]._adj_done,
          "dmse: RNN flags cleared");

    float updated[MAX_WEIGHTS];
    CHECK(f.rnn.Get_Weights(&f.rnn, updated, total), "dmse: Get updated");

    const int layer_off = f.lf[0].total;

    CHECK(memcmp(saved, updated, sizeof(float) * (size_t)layer_off) != 0, "dmse: RNN weights updated");
    CHECK(memcmp(saved + layer_off, updated + layer_off,
                 sizeof(float) * (size_t)(total - layer_off)) != 0,
          "dmse: dense weights updated");
    rnn_fixture_free(&f);
}

static void test_dense_ce(void) {
    RnnFixture f;

    CHECK(rnn_fixture_setup(&f, 1, 2, 2, 2, 2, TANH, LINEAR, LOSS_MSE, false, true, 3, 2, SOFTMAX, LOSS_CROSS_ENTROPY),
          "dce: setup");
    CHECK(rnn_fixture_create(&f), "dce: Create");
    CHECK(f.rnn.dense.loss_type == LOSS_CROSS_ENTROPY, "dce: dense loss configured");
    f.rnn.Init_Weights_Seeded(&f.rnn, 0.0f, 2026u);

    f.lf[0].x[0] = 0.2f;
    f.lf[0].x[1] = -0.4f;
    f.lf[0].x[2] = 0.6f;
    f.lf[0].x[3] = -0.1f;
    f.targets[0] = 1.0f;
    f.targets[1] = 0.0f;

    f_vector_t tgt = {f.targets, 2};
    const float loss0 = rnn_fixture_loss(&f, &tgt);

    const int iters = 250;

    for (int it = 0; it < iters; ++it) {
        f.rnn.Step_Forward(&f.rnn);
        f.rnn.Step_Errors(&f.rnn, &tgt);
        f.rnn.Step_Adjust(&f.rnn);
        f.rnn.Step_Backward(&f.rnn);
    }

    const float loss1 = rnn_fixture_loss(&f, &tgt);

    CHECK(isfinite(loss0) && isfinite(loss1), "dce: finite losses");
    CHECK(loss1 < loss0, "dce: loss decreased");

    const int total = rnn_fixture_total(&f);
    float     w[MAX_WEIGHTS];
    CHECK(f.rnn.Get_Weights(&f.rnn, w, total), "dce: Get after training");
    CHECK(all_finite_buf(w, total), "dce: finite weights");
    rnn_fixture_free(&f);

    // Cross-entropy without SOFTMAX is a no-op on the dense head
    CHECK(rnn_fixture_setup(&f, 1, 2, 2, 2, 2, TANH, LINEAR, LOSS_MSE, false, true, 3, 2, LINEAR, LOSS_CROSS_ENTROPY),
          "dce mismatch: setup");
    CHECK(rnn_fixture_create(&f), "dce mismatch: Create");
    f.rnn.Init_Weights_Seeded(&f.rnn, 0.0f, 2026u);
    f.lf[0].x[0] = 0.2f;
    f.lf[0].x[1] = -0.4f;
    f.lf[0].x[2] = 0.6f;
    f.lf[0].x[3] = -0.1f;
    f.targets[0] = 1.0f;
    f.targets[1] = 0.0f;

    const int total2 = rnn_fixture_total(&f);
    float     snap[MAX_WEIGHTS];
    float     after[MAX_WEIGHTS];
    CHECK(f.rnn.Get_Weights(&f.rnn, snap, total2), "dce mismatch: snapshot");
    f.rnn.Step_Forward(&f.rnn);
    f.rnn.Step_Errors(&f.rnn, &tgt);
    CHECK(f.rnn._fwd_done && !f.rnn._err_done, "dce mismatch: composite no-op");
    CHECK(f.rnn.dense._fwd_done && !f.rnn.dense._err_done, "dce mismatch: dense no-op");
    CHECK(!f.layers[0]._err_done, "dce mismatch: RNN layer no-op");
    f.rnn.Step_Adjust(&f.rnn);
    CHECK(!f.rnn._adj_done && !f.rnn.dense._adj_done && !f.layers[0]._adj_done,
          "dce mismatch: adjust no-op");
    f.rnn.Step_Backward(&f.rnn);
    CHECK(f.rnn.Get_Weights(&f.rnn, after, total2), "dce mismatch: after Get");
    CHECK(memcmp(snap, after, sizeof(float) * (size_t)total2) == 0, "dce mismatch: weights unchanged");
    rnn_fixture_free(&f);
}

static void test_dense_lifecycle(void) {
    RnnFixture f;

    CHECK(rnn_fixture_setup(&f, 1, 2, 2, 2, 2, TANH, LINEAR, LOSS_MSE, false, true, 3, 2, LINEAR, LOSS_MSE),
          "dlife: setup");
    CHECK(rnn_fixture_create(&f), "dlife: Create");
    CHECK(f.rnn._is_safe && f.rnn.dense._is_safe, "dlife: safe");

    const int orig_active = f.rnn.active_len;
    const g_loss_type_t orig_loss = f.rnn.loss_type;

    // invalid re-Create keeps the previous valid configuration
    CHECK(!f.rnn.Create(&f.rnn, f.layers, 0, &f.pages_wrap), "dlife: invalid re-Create rejected");
    CHECK(f.rnn._is_safe && (f.rnn.layers == f.layers) && (f.rnn.pages == &f.pages_wrap),
          "dlife: invalid re-Create preserves previous");

    // valid re-Create releases and rebuilds the dense head
    CHECK(rnn_fixture_create(&f), "dlife: valid re-Create");
    CHECK(f.rnn._is_safe && f.rnn.dense._is_safe && (f.rnn.dense.layers.len == 2),
          "dlife: re-Create dense");
    CHECK(f.layers[0]._is_safe, "dlife: layers survive re-Create");

    f.rnn.Destroy(&f.rnn);
    CHECK(!f.rnn._is_safe && (f.rnn.layers == NULL) && (f.rnn.pages == NULL), "dlife: Destroy cleared views");
    CHECK(!f.rnn._fwd_done && !f.rnn._err_done && !f.rnn._adj_done, "dlife: Destroy cleared flags");
    CHECK(!f.rnn.dense._is_safe, "dlife: dense head destroyed");
    CHECK(f.layers[0]._is_safe && (f.lf[0].W_ih != NULL), "dlife: layers remain caller-owned safe");
    CHECK((f.rnn.active_len == orig_active) && (f.rnn.loss_type == orig_loss),
          "dlife: Destroy preserves config");
    CHECK((f.rnn.dense_resources.layers == f.dense_layers) &&
              (f.rnn.dense_resources.neurons == f.dense_desc) &&
              (f.rnn.dense_resources.layers_len == 2),
          "dlife: Destroy preserves dense_resources");
    CHECK(f.rnn.pages == NULL, "dlife: caller pages remain untouched");
    CHECK(f.pages[0].w.ptr != NULL, "dlife: page buffers remain caller-owned");

    f.rnn.Destroy(NULL);
    CHECK(1, "dlife: static Destroy NULL tolerated");
    rnn_fixture_free(&f);
}

static void test_weight_api(void) {
    RnnFixture f;

    CHECK(rnn_fixture_setup(&f, 2, 2, 2, 2, 2, TANH, LINEAR, LOSS_MSE, true, true, 3, 2, LINEAR, LOSS_MSE),
          "wapi: setup");
    CHECK(rnn_fixture_create(&f), "wapi: Create");
    f.rnn.Init_Weights_Seeded(&f.rnn, 0.0f, 55u);

    const int total = rnn_fixture_total(&f);
    float    *expected = calloc((size_t)total, sizeof(float));
    float    *src      = calloc((size_t)total, sizeof(float));
    float    *dst      = calloc((size_t)total, sizeof(float));

    CHECK((expected != NULL) && (src != NULL) && (dst != NULL), "wapi: alloc");

    if ((expected == NULL) || (src == NULL) || (dst == NULL)) {
        free(expected);
        free(src);
        free(dst);
        rnn_fixture_free(&f);
        return;
    }

    int off = 0;

    for (int k = 0; k < f.layers_len; ++k) {
        const int ltot = f.lf[k].total;

        CHECK(f.layers[k].Get_Weights(&f.layers[k], expected + off, ltot), "wapi: layer flat");
        off += ltot;
    }

    for (int p = 0; p < 2; ++p) {
        const int n = f.pages[p].w.row * f.pages[p].w.col;

        memcpy(expected + off, f.pages[p].w.ptr, sizeof(float) * (size_t)n);
        off += n;
    }

    CHECK(off == total, "wapi: expected total");
    CHECK(f.rnn.Get_Weights(&f.rnn, dst, total), "wapi: Get_Weights");
    CHECK(memcmp(dst, expected, sizeof(float) * (size_t)total) == 0, "wapi: layout matches layers + dense");
    CHECK(!f.rnn.Get_Weights(&f.rnn, NULL, total), "wapi: Get NULL dst rejected");
    CHECK(!f.rnn.Get_Weights(&f.rnn, dst, total - 1), "wapi: Get wrong count rejected");

    for (int i = 0; i < total; ++i) {
        src[i] = 0.0625f * (float)(i + 1);
    }

    // make every velocity buffer non-zero before Set_Weights
    for (int k = 0; k < f.layers_len; ++k) {
        LayerFixture *lf = &f.lf[k];

        lf->vW_ih[0] = 0.5f;
        lf->vb_h[0]  = 0.5f;
        lf->vW_hh[0] = 0.5f;
        lf->vW_hy[0] = 0.5f;
        lf->vb_y[0]  = 0.5f;
    }

    for (int p = 0; p < 2; ++p) {
        f.pages[p].velocity.ptr[0] = 0.5f;
    }

    CHECK(f.rnn.Set_Weights(&f.rnn, src, total), "wapi: Set_Weights");
    CHECK(f.rnn.Get_Weights(&f.rnn, dst, total), "wapi: Get after Set");
    CHECK(memcmp(dst, src, sizeof(float) * (size_t)total) == 0, "wapi: round trip");

    for (int k = 0; k < f.layers_len; ++k) {
        LayerFixture *lf = &f.lf[k];

        CHECK(all_zero(lf->vW_ih, lf->H * lf->I) && all_zero(lf->vb_h, lf->H) &&
                  all_zero(lf->vW_hh, lf->H * lf->H) && all_zero(lf->vW_hy, lf->O * lf->H) &&
                  all_zero(lf->vb_y, lf->O),
              "wapi: layer velocities cleared on Set");
    }

    for (int p = 0; p < 2; ++p) {
        const int n = f.pages[p].velocity.row * f.pages[p].velocity.col;
        CHECK(all_zero(f.pages[p].velocity.ptr, n), "wapi: dense velocities cleared on Set");
    }

    // failures leave weights and velocities unchanged
    for (int k = 0; k < f.layers_len; ++k) {
        LayerFixture *lf = &f.lf[k];

        lf->vW_ih[0] = 0.25f;
        lf->vb_h[0]  = 0.25f;
        lf->vW_hh[0] = 0.25f;
        lf->vW_hy[0] = 0.25f;
        lf->vb_y[0]  = 0.25f;
    }

    for (int p = 0; p < 2; ++p) {
        f.pages[p].velocity.ptr[0] = 0.25f;
    }

    CHECK(!f.rnn.Set_Weights(&f.rnn, NULL, total), "wapi: NULL src rejected");
    CHECK(!f.rnn.Set_Weights(&f.rnn, src, total - 1), "wapi: wrong count rejected");

    const float keep_last = src[total - 1];
    src[total - 1]         = INFINITY;
    CHECK(!f.rnn.Set_Weights(&f.rnn, src, total), "wapi: non-finite rejected");
    src[total - 1] = keep_last;

    CHECK(f.rnn.Get_Weights(&f.rnn, dst, total), "wapi: Get after failures");
    CHECK(memcmp(dst, src, sizeof(float) * (size_t)total) == 0, "wapi: weights unchanged on failure");

    for (int k = 0; k < f.layers_len; ++k) {
        LayerFixture *lf = &f.lf[k];

        CHECK((lf->vW_ih[0] == 0.25f) && (lf->vb_h[0] == 0.25f) && (lf->vW_hh[0] == 0.25f) &&
                  (lf->vW_hy[0] == 0.25f) && (lf->vb_y[0] == 0.25f),
              "wapi: layer velocities unchanged on failure");
    }

    for (int p = 0; p < 2; ++p) {
        CHECK(f.pages[p].velocity.ptr[0] == 0.25f, "wapi: dense velocities unchanged on failure");
    }

    // mid-sample Set rejected, Get allowed
    f.rnn.Step_Forward(&f.rnn);
    CHECK(f.rnn._fwd_done, "wapi: mid-sample forward");
    CHECK(!f.rnn.Set_Weights(&f.rnn, src, total), "wapi: Set rejected mid-sample");
    CHECK(f.rnn.Get_Weights(&f.rnn, dst, total), "wapi: Get allowed mid-sample");
    CHECK(memcmp(dst, src, sizeof(float) * (size_t)total) == 0, "wapi: mid-sample Get matches");

    for (int k = 0; k < f.layers_len; ++k) {
        LayerFixture *lf = &f.lf[k];

        CHECK((lf->vW_ih[0] == 0.25f) && (lf->vb_h[0] == 0.25f) && (lf->vW_hh[0] == 0.25f) &&
                  (lf->vW_hy[0] == 0.25f) && (lf->vb_y[0] == 0.25f),
              "wapi: layer velocities unchanged mid-sample");
    }

    free(expected);
    free(src);
    free(dst);
    rnn_fixture_free(&f);
}

// -----------------------------------------------------------------------------
// Main

int main(void) {
    test_lifecycle_validation();
    test_seeded_init();
    test_order_lr_and_active_sync();
    test_single_layer_forward_and_loss();
    test_stacked_forward_backward();
    test_stacked_gradients();
    test_dense_mse();
    test_dense_ce();
    test_dense_lifecycle();
    test_weight_api();

    printf("%d checks, %d failures\n", g_checks, g_failures);

    return g_failures ? 1 : 0;
}

// -----------------------------------------------------------------------------
// End of File
