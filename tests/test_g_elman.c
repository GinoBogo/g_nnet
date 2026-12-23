/**
 * @file test_g_elman.c
 *
 * @brief Regression tests for the g_elman Elman recurrent layer.
 *
 * @date December, 2026
 * @author Gino Francesco Bogo
 * @copyright Copyright (c) 2026 Gino Francesco Bogo. MIT License.
 * @version 1.0.0
 */

// -----------------------------------------------------------------------------
// Build & run:
//   gcc -std=c11 -Wall -Wextra -pedantic -fsanitize=address,undefined -I src
//       src/g_act_func.c src/g_container.c src/g_page.c src/g_random.c
//       src/g_elman.c tests/test_g_elman.c -lm -o /tmp/opencode/test_g_elman
//   /tmp/opencode/test_g_elman
// -----------------------------------------------------------------------------

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "g_elman.h"
#include "g_page.h"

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
// Fixture

typedef struct ElmanFixture {
    int I, H, O, T;
    int total;
    g_loss_type_t loss;

    float *W_ih, *b_h, *W_hh, *W_hy, *b_y;
    float *gW_ih, *gb_h, *gW_hh, *gW_hy, *gb_y;
    float *vW_ih, *vb_h, *vW_hh, *vW_hy, *vb_y;
    float *h_init, *h_prev;

    float *x, *a, *h, *dh_da, *o, *y, *dy_do, *de_dy, *de_dx;
    float *da, *dh;

    float *targets;
    float *af_h, *af_y;

    g_elman_t net;
} ElmanFixture;

static float *alloc_f(int n) {
    return calloc((size_t)(n > 0 ? n : 1), sizeof(float));
}

static int fixture_init(ElmanFixture    *f,
                        int              I,
                        int              H,
                        int              O,
                        int              T,
                        g_act_func_type_t act_h,
                        g_act_func_type_t act_y,
                        g_loss_type_t    loss,
                        bool             with_velocity,
                        bool             with_h_init,
                        bool             with_de_dx) {
    memset(f, 0, sizeof(*f));

    f->I     = I;
    f->H     = H;
    f->O     = O;
    f->T     = T;
    f->total = H * I + H + H * H + O * H + O;
    f->loss  = loss;

    f->W_ih = alloc_f(H * I);
    f->b_h  = alloc_f(H);
    f->W_hh = alloc_f(H * H);
    f->W_hy = alloc_f(O * H);
    f->b_y  = alloc_f(O);

    f->gW_ih = alloc_f(H * I);
    f->gb_h  = alloc_f(H);
    f->gW_hh = alloc_f(H * H);
    f->gW_hy = alloc_f(O * H);
    f->gb_y  = alloc_f(O);

    if (with_velocity) {
        f->vW_ih = alloc_f(H * I);
        f->vb_h  = alloc_f(H);
        f->vW_hh = alloc_f(H * H);
        f->vW_hy = alloc_f(O * H);
        f->vb_y  = alloc_f(O);
    }

    f->h_init = with_h_init ? alloc_f(H) : NULL;
    f->h_prev = alloc_f(H);

    f->x     = alloc_f(T * I);
    f->a     = alloc_f(T * H);
    f->h     = alloc_f(T * H);
    f->dh_da = alloc_f(T * H);
    f->o     = alloc_f(T * O);
    f->y     = alloc_f(T * O);
    f->dy_do = alloc_f(T * O);
    f->de_dy = alloc_f(T * O);
    f->de_dx = with_de_dx ? alloc_f(T * I) : NULL;

    f->da = alloc_f(H);
    f->dh = alloc_f(H);

    f->targets = alloc_f(T * O);

    if ((act_h == LEAKY_RELU) || (act_h == ELU)) {
        f->af_h    = alloc_f(1);
        f->af_h[0] = 0.1f;
    }

    int af_y_len = 0;
    if ((act_y == LEAKY_RELU) || (act_y == ELU)) {
        af_y_len = 1;
    } else if (act_y == SOFTMAX) {
        af_y_len = 2;
    }
    if (af_y_len > 0) {
        f->af_y = alloc_f(af_y_len);
        if (act_y != SOFTMAX) {
            f->af_y[0] = 0.1f;
        }
    }

    if ((f->W_ih == NULL) || (f->b_h == NULL) || (f->W_hh == NULL) ||
        (f->W_hy == NULL) || (f->b_y == NULL) || (f->gW_ih == NULL) ||
        (f->gb_h == NULL) || (f->gW_hh == NULL) || (f->gW_hy == NULL) ||
        (f->gb_y == NULL) || (f->h_prev == NULL) || (f->x == NULL) ||
        (f->a == NULL) || (f->h == NULL) || (f->dh_da == NULL) ||
        (f->o == NULL) || (f->y == NULL) || (f->dy_do == NULL) ||
        (f->de_dy == NULL) || (f->da == NULL) || (f->dh == NULL) ||
        (f->targets == NULL) || (with_de_dx && (f->de_dx == NULL))) {
        return 0;
    }

    g_elman_t *n = &f->net;
    g_elman_vtable(n);

    n->in_size     = I;
    n->hidden_size = H;
    n->out_size    = O;
    n->seq_len     = T;
    n->active_len  = T;

    n->act_h_type = act_h;
    n->act_y_type = act_y;

    n->act_h_args.ptr = f->af_h;
    n->act_h_args.len = (f->af_h != NULL) ? 1 : 0;
    n->act_y_args.ptr = f->af_y;
    n->act_y_args.len = af_y_len;

    n->lr              = 0.01f;
    n->lr_base         = 0.0f;
    n->lr_decay        = 1.0f;
    n->lr_multiplier   = 1.0f;
    n->momentum        = with_velocity ? 0.9f : 0.0f;
    n->mse             = 0.0f;
    n->samples_trained = 0;

    n->W_ih = (f_matrix_t){f->W_ih, H, I};
    n->b_h  = (f_vector_t){f->b_h, H};
    n->W_hh = (f_matrix_t){f->W_hh, H, H};
    n->W_hy = (f_matrix_t){f->W_hy, O, H};
    n->b_y  = (f_vector_t){f->b_y, O};

    n->gW_ih = (f_matrix_t){f->gW_ih, H, I};
    n->gb_h  = (f_vector_t){f->gb_h, H};
    n->gW_hh = (f_matrix_t){f->gW_hh, H, H};
    n->gW_hy = (f_matrix_t){f->gW_hy, O, H};
    n->gb_y  = (f_vector_t){f->gb_y, O};

    if (with_velocity) {
        n->vW_ih = (f_matrix_t){f->vW_ih, H, I};
        n->vb_h  = (f_vector_t){f->vb_h, H};
        n->vW_hh = (f_matrix_t){f->vW_hh, H, H};
        n->vW_hy = (f_matrix_t){f->vW_hy, O, H};
        n->vb_y  = (f_vector_t){f->vb_y, O};
    } else {
        n->vW_ih = (f_matrix_t){NULL, 0, 0};
        n->vb_h  = (f_vector_t){NULL, 0};
        n->vW_hh = (f_matrix_t){NULL, 0, 0};
        n->vW_hy = (f_matrix_t){NULL, 0, 0};
        n->vb_y  = (f_vector_t){NULL, 0};
    }

    n->h_init = (f_vector_t){f->h_init, with_h_init ? H : 0};
    n->h_prev = (f_vector_t){f->h_prev, H};

    n->x     = (f_vector_t){f->x, T * I};
    n->a     = (f_vector_t){f->a, T * H};
    n->h     = (f_vector_t){f->h, T * H};
    n->dh_da = (f_vector_t){f->dh_da, T * H};
    n->o     = (f_vector_t){f->o, T * O};
    n->y     = (f_vector_t){f->y, T * O};
    n->dy_do = (f_vector_t){f->dy_do, T * O};
    n->de_dy = (f_vector_t){f->de_dy, T * O};
    n->de_dx = (f_vector_t){f->de_dx, with_de_dx ? T * I : 0};

    n->da = (f_vector_t){f->da, H};
    n->dh = (f_vector_t){f->dh, H};

    return 1;
}

static void fixture_free(ElmanFixture *f) {
    free(f->W_ih);
    free(f->b_h);
    free(f->W_hh);
    free(f->W_hy);
    free(f->b_y);
    free(f->gW_ih);
    free(f->gb_h);
    free(f->gW_hh);
    free(f->gW_hy);
    free(f->gb_y);
    free(f->vW_ih);
    free(f->vb_h);
    free(f->vW_hh);
    free(f->vW_hy);
    free(f->vb_y);
    free(f->h_init);
    free(f->h_prev);
    free(f->x);
    free(f->a);
    free(f->h);
    free(f->dh_da);
    free(f->o);
    free(f->y);
    free(f->dy_do);
    free(f->de_dy);
    free(f->de_dx);
    free(f->da);
    free(f->dh);
    free(f->targets);
    free(f->af_h);
    free(f->af_y);
    memset(f, 0, sizeof(*f));
}

static void fixture_load_flat(ElmanFixture *f, const float *w) {
    int off = 0;
    const int n_ih = f->H * f->I;
    const int n_hh = f->H * f->H;
    const int n_hy = f->O * f->H;

    memcpy(f->W_ih, w + off, (size_t)n_ih * sizeof(float));
    off += n_ih;
    memcpy(f->b_h, w + off, (size_t)f->H * sizeof(float));
    off += f->H;
    memcpy(f->W_hh, w + off, (size_t)n_hh * sizeof(float));
    off += n_hh;
    memcpy(f->W_hy, w + off, (size_t)n_hy * sizeof(float));
    off += n_hy;
    memcpy(f->b_y, w + off, (size_t)f->O * sizeof(float));
}

static float fixture_loss(ElmanFixture *f) {
    f->net.Step_Forward(&f->net);

    const int O     = f->O;
    const int steps = f->net._steps;

    float loss = 0.0f;

    for (int t = 0; t < steps; ++t) {
        for (int k = 0; k < O; ++k) {
            const float y   = f->y[(t * O) + k];
            const float tgt = f->targets[(t * O) + k];

            if (f->loss == LOSS_CROSS_ENTROPY) {
                const float yy = (y > 0.0f) ? y : 1e-30f;
                if (tgt != 0.0f) {
                    loss -= tgt * logf(yy);
                }
            } else {
                const float d = y - tgt;
                loss += d * d;
            }
        }
    }

    return loss;
}

static void fixture_seed_de_dy(ElmanFixture *f) {
    const int O     = f->O;
    const int steps = f->net._steps;

    for (int t = 0; t < steps; ++t) {
        for (int k = 0; k < O; ++k) {
            const float y   = f->y[(t * O) + k];
            const float tgt = f->targets[(t * O) + k];
            float      *de  = &f->de_dy[(t * O) + k];

            if (f->loss == LOSS_CROSS_ENTROPY) {
                *de = (y > 0.0f) ? (-tgt / y) : 0.0f;
            } else {
                *de = 2.0f * (y - tgt);
            }
        }
    }
}

static void fixture_run_errors(ElmanFixture *f) {
    fixture_seed_de_dy(f);
    f->net.Step_Errors(&f->net);
}

// -----------------------------------------------------------------------------
// Tests

static void test_lifecycle_validation(void) {
    ElmanFixture f;

    CHECK(fixture_init(&f, 2, 3, 2, 2, TANH, SIGMOID, LOSS_MSE, true, true, true),
          "life: init base");
    CHECK(f.net.Check(&f.net), "life: baseline Check");
    CHECK(f.net.Create(&f.net), "life: baseline Create");
    CHECK(f.net._is_safe, "life: safe after Create");
    CHECK(f.net.act_h_call != NULL && f.net.act_y_call != NULL, "life: callbacks resolved");

    f.net.Destroy(&f.net);
    CHECK(!f.net._is_safe, "life: Destroy clears safe");
    CHECK(f.net.W_ih.ptr == NULL && f.net.x.ptr == NULL, "life: Destroy clears views");
    CHECK(f.W_ih != NULL && f.x != NULL, "life: fixture buffers untouched");
    fixture_free(&f);

    // active_len bounds
    CHECK(fixture_init(&f, 2, 2, 1, 2, TANH, LINEAR, LOSS_MSE, false, false, true),
          "life: init active");
    f.net.active_len = 0;
    CHECK(!f.net.Create(&f.net), "life: active_len 0 rejected");
    CHECK(!f.net._is_safe && f.net.W_ih.ptr == NULL, "life: failed Create resets");
    fixture_free(&f);

    CHECK(fixture_init(&f, 2, 2, 1, 2, TANH, LINEAR, LOSS_MSE, false, false, true),
          "life: init active2");
    f.net.active_len = 3;
    CHECK(!f.net.Create(&f.net), "life: active_len > seq_len rejected");
    fixture_free(&f);

    CHECK(fixture_init(&f, 2, 2, 1, 2, TANH, LINEAR, LOSS_MSE, false, false, true),
          "life: init dim");
    f.net.in_size = 0;
    CHECK(!f.net.Create(&f.net), "life: zero dim rejected");
    fixture_free(&f);

    CHECK(fixture_init(&f, 2, 2, 1, 2, TANH, LINEAR, LOSS_MSE, false, false, true),
          "life: init buffers");
    f.net.x.ptr = NULL;
    CHECK(!f.net.Create(&f.net), "life: NULL x rejected");
    fixture_free(&f);

    CHECK(fixture_init(&f, 2, 2, 1, 2, TANH, LINEAR, LOSS_MSE, false, false, true),
          "life: init len");
    f.net.y.len += 1;
    CHECK(!f.net.Create(&f.net), "life: wrong y len rejected");
    fixture_free(&f);

    // de_dx is optional; when present its length must match and it must not overlap
    CHECK(fixture_init(&f, 2, 2, 1, 2, TANH, LINEAR, LOSS_MSE, false, false, false),
          "life: init no de_dx");
    CHECK(f.net.Create(&f.net), "life: de_dx NULL accepted");
    f.net.Destroy(&f.net);
    fixture_free(&f);

    CHECK(fixture_init(&f, 2, 2, 1, 2, TANH, LINEAR, LOSS_MSE, false, false, true),
          "life: init de_dx len");
    f.net.de_dx.len += 1;
    CHECK(!f.net.Create(&f.net), "life: wrong de_dx len rejected");
    fixture_free(&f);

    CHECK(fixture_init(&f, 2, 2, 1, 2, TANH, LINEAR, LOSS_MSE, false, false, true),
          "life: init de_dx overlap");
    f.net.de_dx.ptr = f.net.x.ptr;
    CHECK(!f.net.Create(&f.net), "life: de_dx overlapping x rejected");
    fixture_free(&f);

    // alias
    CHECK(fixture_init(&f, 2, 2, 1, 2, TANH, LINEAR, LOSS_MSE, false, false, true),
          "life: init alias");
    f.net.h.ptr = f.net.a.ptr;
    f.net.h.len = f.net.a.len;
    CHECK(!f.net.Create(&f.net), "life: overlapping buffers rejected");
    fixture_free(&f);

    // activation rules
    CHECK(fixture_init(&f, 2, 2, 1, 2, UNKNOWN, LINEAR, LOSS_MSE, false, false, true),
          "life: init act");
    CHECK(!f.net.Create(&f.net), "life: UNKNOWN hidden activation rejected");
    fixture_free(&f);

    CHECK(fixture_init(&f, 2, 2, 1, 2, PRELU, LINEAR, LOSS_MSE, false, false, true),
          "life: init prelu");
    f.net.act_h_args.ptr = f.af_y;
    f.net.act_h_args.len = 1;
    CHECK(!f.net.Create(&f.net), "life: PRELU rejected");
    fixture_free(&f);

    CHECK(fixture_init(&f, 2, 2, 2, 2, TANH, SIGMOID, LOSS_MSE, false, false, true),
          "life: init sm_h");
    f.net.act_h_type = SOFTMAX;
    f.net.act_h_args.ptr = f.af_y;
    f.net.act_h_args.len = 2;
    CHECK(!f.net.Create(&f.net), "life: SOFTMAX hidden rejected");
    fixture_free(&f);

    CHECK(fixture_init(&f, 2, 2, 1, 2, LEAKY_RELU, LINEAR, LOSS_MSE, false, false, true),
          "life: init leaky");
    f.net.act_h_args.ptr = NULL;
    f.net.act_h_args.len = 0;
    CHECK(!f.net.Create(&f.net), "life: LEAKY_RELU hidden without args rejected");
    fixture_free(&f);

    CHECK(fixture_init(&f, 2, 2, 2, 2, TANH, SOFTMAX, LOSS_MSE, false, false, true),
          "life: init sm_y");
    f.net.act_y_args.ptr = NULL;
    f.net.act_y_args.len = 0;
    CHECK(!f.net.Create(&f.net), "life: SOFTMAX output without scratch rejected");
    fixture_free(&f);

    // momentum / velocity
    CHECK(fixture_init(&f, 2, 2, 1, 2, TANH, LINEAR, LOSS_MSE, false, false, true),
          "life: init mom");
    f.net.momentum = 0.9f;
    CHECK(!f.net.Create(&f.net), "life: momentum without velocity rejected");
    fixture_free(&f);

    CHECK(fixture_init(&f, 2, 2, 1, 2, TANH, LINEAR, LOSS_MSE, true, false, true),
          "life: init partial v");
    f.net.vb_h.ptr = NULL;
    CHECK(!f.net.Create(&f.net), "life: partial velocity rejected");
    fixture_free(&f);

    // numeric settings
    CHECK(fixture_init(&f, 2, 2, 1, 2, TANH, LINEAR, LOSS_MSE, false, false, true),
          "life: init num");
    f.net.lr = NAN;
    CHECK(!f.net.Create(&f.net), "life: NaN lr rejected");
    fixture_free(&f);

    CHECK(fixture_init(&f, 2, 2, 1, 2, TANH, LINEAR, LOSS_MSE, false, false, true),
          "life: init decay");
    f.net.lr_decay = 1.5f;
    CHECK(!f.net.Create(&f.net), "life: lr_decay > 1 rejected");
    fixture_free(&f);

    CHECK(fixture_init(&f, 2, 2, 1, 2, TANH, LINEAR, LOSS_MSE, false, false, true),
          "life: init mom2");
    f.net.momentum = 1.0f;
    CHECK(!f.net.Create(&f.net), "life: momentum 1.0 rejected");
    fixture_free(&f);

    g_elman_vtable(NULL);
    CHECK(1, "life: vtable NULL tolerated");
}

static void test_seeded_init(void) {
    ElmanFixture a;
    ElmanFixture b;

    CHECK(fixture_init(&a, 2, 3, 2, 2, TANH, SIGMOID, LOSS_MSE, true, true, true),
          "init: fixture A");
    CHECK(fixture_init(&b, 2, 3, 2, 2, TANH, SIGMOID, LOSS_MSE, true, true, true),
          "init: fixture B");

    CHECK(a.net.Create(&a.net), "init: Create A");
    CHECK(b.net.Create(&b.net), "init: Create B");

    a.net.Init_Weights_Seeded(&a.net, 0.25f, 1234u);
    b.net.Init_Weights_Seeded(&b.net, 0.25f, 1234u);

    CHECK(memcmp(a.W_ih, b.W_ih, sizeof(float) * (size_t)(3 * 2)) == 0, "init: W_ih same");
    CHECK(memcmp(a.b_h, b.b_h, sizeof(float) * 3) == 0, "init: b_h same");
    CHECK(memcmp(a.W_hh, b.W_hh, sizeof(float) * (size_t)(3 * 3)) == 0, "init: W_hh same");
    CHECK(memcmp(a.W_hy, b.W_hy, sizeof(float) * (size_t)(2 * 3)) == 0, "init: W_hy same");
    CHECK(memcmp(a.b_y, b.b_y, sizeof(float) * 2) == 0, "init: b_y same");

    for (int i = 0; i < 3; ++i) {
        CHECK(a.b_h[i] == 0.25f, "init: b_h bias value");
    }
    for (int i = 0; i < 2; ++i) {
        CHECK(a.b_y[i] == 0.25f, "init: b_y bias value");
    }

    int all_zero = 1;
    for (int i = 0; i < 3 * 2; ++i) {
        all_zero = all_zero && (a.gW_ih[i] == 0.0f) && (a.vW_ih[i] == 0.0f);
    }
    for (int i = 0; i < 2 * 3; ++i) {
        all_zero = all_zero && (a.gW_hy[i] == 0.0f) && (a.vW_hy[i] == 0.0f);
    }
    for (int i = 0; i < 3 * 3; ++i) {
        all_zero = all_zero && (a.gW_hh[i] == 0.0f) && (a.vW_hh[i] == 0.0f);
    }
    CHECK(all_zero, "init: gradients and velocities zeroed");

    float snap_ih[6];
    memcpy(snap_ih, a.W_ih, sizeof(snap_ih));
    a.net.Init_Weights_Seeded(&a.net, 0.25f, 1234u);
    CHECK(memcmp(snap_ih, a.W_ih, sizeof(snap_ih)) == 0, "init: re-seed reproduces weights");

    b.net.Init_Weights_Seeded(&b.net, 0.25f, 5678u);
    CHECK(memcmp(a.W_ih, b.W_ih, sizeof(float) * (size_t)(3 * 2)) != 0,
          "init: different seed differs");

    a.net.Destroy(&a.net);
    b.net.Destroy(&b.net);
    fixture_free(&a);
    fixture_free(&b);
}

static void test_forward_hand_check(void) {
    ElmanFixture f;

    CHECK(fixture_init(&f, 1, 1, 1, 2, LINEAR, LINEAR, LOSS_MSE, false, true, true),
          "fwd: init");
    CHECK(f.net.Create(&f.net), "fwd: Create");

    const float flat[5] = {2.0f, 0.5f, 3.0f, 4.0f, -1.0f};
    CHECK(f.net.Set_Weights(&f.net, flat, 5), "fwd: Set_Weights");

    f.h_init[0]      = 0.0f;
    f.x[0]           = 1.0f;
    f.x[1]           = 2.0f;
    f.net.active_len = 2;

    f.net.Step_Forward(&f.net);

    CHECK(f.net._fwd_done && !f.net._err_done && !f.net._adj_done, "fwd: flags");
    CHECK(f.net._steps == 2, "fwd: captured steps 2");

    CHECK_NEAR(f.a[0], 2.5f, 1e-5f, "fwd: a0");
    CHECK_NEAR(f.h[0], 2.5f, 1e-5f, "fwd: h0");
    CHECK_NEAR(f.o[0], 9.0f, 1e-5f, "fwd: o0");
    CHECK_NEAR(f.y[0], 9.0f, 1e-5f, "fwd: y0");

    CHECK_NEAR(f.a[1], 12.0f, 1e-5f, "fwd: a1");
    CHECK_NEAR(f.h[1], 12.0f, 1e-5f, "fwd: h1");
    CHECK_NEAR(f.o[1], 47.0f, 1e-5f, "fwd: o1");
    CHECK_NEAR(f.y[1], 47.0f, 1e-5f, "fwd: y1");
    CHECK_NEAR(f.h_prev[0], 12.0f, 1e-5f, "fwd: h_prev");

    f.net.active_len = 1;
    f.x[0]           = 1.5f;
    f.net.Step_Forward(&f.net);

    CHECK(f.net._steps == 1, "fwd: captured steps 1");
    CHECK_NEAR(f.a[0], 3.5f, 1e-5f, "fwd short: a0");
    CHECK_NEAR(f.h[0], 3.5f, 1e-5f, "fwd short: h0");
    CHECK_NEAR(f.o[0], 13.0f, 1e-5f, "fwd short: o0");
    CHECK_NEAR(f.y[0], 13.0f, 1e-5f, "fwd short: y0");
    CHECK_NEAR(f.h_prev[0], 3.5f, 1e-5f, "fwd short: h_prev");
    CHECK_NEAR(f.y[1], 47.0f, 1e-5f, "fwd short: y1 untouched");

    f.h_init[0]      = 1.0f;
    f.x[0]           = 1.0f;
    f.x[1]           = 2.0f;
    f.net.active_len = 2;
    f.net.Step_Forward(&f.net);

    CHECK_NEAR(f.a[0], 5.5f, 1e-5f, "fwd init: a0");
    CHECK_NEAR(f.h[0], 5.5f, 1e-5f, "fwd init: h0");
    CHECK_NEAR(f.o[0], 21.0f, 1e-5f, "fwd init: o0");
    CHECK_NEAR(f.y[0], 21.0f, 1e-5f, "fwd init: y0");
    CHECK_NEAR(f.a[1], 21.0f, 1e-5f, "fwd init: a1");
    CHECK_NEAR(f.h[1], 21.0f, 1e-5f, "fwd init: h1");
    CHECK_NEAR(f.o[1], 83.0f, 1e-5f, "fwd init: o1");
    CHECK_NEAR(f.y[1], 83.0f, 1e-5f, "fwd init: y1");
    CHECK_NEAR(f.h_prev[0], 21.0f, 1e-5f, "fwd init: h_prev");

    f.net.Destroy(&f.net);
    fixture_free(&f);

    CHECK(fixture_init(&f, 1, 1, 1, 2, LINEAR, LINEAR, LOSS_MSE, false, false, true),
          "fwd nullinit: init");
    CHECK(f.net.Create(&f.net), "fwd nullinit: Create");
    CHECK(f.net.Set_Weights(&f.net, flat, 5), "fwd nullinit: Set_Weights");
    f.x[0] = 1.0f;
    f.x[1] = 2.0f;
    f.net.Step_Forward(&f.net);
    CHECK_NEAR(f.a[0], 2.5f, 1e-5f, "fwd nullinit: a0");
    CHECK_NEAR(f.h[1], 12.0f, 1e-5f, "fwd nullinit: h1");
    f.net.Destroy(&f.net);
    fixture_free(&f);
}

static void test_softmax_forward(void) {
    ElmanFixture f;

    CHECK(fixture_init(&f, 1, 1, 2, 1, TANH, SOFTMAX, LOSS_CROSS_ENTROPY,
                       false, false, true),
          "sm: init");
    CHECK(f.net.Create(&f.net), "sm: Create");
    f.net.Init_Weights_Seeded(&f.net, 0.0f, 99u);

    f.x[0]          = 0.5f;
    f.targets[0]    = 1.0f;
    f.targets[1]    = 0.0f;
    f.net.active_len = 1;

    f.net.Step_Forward(&f.net);
    CHECK(f.y[0] > 0.0f && f.y[1] > 0.0f, "sm: positive softmax");
    CHECK_NEAR(f.y[0] + f.y[1], 1.0f, 1e-5f, "sm: softmax sums to 1");

    fixture_run_errors(&f);
    CHECK(f.net._err_done && !f.net._adj_done, "sm: errors done");

    f.net.Step_Adjust(&f.net);
    CHECK(f.net._adj_done, "sm: adjust done");

    const float w_before = f.W_ih[0];
    f.net.Step_Backward(&f.net);
    CHECK(!f.net._fwd_done && !f.net._err_done && !f.net._adj_done, "sm: flags cleared");
    CHECK(f.W_ih[0] != w_before, "sm: weights updated");

    f.net.Destroy(&f.net);
    fixture_free(&f);
}

static void test_split_steps_and_order(void) {
    ElmanFixture f;

    CHECK(fixture_init(&f, 1, 1, 1, 1, LINEAR, LINEAR, LOSS_MSE, false, false, true),
          "split: init");
    CHECK(f.net.Create(&f.net), "split: Create");

    // W_ih = W_hy = 1, x = 1, target = 2 => y = 1, de_dy = -2, de_dx = -2
    const float flat[5] = {1.0f, 0.0f, 0.0f, 1.0f, 0.0f};
    CHECK(f.net.Set_Weights(&f.net, flat, 5), "split: Set_Weights");
    f.x[0]           = 1.0f;
    f.targets[0]     = 2.0f;
    f.net.lr         = 0.01f;
    f.net.lr_base    = 0.02f;
    f.net.lr_decay   = 0.5f;
    f.net.lr_multiplier = 1.0f;
    f.net.mse        = 0.0f;

    float snap[5];
    float de_snap[1];
    CHECK(f.net.Get_Weights(&f.net, snap, 5), "split: Get snapshot");

    // out-of-order no-ops
    f.net.Step_Errors(&f.net);
    CHECK(!f.net._err_done, "order: Errors before Forward ignored");
    f.net.Step_Adjust(&f.net);
    CHECK(!f.net._adj_done, "order: Adjust before Errors ignored");
    f.net.Step_Backward(&f.net);
    CHECK(memcmp(snap, f.W_ih, sizeof(float)) == 0, "order: Backward before Adjust ignored");

    f.net.Step_Forward(&f.net);
    CHECK(f.net._fwd_done && !f.net._err_done && !f.net._adj_done, "order: fwd flags");
    f.net.Step_Adjust(&f.net);
    CHECK(!f.net._adj_done, "order: Adjust without Errors ignored");
    f.net.Step_Backward(&f.net);
    CHECK(f.W_ih[0] == snap[0] && f.b_y[0] == snap[4], "order: Backward ignored");

    // Errors computes grads/de_dx but does not change weights or de_dy
    fixture_seed_de_dy(&f);
    de_snap[0] = f.de_dy[0];
    f.net.Step_Errors(&f.net);
    CHECK(f.net._err_done && !f.net._adj_done, "split: errors set");
    CHECK(memcmp(snap, f.W_ih, sizeof(float)) == 0 && f.W_hy[0] == snap[3],
          "split: Errors does not update weights");
    CHECK(f.de_dy[0] == de_snap[0], "split: Errors preserves de_dy");
    CHECK_NEAR(f.de_dx[0], -2.0f, 1e-6f, "split: de_dx = W_ih^T * da");

    // repeated Errors recomputes without changing de_dy or weights
    const float g_snap = f.gW_hy[0];
    f.net.Step_Errors(&f.net);
    CHECK(f.gW_hy[0] == g_snap, "split: repeated Errors recomputes same grad");
    CHECK(f.de_dy[0] == de_snap[0], "split: repeated Errors preserves de_dy");

    // Backward before Adjust still ignored
    f.net.Step_Backward(&f.net);
    CHECK(f.W_ih[0] == snap[0] && f.W_hy[0] == snap[3], "split: Backward before Adjust ignored");

    // Adjust is heuristic-only: composite owns lr_base/lr_multiplier/lr_decay
    f.net.Step_Adjust(&f.net);
    CHECK(f.net._adj_done, "lr: adjust done");
    CHECK_NEAR(f.net.lr, 0.0105f, 1e-6f, "lr: heuristic only (schedule ignored)");
    CHECK_NEAR(f.net.mse, 4.0f, 1e-6f, "lr: mse updated");
    CHECK_NEAR(f.net.lr_multiplier, 1.0f, 1e-6f, "lr: multiplier untouched");
    CHECK(f.net.samples_trained == 1, "lr: samples_trained 1");

    f.net.Step_Backward(&f.net);
    CHECK(!f.net._fwd_done && !f.net._err_done && !f.net._adj_done,
          "split: Backward clears flags");
    CHECK(f.W_hy[0] != snap[3], "split: Backward applies update");

    f.net.Destroy(&f.net);
    fixture_free(&f);
}

static void test_grad_check_case(const char     *label,
                                 int             I,
                                 int             H,
                                 int             O,
                                 int             T,
                                 g_act_func_type_t act_h,
                                 g_act_func_type_t act_y,
                                 g_loss_type_t   loss,
                                 const float    *x_in,
                                 const float    *targets_in,
                                 bool            with_h_init,
                                 const float    *h_init_in) {
    ElmanFixture f;

    if (!fixture_init(&f, I, H, O, T, act_h, act_y, loss, false, with_h_init, true)) {
        CHECK(0, "grad: fixture init");
        return;
    }

    CHECK(f.net.Create(&f.net), "grad: Create");
    CHECK(f.net.Check(&f.net), "grad: Check");

    f.net.Init_Weights_Seeded(&f.net, 0.0f, 777u);

    memcpy(f.x, x_in, sizeof(float) * (size_t)(T * I));
    memcpy(f.targets, targets_in, sizeof(float) * (size_t)(T * O));
    if (with_h_init && (h_init_in != NULL)) {
        memcpy(f.h_init, h_init_in, sizeof(float) * (size_t)H);
    }

    const int total   = f.total;
    float    *saved   = calloc((size_t)total, sizeof(float));
    float    *updated = calloc((size_t)total, sizeof(float));
    float    *flat    = calloc((size_t)total, sizeof(float));

    CHECK((saved != NULL) && (updated != NULL) && (flat != NULL), "grad: alloc");

    CHECK(f.net.Get_Weights(&f.net, saved, total), "grad: Get saved");

    f.net.Step_Forward(&f.net);
    fixture_run_errors(&f);
    f.net.Step_Adjust(&f.net);
    const float lr_used = f.net.lr;
    f.net.Step_Backward(&f.net);

    CHECK(f.net.Get_Weights(&f.net, updated, total), "grad: Get updated");
    CHECK(isfinite(lr_used) && (lr_used > 0.0f), "grad: lr used");

    const float eps        = 1e-3f;
    int         mismatches = 0;

    for (int p = 0; p < total; ++p) {
        const float w0 = saved[p];

        memcpy(flat, saved, sizeof(float) * (size_t)total);
        flat[p] = w0 + eps;
        fixture_load_flat(&f, flat);
        const float e_plus = fixture_loss(&f);

        memcpy(flat, saved, sizeof(float) * (size_t)total);
        flat[p] = w0 - eps;
        fixture_load_flat(&f, flat);
        const float e_minus = fixture_loss(&f);

        const float num  = (e_plus - e_minus) / (2.0f * eps);
        const float ana  = (w0 - updated[p]) / lr_used;
        const float diff = fabsf(num - ana);
        const float tol  = 3e-3f + 2e-2f * fabsf(ana);

        if (!(diff <= tol)) {
            mismatches++;
            printf("FAIL grad %s: param %d num=%g ana=%g diff=%g\n",
                   label, p, (double)num, (double)ana, (double)diff);
        }
    }

    fixture_load_flat(&f, saved);
    CHECK(mismatches == 0, label);

    free(saved);
    free(updated);
    free(flat);

    f.net.Destroy(&f.net);
    fixture_free(&f);
}

static void test_gradients(void) {
    const float x_mse[4]  = {0.25f, -0.5f, 0.75f, 0.1f};
    const float t_mse[2]  = {0.3f, -0.2f};
    const float h0_mse[2] = {0.2f, -0.1f};

    test_grad_check_case("grad mse", 2, 2, 1, 2, TANH, LINEAR, LOSS_MSE,
                         x_mse, t_mse, true, h0_mse);

    const float x_ce[2]  = {0.3f, -0.4f};
    const float t_ce[4]  = {1.0f, 0.0f, 0.0f, 1.0f};
    const float h0_ce[2] = {0.1f, 0.2f};

    test_grad_check_case("grad ce softmax", 1, 2, 2, 2, TANH, SOFTMAX,
                         LOSS_CROSS_ENTROPY, x_ce, t_ce, true, h0_ce);

    const float x_tanh[4] = {0.2f, 0.1f, -0.3f, 0.4f};
    const float t_tanh[2] = {0.25f, -0.25f};

    test_grad_check_case("grad tanh out", 2, 2, 1, 2, TANH, TANH, LOSS_MSE,
                         x_tanh, t_tanh, false, NULL);
}

static void test_de_dx_finite_diff(const char     *label,
                                   int             I,
                                   int             H,
                                   int             O,
                                   int             T,
                                   g_act_func_type_t act_h,
                                   g_act_func_type_t act_y,
                                   g_loss_type_t   loss,
                                   const float    *x_in,
                                   const float    *targets_in) {
    ElmanFixture f;

    if (!fixture_init(&f, I, H, O, T, act_h, act_y, loss, false, false, true)) {
        CHECK(0, "dx: fixture init");
        return;
    }

    CHECK(f.net.Create(&f.net), "dx: Create");
    f.net.Init_Weights_Seeded(&f.net, 0.0f, 4242u);

    memcpy(f.x, x_in, sizeof(float) * (size_t)(T * I));
    memcpy(f.targets, targets_in, sizeof(float) * (size_t)(T * O));

    f.net.Step_Forward(&f.net);
    fixture_run_errors(&f);

    const int n = T * I;
    float    *dx_saved = calloc((size_t)n, sizeof(float));

    CHECK(dx_saved != NULL, "dx: alloc");
    memcpy(dx_saved, f.de_dx, sizeof(float) * (size_t)n);

    const float eps        = 1e-3f;
    int         mismatches = 0;

    for (int i = 0; i < n; ++i) {
        const float x0 = f.x[i];

        f.x[i]             = x0 + eps;
        const float e_plus = fixture_loss(&f);

        f.x[i]              = x0 - eps;
        const float e_minus = fixture_loss(&f);

        f.x[i] = x0;

        const float num  = (e_plus - e_minus) / (2.0f * eps);
        const float ana  = dx_saved[i];
        const float diff = fabsf(num - ana);
        const float tol  = 3e-3f + 2e-2f * fabsf(ana);

        if (!(diff <= tol)) {
            mismatches++;
            printf("FAIL dx %s: x[%d] num=%g ana=%g diff=%g\n",
                   label, i, (double)num, (double)ana, (double)diff);
        }
    }

    CHECK(mismatches == 0, label);

    free(dx_saved);
    f.net.Destroy(&f.net);
    fixture_free(&f);
}

static void test_de_dx(void) {
    const float x_mse[4] = {0.25f, -0.5f, 0.75f, 0.1f};
    const float t_mse[2] = {0.3f, -0.2f};

    test_de_dx_finite_diff("dx mse", 2, 2, 1, 2, TANH, LINEAR,
                           LOSS_MSE, x_mse, t_mse);

    const float x_ce[2] = {0.3f, -0.4f};
    const float t_ce[4] = {1.0f, 0.0f, 0.0f, 1.0f};

    test_de_dx_finite_diff("dx ce softmax", 1, 2, 2, 2, TANH, SOFTMAX,
                           LOSS_CROSS_ENTROPY, x_ce, t_ce);

    // de_dx NULL skips input-gradient computation without failing
    ElmanFixture f;
    CHECK(fixture_init(&f, 2, 2, 1, 2, TANH, LINEAR, LOSS_MSE, false, false, false),
          "dx null: init");
    CHECK(f.net.Create(&f.net), "dx null: Create");
    f.net.Init_Weights_Seeded(&f.net, 0.0f, 9u);
    f.x[0] = 0.3f;
    f.x[1] = -0.2f;
    f.x[2] = 0.5f;
    f.x[3] = 0.1f;
    f.targets[0] = 0.4f;
    f.targets[1] = -0.3f;
    f.net.Step_Forward(&f.net);
    fixture_run_errors(&f);
    CHECK(f.net._err_done, "dx null: errors still done");
    CHECK(f.net.de_dx.ptr == NULL && f.net.de_dx.len == 0, "dx null: view untouched");
    f.net.Destroy(&f.net);
    fixture_free(&f);
}

static void test_training_smoke(void) {
    ElmanFixture f;

    CHECK(fixture_init(&f, 1, 4, 1, 3, TANH, LINEAR, LOSS_MSE, false, false, true),
          "smoke: init");
    CHECK(f.net.Create(&f.net), "smoke: Create");
    f.net.Init_Weights_Seeded(&f.net, 0.0f, 2026u);

    f.x[0]       = 0.2f;
    f.x[1]       = -0.4f;
    f.x[2]       = 0.6f;
    f.targets[0] = 0.5f;
    f.targets[1] = 0.5f;
    f.targets[2] = 0.5f;

    const float loss0 = fixture_loss(&f);

    const int iters = 400;
    for (int it = 0; it < iters; ++it) {
        f.net.Step_Forward(&f.net);
        fixture_run_errors(&f);
        f.net.Step_Adjust(&f.net);
        f.net.Step_Backward(&f.net);
    }

    const float loss1 = fixture_loss(&f);

    CHECK(isfinite(loss0) && isfinite(loss1), "smoke: finite losses");
    CHECK(loss1 < loss0, "smoke: loss decreased");
    CHECK(f.net.samples_trained == iters, "smoke: samples_trained");

    bool all_finite = true;
    for (int i = 0; i < 4; ++i) {
        all_finite = all_finite && isfinite(f.W_ih[i]) && isfinite(f.b_h[i]);
    }
    for (int i = 0; i < 16; ++i) {
        all_finite = all_finite && isfinite(f.W_hh[i]);
    }
    for (int i = 0; i < 4; ++i) {
        all_finite = all_finite && isfinite(f.W_hy[i]);
    }
    CHECK(all_finite && isfinite(f.b_y[0]), "smoke: finite weights");

    f.net.Destroy(&f.net);
    fixture_free(&f);

    // Momentum path
    CHECK(fixture_init(&f, 1, 4, 1, 3, TANH, LINEAR, LOSS_MSE, true, false, true),
          "momentum: init");
    CHECK(f.net.Create(&f.net), "momentum: Create");
    f.net.Init_Weights_Seeded(&f.net, 0.0f, 2026u);

    f.x[0]       = 0.2f;
    f.x[1]       = -0.4f;
    f.x[2]       = 0.6f;
    f.targets[0] = 0.5f;
    f.targets[1] = 0.5f;
    f.targets[2] = 0.5f;

    const float mloss0 = fixture_loss(&f);

    for (int it = 0; it < 150; ++it) {
        f.net.Step_Forward(&f.net);
        fixture_run_errors(&f);
        f.net.Step_Adjust(&f.net);
        f.net.Step_Backward(&f.net);
    }

    const float mloss1 = fixture_loss(&f);
    CHECK(isfinite(mloss0) && isfinite(mloss1), "momentum: finite losses");
    CHECK(mloss1 < mloss0, "momentum: loss decreased");

    int vel_nonzero = 0;
    for (int i = 0; i < 4; ++i) {
        vel_nonzero += (f.vW_ih[i] != 0.0f) ? 1 : 0;
    }
    CHECK(vel_nonzero > 0, "momentum: velocity populated");

    f.net.Destroy(&f.net);
    fixture_free(&f);
}

static void test_weight_api(void) {
    ElmanFixture f;

    CHECK(fixture_init(&f, 2, 2, 1, 2, TANH, LINEAR, LOSS_MSE, true, true, true),
          "wapi: init");
    CHECK(f.net.Create(&f.net), "wapi: Create");
    f.net.Init_Weights_Seeded(&f.net, 0.0f, 5u);

    const int total = f.total;
    float    *src   = calloc((size_t)total, sizeof(float));
    float    *dst   = calloc((size_t)total, sizeof(float));
    float    *snap  = calloc((size_t)total, sizeof(float));

    for (int i = 0; i < total; ++i) {
        src[i] = 0.0625f * (float)(i + 1);
    }

    f.vW_ih[0] = 0.5f;
    f.vb_h[0]  = 0.5f;
    f.vW_hh[0] = 0.5f;
    f.vW_hy[0] = 0.5f;
    f.vb_y[0]  = 0.5f;

    CHECK(f.net.Set_Weights(&f.net, src, total), "wapi: Set_Weights");
    CHECK(memcmp(f.W_ih, src + 0, sizeof(float) * 4) == 0, "wapi: W_ih set");
    CHECK(memcmp(f.b_h, src + 4, sizeof(float) * 2) == 0, "wapi: b_h set");
    CHECK(memcmp(f.W_hh, src + 6, sizeof(float) * 4) == 0, "wapi: W_hh set");
    CHECK(memcmp(f.W_hy, src + 10, sizeof(float) * 2) == 0, "wapi: W_hy set");
    CHECK(memcmp(f.b_y, src + 12, sizeof(float) * 1) == 0, "wapi: b_y set");

    CHECK((f.vW_ih[0] == 0.0f) && (f.vb_h[0] == 0.0f) && (f.vW_hh[0] == 0.0f) &&
              (f.vW_hy[0] == 0.0f) && (f.vb_y[0] == 0.0f),
          "wapi: velocities cleared on Set");

    CHECK(f.net.Get_Weights(&f.net, dst, total), "wapi: Get_Weights");
    CHECK(memcmp(dst, src, sizeof(float) * (size_t)total) == 0, "wapi: round trip");

    memcpy(snap, src, sizeof(float) * (size_t)total);

    f.vW_ih[0] = 0.25f;
    f.vb_h[0]  = 0.25f;
    f.vW_hh[0] = 0.25f;
    f.vW_hy[0] = 0.25f;
    f.vb_y[0]  = 0.25f;

    CHECK(!f.net.Set_Weights(&f.net, NULL, total), "wapi: NULL src rejected");
    CHECK(!f.net.Set_Weights(&f.net, src, total - 1), "wapi: wrong count rejected");
    CHECK(!f.net.Get_Weights(&f.net, NULL, total), "wapi: NULL dst rejected");
    CHECK(!f.net.Get_Weights(&f.net, dst, total - 1), "wapi: get wrong count rejected");

    src[total - 1] = INFINITY;
    CHECK(!f.net.Set_Weights(&f.net, src, total), "wapi: non-finite rejected");
    CHECK(memcmp(f.W_ih, snap, sizeof(float) * 4) == 0, "wapi: W_ih unchanged");
    CHECK(memcmp(f.b_h, snap + 4, sizeof(float) * 2) == 0, "wapi: b_h unchanged");
    CHECK(memcmp(f.W_hh, snap + 6, sizeof(float) * 4) == 0, "wapi: W_hh unchanged");
    CHECK(memcmp(f.W_hy, snap + 10, sizeof(float) * 2) == 0, "wapi: W_hy unchanged");
    CHECK(memcmp(f.b_y, snap + 12, sizeof(float) * 1) == 0, "wapi: b_y unchanged");
    CHECK((f.vW_ih[0] == 0.25f) && (f.vb_h[0] == 0.25f) && (f.vW_hh[0] == 0.25f) &&
              (f.vW_hy[0] == 0.25f) && (f.vb_y[0] == 0.25f),
          "wapi: velocities unchanged on failure");
    src[total - 1] = 0.0625f * (float)total;

    f.net.Step_Forward(&f.net);
    CHECK(f.net._fwd_done, "wapi: fwd done");

    CHECK(!f.net.Set_Weights(&f.net, src, total), "wapi: set rejected mid-sample");
    CHECK(memcmp(f.W_ih, snap, sizeof(float) * 4) == 0, "wapi: W_ih unchanged mid-sample");
    CHECK((f.vW_ih[0] == 0.25f) && (f.vb_h[0] == 0.25f) && (f.vW_hh[0] == 0.25f) &&
              (f.vW_hy[0] == 0.25f) && (f.vb_y[0] == 0.25f),
          "wapi: velocities unchanged mid-sample");

    CHECK(f.net.Get_Weights(&f.net, dst, total), "wapi: get allowed mid-sample");
    CHECK(memcmp(dst, snap, sizeof(float) * (size_t)total) == 0, "wapi: mid-sample get matches");

    free(src);
    free(dst);
    free(snap);

    f.net.Destroy(&f.net);
    fixture_free(&f);
}

// -----------------------------------------------------------------------------
// Main

int main(void) {
    test_lifecycle_validation();
    test_seeded_init();
    test_forward_hand_check();
    test_softmax_forward();
    test_split_steps_and_order();
    test_gradients();
    test_de_dx();
    test_training_smoke();
    test_weight_api();

    printf("%d checks, %d failures\n", g_checks, g_failures);

    return g_failures ? 1 : 0;
}

// -----------------------------------------------------------------------------
// End of File
