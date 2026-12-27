/**
 * @file test_g_cnn.c
 *
 * @brief Regression tests for the native CNN modules: Conv2D, MaxPool2D and
 *        the hybrid CNN + dense runner.
 *
 * @date December, 2026
 * @author Gino Francesco Bogo
 * @copyright Copyright (c) 2026 Gino Francesco Bogo. MIT License.
 * @version 1.0.0
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "g_cnn.h"
#include "g_conv.h"
#include "g_pool.h"
#include "g_random.h"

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

// -----------------------------------------------------------------------------

static float *alloc_f(int n) {
    return calloc((size_t)(n > 0 ? n : 1), sizeof(float));
}

static float *copy_f(const float *src, int n) {
    float *dst = alloc_f(n);

    if ((n > 0) && (src != NULL)) {
        memcpy(dst, src, sizeof(float) * (size_t)n);
    }

    return dst;
}

static void free_f(float *p) {
    free(p);
}

// -----------------------------------------------------------------------------
// Fixtures
// -----------------------------------------------------------------------------

typedef struct ConvFixture {
    g_conv_t conv;
    float   *x, *z, *y, *dydz, *dedy, *dedx, *w, *b, *af;
    int      in_c, in_h, in_w, out_c, kh, kw, sh, sw, ph, pw;
    int      out_h, out_w;
} ConvFixture;

static void conv_fixture_setup(ConvFixture      *f,
                               int               in_c,
                               int               in_h,
                               int               in_w,
                               int               out_c,
                               int               kh,
                               int               kw,
                               int               sh,
                               int               sw,
                               int               ph,
                               int               pw,
                               g_act_func_type_t af,
                               float             lr,
                               bool              with_de_dx) {
    memset(f, 0, sizeof(*f));

    f->in_c  = in_c;
    f->in_h  = in_h;
    f->in_w  = in_w;
    f->out_c = out_c;
    f->kh    = kh;
    f->kw    = kw;
    f->sh    = sh;
    f->sw    = sw;
    f->ph    = ph;
    f->pw    = pw;
    f->out_h = ((in_h + 2 * ph - kh) / sh) + 1;
    f->out_w = ((in_w + 2 * pw - kw) / sw) + 1;

    const int n_in  = in_c * in_h * in_w;
    const int n_out = out_c * f->out_h * f->out_w;
    const int n_w   = out_c * in_c * kh * kw;

    f->x     = alloc_f(n_in);
    f->z     = alloc_f(n_out);
    f->y     = alloc_f(n_out);
    f->dydz  = alloc_f(n_out);
    f->dedy  = alloc_f(n_out);
    f->dedx  = with_de_dx ? alloc_f(n_in) : NULL;
    f->w     = alloc_f(n_w);
    f->b     = alloc_f(out_c);
    f->af    = alloc_f(1);
    f->af[0] = 0.01f;

    g_conv_vtable(&f->conv);
    f->conv.l_id  = 0;
    f->conv.in_c  = in_c;
    f->conv.in_h  = in_h;
    f->conv.in_w  = in_w;
    f->conv.out_c = out_c;
    f->conv.kh    = kh;
    f->conv.kw    = kw;
    f->conv.sh    = sh;
    f->conv.sw    = sw;
    f->conv.ph    = ph;
    f->conv.pw    = pw;

    f->conv.x     = (f_tensor_t){f->x, in_c, in_h, in_w};
    f->conv.z     = (f_tensor_t){f->z, out_c, f->out_h, f->out_w};
    f->conv.y     = (f_tensor_t){f->y, out_c, f->out_h, f->out_w};
    f->conv.dy_dz = (f_tensor_t){f->dydz, out_c, f->out_h, f->out_w};
    f->conv.de_dy = (f_tensor_t){f->dedy, out_c, f->out_h, f->out_w};
    f->conv.de_dx = with_de_dx ? (f_tensor_t){f->dedx, in_c, in_h, in_w} : (f_tensor_t){NULL, 0, 0, 0};

    f->conv.w           = (f_vector_t){f->w, n_w};
    f->conv.b           = (f_vector_t){f->b, out_c};
    f->conv.af_type     = af;
    f->conv.af_args.ptr = f->af;
    f->conv.af_args.len = 1;
    f->conv.lr          = lr;
    f->conv.mse         = 0.0f;
}

static void conv_fixture_free(ConvFixture *f) {
    if (f->conv.Destroy != NULL) {
        f->conv.Destroy(&f->conv);
    }

    free(f->x);
    free(f->z);
    free(f->y);
    free(f->dydz);
    free(f->dedy);
    free(f->dedx);
    free(f->w);
    free(f->b);
    free(f->af);
}

typedef struct PoolFixture {
    g_pool_t pool;
    float   *x, *y, *dedy, *dedx;
    int     *argmax;
    int      in_c, in_h, in_w, kh, kw, sh, sw, out_h, out_w;
} PoolFixture;

static void pool_fixture_setup(PoolFixture *f, int in_c, int in_h, int in_w, int kh, int kw, int sh, int sw, bool with_de_dx) {
    memset(f, 0, sizeof(*f));

    f->in_c  = in_c;
    f->in_h  = in_h;
    f->in_w  = in_w;
    f->kh    = kh;
    f->kw    = kw;
    f->sh    = sh;
    f->sw    = sw;
    f->out_h = ((in_h - kh) / sh) + 1;
    f->out_w = ((in_w - kw) / sw) + 1;

    const int n_in  = in_c * in_h * in_w;
    const int n_out = in_c * f->out_h * f->out_w;

    f->x      = alloc_f(n_in);
    f->y      = alloc_f(n_out);
    f->dedy   = alloc_f(n_out);
    f->dedx   = with_de_dx ? alloc_f(n_in) : NULL;
    f->argmax = calloc((size_t)(n_out > 0 ? n_out : 1), sizeof(int));

    g_pool_vtable(&f->pool);
    f->pool.l_id = 0;
    f->pool.in_c = in_c;
    f->pool.in_h = in_h;
    f->pool.in_w = in_w;
    f->pool.kh   = kh;
    f->pool.kw   = kw;
    f->pool.sh   = sh;
    f->pool.sw   = sw;

    f->pool.x      = (f_tensor_t){f->x, in_c, in_h, in_w};
    f->pool.y      = (f_tensor_t){f->y, in_c, f->out_h, f->out_w};
    f->pool.de_dy  = (f_tensor_t){f->dedy, in_c, f->out_h, f->out_w};
    f->pool.de_dx  = with_de_dx ? (f_tensor_t){f->dedx, in_c, in_h, in_w} : (f_tensor_t){NULL, 0, 0, 0};
    f->pool.argmax = f->argmax;
}

static void pool_fixture_free(PoolFixture *f) {
    if (f->pool.Destroy != NULL) {
        f->pool.Destroy(&f->pool);
    }

    free(f->x);
    free(f->y);
    free(f->dedy);
    free(f->dedx);
    free(f->argmax);
}

// -----------------------------------------------------------------------------
// Tests: tensors
// -----------------------------------------------------------------------------

static void test_tensor_helpers(void) {
    float      buf[6]   = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    f_tensor_t t        = {buf, 2, 1, 3};
    f_tensor_t empty    = {buf, 0, 1, 3};
    f_tensor_t null_ptr = {NULL, 2, 1, 3};

    CHECK(f_tensor_len(&t) == 6, "tensor: len");
    CHECK(f_tensor_len(NULL) == 0, "tensor: NULL len");
    CHECK(f_tensor_len(&empty) == 0, "tensor: zero-dim len");
    CHECK(f_tensor_len(&null_ptr) == 0, "tensor: NULL ptr len");

    CHECK(f_tensor_at(&t, 0, 0, 0) == &buf[0], "tensor: at origin");
    CHECK(f_tensor_at(&t, 1, 0, 2) == &buf[5], "tensor: at last");
    CHECK(f_tensor_at(&t, 2, 0, 0) == NULL, "tensor: channel out of range");
    CHECK(f_tensor_at(&t, 0, 1, 0) == NULL, "tensor: row out of range");
    CHECK(f_tensor_at(&t, 0, 0, -1) == NULL, "tensor: negative col");
    CHECK(f_tensor_at(&empty, 0, 0, 0) == NULL, "tensor: at zero-dim");
}

// -----------------------------------------------------------------------------
// Tests: convolution
// -----------------------------------------------------------------------------

static void test_conv_forward_hand(void) {
    {
        ConvFixture f;

        conv_fixture_setup(&f, 1, 2, 2, 1, 2, 2, 1, 1, 0, 0, LINEAR, 0.01f, false);
        CHECK(f.conv.Create(&f.conv), "conv hand: create 2x2");

        f.x[0] = 1.0f;
        f.x[1] = 2.0f;
        f.x[2] = 3.0f;
        f.x[3] = 4.0f;
        f.w[0] = 1.0f;
        f.w[1] = 0.0f;
        f.w[2] = 0.0f;
        f.w[3] = 1.0f;
        f.b[0] = 0.5f;

        f.conv.Step_Forward(&f.conv);
        CHECK(f.conv.out_h == 1 && f.conv.out_w == 1, "conv hand: output 1x1");
        CHECK(fabsf(f.z[0] - 5.5f) < 1e-5f, "conv hand: z = 5.5");
        CHECK(fabsf(f.y[0] - 5.5f) < 1e-5f, "conv hand: linear y = 5.5");
        CHECK(fabsf(f.dydz[0] - 1.0f) < 1e-6f, "conv hand: linear deriv = 1");

        conv_fixture_free(&f);
    }

    {
        ConvFixture f;

        conv_fixture_setup(&f, 1, 3, 3, 1, 2, 2, 2, 2, 1, 1, LINEAR, 0.01f, false);
        CHECK(f.conv.Create(&f.conv), "conv pad/stride: create");

        for (int i = 0; i < 9; ++i) {
            f.x[i] = 1.0f;
        }

        for (int i = 0; i < 4; ++i) {
            f.w[i] = 1.0f;
        }

        f.b[0] = 0.0f;

        f.conv.Step_Forward(&f.conv);
        CHECK(f.conv.out_h == 2 && f.conv.out_w == 2, "conv pad/stride: output 2x2");

        const float expect[4] = {1.0f, 2.0f, 2.0f, 4.0f};
        for (int i = 0; i < 4; ++i) {
            CHECK(fabsf(f.y[i] - expect[i]) < 1e-5f, "conv pad/stride: zero padding");
        }

        conv_fixture_free(&f);
    }

    {
        ConvFixture f;

        conv_fixture_setup(&f, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, LINEAR, 0.01f, false);
        CHECK(f.conv.Create(&f.conv), "conv channels: create");

        const float xv[8] = {1.0f, 1.0f, 1.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
        memcpy(f.x, xv, sizeof(xv));

        // out0 = 2*ch0 + 1*ch1 + 0.1; out1 = -1*ch0 + 0.5*ch1 - 0.2
        f.w[0] = 2.0f;
        f.w[1] = 1.0f;
        f.w[2] = -1.0f;
        f.w[3] = 0.5f;
        f.b[0] = 0.1f;
        f.b[1] = -0.2f;

        f.conv.Step_Forward(&f.conv);

        for (int pos = 0; pos < 4; ++pos) {
            const float ch1 = xv[4 + pos];
            CHECK(fabsf(f.y[pos] - (2.0f + ch1 + 0.1f)) < 1e-5f, "conv channels: out0");
            CHECK(fabsf(f.y[4 + pos] - (-1.0f + 0.5f * ch1 - 0.2f)) < 1e-5f, "conv channels: out1");
        }

        conv_fixture_free(&f);
    }

    {
        ConvFixture f;

        conv_fixture_setup(&f, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, GELU, 0.01f, false);
        CHECK(f.conv.Create(&f.conv), "conv gelu: create");

        f.x[0] = 1.0f;
        f.w[0] = 1.0f;
        f.b[0] = 0.0f;

        f.conv.Step_Forward(&f.conv);
        CHECK(fabsf(f.y[0] - 0.84119199f) < 1e-4f, "conv gelu: value");
        CHECK(fabsf(f.dydz[0] - 1.08296408f) < 1e-4f, "conv gelu: derivative");

        conv_fixture_free(&f);
    }

    {
        ConvFixture f;

        conv_fixture_setup(&f, 1, 2, 2, 1, 1, 1, 1, 1, 0, 0, RELU, 0.01f, false);
        CHECK(f.conv.Create(&f.conv), "conv relu: create");

        f.x[0] = -1.0f;
        f.x[1] = 0.5f;
        f.x[2] = -2.0f;
        f.x[3] = 3.0f;
        f.w[0] = 1.0f;
        f.b[0] = 0.0f;

        f.conv.Step_Forward(&f.conv);
        CHECK(f.y[0] == 0.0f && f.dydz[0] == 0.0f, "conv relu: negative -> zero");
        CHECK(fabsf(f.y[1] - 0.5f) < 1e-6f && f.dydz[1] == 1.0f, "conv relu: positive");

        conv_fixture_free(&f);
    }
}

static float conv_loss(ConvFixture *f) {
    f->conv.Step_Forward(&f->conv);

    float     loss = 0.0f;
    const int n    = f_tensor_len(&f->conv.y);

    for (int t = 0; t < n; ++t) {
        loss += f->dedy[t] * f->y[t];
    }

    return loss;
}

static void test_conv_gradient_case(g_act_func_type_t af, const char *label) {
    ConvFixture f;

    conv_fixture_setup(&f, 1, 3, 3, 2, 2, 2, 1, 1, 0, 0, af, 1.0f, true);
    CHECK(f.conv.Create(&f.conv), "conv grad: create");

    g_random_seed(42u);
    f.conv.Init_Weights(&f.conv, 0.1f);

    const int n_in  = 9;
    const int n_w   = 8;
    const int n_out = 8;

    for (int i = 0; i < n_in; ++i) {
        f.x[i] = 0.1f * (float)(i + 1);
    }

    for (int t = 0; t < n_out; ++t) {
        f.dedy[t] = 0.1f + 0.03f * (float)t;
    }

    float *w_old = copy_f(f.w, n_w);
    float *b_old = copy_f(f.b, f.out_c);

    f.conv.Step_Forward(&f.conv);
    f.conv.Step_Errors(&f.conv);
    CHECK(f.conv._err_done, "conv grad: errors done");

    float *dx_an = copy_f(f.dedx, n_in);

    f.conv.lr        = 1.0f;
    f.conv._adj_done = true;
    f.conv.Step_Backward(&f.conv);

    float *gw = alloc_f(n_w);
    float *gb = alloc_f(f.out_c);

    for (int i = 0; i < n_w; ++i) {
        gw[i] = w_old[i] - f.w[i];
    }

    for (int i = 0; i < f.out_c; ++i) {
        gb[i] = b_old[i] - f.b[i];
    }

    memcpy(f.w, w_old, sizeof(float) * (size_t)n_w);
    memcpy(f.b, b_old, sizeof(float) * (size_t)f.out_c);

    const float eps     = 1e-3f;
    float       max_err = 0.0f;

    for (int i = 0; i < n_w; ++i) {
        f.w[i]         = w_old[i] + eps;
        const float lp = conv_loss(&f);
        f.w[i]         = w_old[i] - eps;
        const float lm = conv_loss(&f);
        f.w[i]         = w_old[i];

        const float num = (lp - lm) / (2.0f * eps);
        const float err = fabsf(num - gw[i]);

        if (err > max_err) {
            max_err = err;
        }
    }

    CHECK(max_err < 1e-2f, label);

    max_err = 0.0f;

    for (int i = 0; i < f.out_c; ++i) {
        f.b[i]         = b_old[i] + eps;
        const float lp = conv_loss(&f);
        f.b[i]         = b_old[i] - eps;
        const float lm = conv_loss(&f);
        f.b[i]         = b_old[i];

        const float num = (lp - lm) / (2.0f * eps);
        const float err = fabsf(num - gb[i]);

        if (err > max_err) {
            max_err = err;
        }
    }

    CHECK(max_err < 1e-2f, "conv grad: bias finite difference");

    max_err = 0.0f;

    for (int i = 0; i < n_in; ++i) {
        const float x_old = f.x[i];

        f.x[i]         = x_old + eps;
        const float lp = conv_loss(&f);
        f.x[i]         = x_old - eps;
        const float lm = conv_loss(&f);
        f.x[i]         = x_old;

        const float num = (lp - lm) / (2.0f * eps);
        const float err = fabsf(num - dx_an[i]);

        if (err > max_err) {
            max_err = err;
        }
    }

    CHECK(max_err < 1e-2f, "conv grad: input finite difference");

    free_f(w_old);
    free_f(b_old);
    free_f(gw);
    free_f(gb);
    free_f(dx_an);
    conv_fixture_free(&f);
}

static void test_conv_gradients(void) {
    test_conv_gradient_case(LINEAR, "conv grad: LINEAR weights finite difference");
    test_conv_gradient_case(TANH, "conv grad: TANH weights finite difference");
}

static void test_conv_validation(void) {
    {
        ConvFixture f;

        conv_fixture_setup(&f, 1, 2, 2, 1, 2, 2, 1, 1, 0, 0, LINEAR, 0.01f, false);
        CHECK(f.conv.Create(&f.conv), "conv val: valid create");
        CHECK(f.conv._is_safe, "conv val: safe");

        CHECK(f.conv.Step_Errors != NULL, "conv val: callbacks linked");

        f.conv.Step_Errors(&f.conv);
        CHECK(!f.conv._err_done, "conv val: errors before forward no-op");

        conv_fixture_free(&f);
    }

    {
        ConvFixture f;

        conv_fixture_setup(&f, 1, 2, 2, 1, 2, 2, 1, 1, 0, 0, LINEAR, 0.01f, false);
        f.conv.kh = 0;
        CHECK(!f.conv.Create(&f.conv), "conv val: zero kernel rejected");
        CHECK(!f.conv._is_safe, "conv val: zero kernel unsafe");
        conv_fixture_free(&f);
    }

    {
        ConvFixture f;

        conv_fixture_setup(&f, 1, 2, 2, 1, 2, 2, 1, 1, 0, 0, LINEAR, 0.01f, false);
        f.conv.ph = -1;
        CHECK(!f.conv.Create(&f.conv), "conv val: negative padding rejected");
        conv_fixture_free(&f);
    }

    {
        ConvFixture f;

        conv_fixture_setup(&f, 1, 2, 2, 1, 2, 2, 1, 1, 0, 0, LINEAR, 0.01f, false);
        f.conv.w.len -= 1;
        CHECK(!f.conv.Create(&f.conv), "conv val: short weights rejected");
        conv_fixture_free(&f);
    }

    {
        ConvFixture f;

        conv_fixture_setup(&f, 1, 2, 2, 1, 2, 2, 1, 1, 0, 0, PRELU, 0.01f, false);
        CHECK(!f.conv.Create(&f.conv), "conv val: PRELU rejected");
        conv_fixture_free(&f);
    }

    {
        ConvFixture f;

        conv_fixture_setup(&f, 1, 2, 2, 1, 2, 2, 1, 1, 0, 0, SOFTMAX, 0.01f, false);
        CHECK(!f.conv.Create(&f.conv), "conv val: SOFTMAX rejected");
        conv_fixture_free(&f);
    }

    {
        ConvFixture f;

        conv_fixture_setup(&f, 1, 2, 2, 1, 2, 2, 1, 1, 0, 0, LINEAR, 0.01f, false);
        f.conv.y.ptr = f.conv.z.ptr;
        CHECK(!f.conv.Create(&f.conv), "conv val: aliased z/y rejected");
        conv_fixture_free(&f);
    }

    {
        ConvFixture f;

        conv_fixture_setup(&f, 1, 2, 2, 1, 2, 2, 1, 1, 0, 0, LINEAR, 0.01f, false);
        f.conv.velocity = (f_vector_t){f.conv.w.ptr + 1, f.conv.w.len};
        CHECK(!f.conv.Create(&f.conv), "conv val: offset velocity inside w rejected");
        conv_fixture_free(&f);
    }

    {
        ConvFixture f;

        conv_fixture_setup(&f, 1, 2, 2, 1, 2, 2, 1, 1, 0, 0, LINEAR, 0.01f, true);
        f.conv.de_dx.h += 1;
        CHECK(!f.conv.Create(&f.conv), "conv val: bad de_dx shape rejected");
        conv_fixture_free(&f);
    }

    {
        ConvFixture f;

        conv_fixture_setup(&f, 1, 2, 2, 1, 2, 2, 1, 1, 0, 0, LEAKY_RELU, 0.01f, false);
        f.conv.af_args.ptr = NULL;
        f.conv.af_args.len = 0;
        CHECK(!f.conv.Create(&f.conv), "conv val: missing af_args rejected");
        conv_fixture_free(&f);
    }
}

// -----------------------------------------------------------------------------
// Tests: pooling
// -----------------------------------------------------------------------------

static void test_pool_forward_backward(void) {
    {
        PoolFixture f;

        pool_fixture_setup(&f, 1, 2, 2, 2, 2, 2, 2, true);
        CHECK(f.pool.Create(&f.pool), "pool 2x2: create");

        f.x[0] = 1.0f;
        f.x[1] = 4.0f;
        f.x[2] = 3.0f;
        f.x[3] = 2.0f;

        f.pool.Step_Forward(&f.pool);
        CHECK(f.pool.out_h == 1 && f.pool.out_w == 1, "pool 2x2: output 1x1");
        CHECK(fabsf(f.y[0] - 4.0f) < 1e-6f, "pool 2x2: max value");
        CHECK(f.argmax[0] == 1, "pool 2x2: argmax index");

        f.dedy[0] = 2.0f;
        f.pool.Step_Errors(&f.pool);
        CHECK(f.pool._err_done, "pool 2x2: errors done");
        CHECK(fabsf(f.dedx[0] - 0.0f) < 1e-6f, "pool 2x2: dx[0]");
        CHECK(fabsf(f.dedx[1] - 2.0f) < 1e-6f, "pool 2x2: dx[1]");
        CHECK(fabsf(f.dedx[2] - 0.0f) < 1e-6f, "pool 2x2: dx[2]");
        CHECK(fabsf(f.dedx[3] - 0.0f) < 1e-6f, "pool 2x2: dx[3]");

        f.pool.Step_Adjust(&f.pool);
        f.pool.Step_Backward(&f.pool);
        CHECK(!f.pool._fwd_done && !f.pool._err_done, "pool 2x2: flags cleared");

        pool_fixture_free(&f);
    }

    {
        PoolFixture f;

        pool_fixture_setup(&f, 1, 3, 3, 2, 2, 1, 1, true);
        CHECK(f.pool.Create(&f.pool), "pool overlap: create");

        for (int i = 0; i < 9; ++i) {
            f.x[i] = 1.0f;
        }
        f.x[4] = 9.0f;

        for (int i = 0; i < 4; ++i) {
            f.dedy[i] = 1.0f;
        }

        f.pool.Step_Forward(&f.pool);
        CHECK(f.pool.out_h == 2 && f.pool.out_w == 2, "pool overlap: output 2x2");

        for (int i = 0; i < 4; ++i) {
            CHECK(fabsf(f.y[i] - 9.0f) < 1e-6f, "pool overlap: max 9");
            CHECK(f.argmax[i] == 4, "pool overlap: argmax center");
        }

        f.pool.Step_Errors(&f.pool);
        for (int i = 0; i < 9; ++i) {
            const float expect = (i == 4) ? 4.0f : 0.0f;
            CHECK(fabsf(f.dedx[i] - expect) < 1e-6f, "pool overlap: accumulated dx");
        }

        pool_fixture_free(&f);
    }

    {
        PoolFixture f;

        pool_fixture_setup(&f, 2, 2, 2, 2, 2, 2, 2, false);
        CHECK(f.pool.Create(&f.pool), "pool channels: create");

        const float xv[8] = {1.0f, 2.0f, 3.0f, 4.0f, 9.0f, 8.0f, 7.0f, 6.0f};
        memcpy(f.x, xv, sizeof(xv));

        f.pool.Step_Forward(&f.pool);
        CHECK(fabsf(f.y[0] - 4.0f) < 1e-6f, "pool channels: ch0 max");
        CHECK(fabsf(f.y[1] - 9.0f) < 1e-6f, "pool channels: ch1 max");
        CHECK(f.argmax[0] == 3, "pool channels: ch0 argmax");
        CHECK(f.argmax[1] == 4, "pool channels: ch1 argmax");

        // NULL de_dx skips input gradient but still completes the step
        f.dedy[0] = 1.0f;
        f.dedy[1] = 1.0f;
        f.pool.Step_Errors(&f.pool);
        CHECK(f.pool._err_done, "pool channels: NULL de_dx errors done");

        pool_fixture_free(&f);
    }
}

static float pool_loss(PoolFixture *f) {
    f->pool.Step_Forward(&f->pool);

    float     loss = 0.0f;
    const int n    = f_tensor_len(&f->pool.y);

    for (int t = 0; t < n; ++t) {
        loss += f->dedy[t] * f->y[t];
    }

    return loss;
}

static void test_pool_gradient(void) {
    PoolFixture f;

    pool_fixture_setup(&f, 1, 3, 3, 2, 2, 1, 1, true);
    CHECK(f.pool.Create(&f.pool), "pool grad: create");

    for (int i = 0; i < 9; ++i) {
        f.x[i] = (float)(i + 1);
    }

    f.dedy[0] = 0.5f;
    f.dedy[1] = -0.3f;
    f.dedy[2] = 0.8f;
    f.dedy[3] = 0.2f;

    f.pool.Step_Forward(&f.pool);
    f.pool.Step_Errors(&f.pool);
    CHECK(f.pool._err_done, "pool grad: errors done");

    float      *dx_an   = copy_f(f.dedx, 9);
    const float eps     = 1e-3f;
    float       max_err = 0.0f;

    for (int i = 0; i < 9; ++i) {
        const float x_old = f.x[i];

        f.x[i]         = x_old + eps;
        const float lp = pool_loss(&f);
        f.x[i]         = x_old - eps;
        const float lm = pool_loss(&f);
        f.x[i]         = x_old;

        const float num = (lp - lm) / (2.0f * eps);
        const float err = fabsf(num - dx_an[i]);

        if (err > max_err) {
            max_err = err;
        }
    }

    CHECK(max_err < 1e-3f, "pool grad: finite difference");

    free_f(dx_an);
    pool_fixture_free(&f);
}

static void test_pool_validation(void) {
    {
        PoolFixture f;

        pool_fixture_setup(&f, 1, 2, 2, 2, 2, 2, 2, true);
        CHECK(f.pool.Create(&f.pool), "pool val: valid create");

        f.pool.Step_Errors(&f.pool);
        CHECK(!f.pool._err_done, "pool val: errors before forward no-op");

        pool_fixture_free(&f);
    }

    {
        PoolFixture f;

        pool_fixture_setup(&f, 1, 1, 2, 2, 2, 1, 1, true);
        CHECK(!f.pool.Create(&f.pool), "pool val: kernel larger than input rejected");
        pool_fixture_free(&f);
    }

    {
        PoolFixture f;

        pool_fixture_setup(&f, 1, 2, 2, 2, 2, 2, 2, true);
        f.pool.argmax = NULL;
        CHECK(!f.pool.Create(&f.pool), "pool val: NULL argmax rejected");
        pool_fixture_free(&f);
    }

    {
        PoolFixture f;

        pool_fixture_setup(&f, 1, 2, 2, 2, 2, 2, 2, true);
        f.pool.y.ptr = f.pool.x.ptr;
        CHECK(!f.pool.Create(&f.pool), "pool val: aliased x/y rejected");
        pool_fixture_free(&f);
    }

    {
        PoolFixture f;

        pool_fixture_setup(&f, 1, 2, 2, 2, 2, 2, 2, true);
        f.pool.argmax = (int *)(f.pool.x.ptr + 1);
        CHECK(!f.pool.Create(&f.pool), "pool val: offset argmax inside x rejected");
        pool_fixture_free(&f);
    }

    {
        PoolFixture f;

        pool_fixture_setup(&f, 1, 2, 2, 2, 2, 2, 2, true);
        f.pool.de_dx.h += 1;
        CHECK(!f.pool.Create(&f.pool), "pool val: bad de_dx shape rejected");
        pool_fixture_free(&f);
    }
}

// -----------------------------------------------------------------------------
// Tests: hybrid runner
// -----------------------------------------------------------------------------

typedef struct HybridFixture {
    g_conv_t      conv;
    g_pool_t      pool;
    g_page_t      pages[2];
    g_pages_t     pages_wrap;
    g_cnn_stage_t stages[2];
    g_cnn_t       cnn;

    float *input;
    float *conv_w, *conv_b, *conv_z, *conv_y, *conv_dydz, *shared_grad;
    float *conv_vel;
    float *pool_y, *pool_dedy;
    int   *pool_argmax;
    float *p0_w, *p0_z, *p0_y, *p0_dydz, *p0_dedy, *p0_af;
    float *p1_w, *p1_z, *p1_y, *p1_dydz, *p1_dedy, *p1_af;
    // caller-owned dense head resources (layers/neurons/velocity)
    g_layer_t   *dense_layers;
    g_neurons_t *dense_neurons;
    g_neuron_t  *dense_neurons0, *dense_neurons1;
    float       *dense_vel0, *dense_vel1;
    float        target[2];
} HybridFixture;

static bool hybrid_fixture_create(HybridFixture *f) {
    memset(f, 0, sizeof(*f));

    f->input       = alloc_f(16);
    f->conv_w      = alloc_f(2);
    f->conv_b      = alloc_f(2);
    f->conv_z      = alloc_f(32);
    f->conv_y      = alloc_f(32);
    f->conv_dydz   = alloc_f(32);
    f->shared_grad = alloc_f(32);
    f->conv_vel    = alloc_f(2);
    f->pool_y      = alloc_f(8);
    f->pool_dedy   = alloc_f(8);
    f->pool_argmax = calloc(8, sizeof(int));
    f->p0_w        = alloc_f(27);
    f->p0_z        = alloc_f(3);
    f->p0_y        = alloc_f(3);
    f->p0_dydz     = alloc_f(3);
    f->p0_dedy     = alloc_f(3);
    f->p0_af       = alloc_f(1);
    f->p1_w        = alloc_f(8);
    f->p1_z        = alloc_f(2);
    f->p1_y        = alloc_f(2);
    f->p1_dydz     = alloc_f(2);
    f->p1_dedy     = alloc_f(2);
    f->p1_af       = alloc_f(1);

    // caller-owned dense head resources
    f->dense_layers   = calloc(2, sizeof(g_layer_t));
    f->dense_neurons  = calloc(2, sizeof(g_neurons_t));
    f->dense_neurons0 = calloc(3, sizeof(g_neuron_t));
    f->dense_neurons1 = calloc(2, sizeof(g_neuron_t));
    f->dense_vel0     = alloc_f(27); // 3x9
    f->dense_vel1     = alloc_f(8);  // 2x4

    g_conv_vtable(&f->conv);
    f->conv.l_id        = 0;
    f->conv.in_c        = 1;
    f->conv.in_h        = 4;
    f->conv.in_w        = 4;
    f->conv.out_c       = 2;
    f->conv.kh          = 1;
    f->conv.kw          = 1;
    f->conv.sh          = 1;
    f->conv.sw          = 1;
    f->conv.ph          = 0;
    f->conv.pw          = 0;
    f->conv.x           = (f_tensor_t){f->input, 1, 4, 4};
    f->conv.z           = (f_tensor_t){f->conv_z, 2, 4, 4};
    f->conv.y           = (f_tensor_t){f->conv_y, 2, 4, 4};
    f->conv.dy_dz       = (f_tensor_t){f->conv_dydz, 2, 4, 4};
    f->conv.de_dy       = (f_tensor_t){f->shared_grad, 2, 4, 4};
    f->conv.de_dx       = (f_tensor_t){NULL, 0, 0, 0};
    f->conv.w           = (f_vector_t){f->conv_w, 2};
    f->conv.b           = (f_vector_t){f->conv_b, 2};
    f->conv.velocity    = (f_vector_t){f->conv_vel, 2};
    f->conv.af_type     = TANH;
    f->conv.af_args.ptr = NULL;
    f->conv.af_args.len = 0;
    f->conv.lr          = 0.01f;
    f->conv.mse         = 0.0f;

    bool ok = f->conv.Create(&f->conv);

    g_pool_vtable(&f->pool);
    f->pool.l_id   = 1;
    f->pool.in_c   = 2;
    f->pool.in_h   = 4;
    f->pool.in_w   = 4;
    f->pool.kh     = 2;
    f->pool.kw     = 2;
    f->pool.sh     = 2;
    f->pool.sw     = 2;
    f->pool.x      = (f_tensor_t){f->conv_y, 2, 4, 4};
    f->pool.y      = (f_tensor_t){f->pool_y, 2, 2, 2};
    f->pool.de_dy  = (f_tensor_t){f->pool_dedy, 2, 2, 2};
    f->pool.de_dx  = (f_tensor_t){f->shared_grad, 2, 4, 4};
    f->pool.argmax = f->pool_argmax;

    ok = f->pool.Create(&f->pool) && ok;

    g_page_reset(&f->pages[0]);
    f->pages[0].l_id        = 0;
    f->pages[0].x.ptr       = f->pool_y;
    f->pages[0].x.len       = 8;
    f->pages[0].w.ptr       = f->p0_w;
    f->pages[0].w.row       = 3;
    f->pages[0].w.col       = 9;
    f->pages[0].z.ptr       = f->p0_z;
    f->pages[0].z.len       = 3;
    f->pages[0].y.ptr       = f->p0_y;
    f->pages[0].y.len       = 3;
    f->pages[0].dy_dz.ptr   = f->p0_dydz;
    f->pages[0].dy_dz.len   = 3;
    f->pages[0].de_dy.ptr   = f->p0_dedy;
    f->pages[0].de_dy.len   = 3;
    f->pages[0].lr          = 0.01f;
    f->pages[0].mse         = 0.0f;
    f->pages[0].af_type     = TANH;
    f->pages[0].af_args.ptr = f->p0_af;
    f->pages[0].af_args.len = 1;

    g_page_reset(&f->pages[1]);
    f->pages[1].l_id        = 1;
    f->pages[1].x.ptr       = f->p0_y;
    f->pages[1].x.len       = 3;
    f->pages[1].w.ptr       = f->p1_w;
    f->pages[1].w.row       = 2;
    f->pages[1].w.col       = 4;
    f->pages[1].z.ptr       = f->p1_z;
    f->pages[1].z.len       = 2;
    f->pages[1].y.ptr       = f->p1_y;
    f->pages[1].y.len       = 2;
    f->pages[1].dy_dz.ptr   = f->p1_dydz;
    f->pages[1].dy_dz.len   = 2;
    f->pages[1].de_dy.ptr   = f->p1_dedy;
    f->pages[1].de_dy.len   = 2;
    f->pages[1].lr          = 0.01f;
    f->pages[1].mse         = 0.0f;
    f->pages[1].af_type     = SIGMOID;
    f->pages[1].af_args.ptr = f->p1_af;
    f->pages[1].af_args.len = 1;

    f->pages_wrap.ptr = f->pages;
    f->pages_wrap.len = 2;

    // caller-owned dense velocity buffers (zeroed by alloc_f)
    f->pages[0].velocity.ptr = f->dense_vel0;
    f->pages[0].velocity.row = 3;
    f->pages[0].velocity.col = 9;
    f->pages[1].velocity.ptr = f->dense_vel1;
    f->pages[1].velocity.row = 2;
    f->pages[1].velocity.col = 4;

    // dense neuron descriptors
    f->dense_neurons[0].ptr = f->dense_neurons0;
    f->dense_neurons[0].len = 3;
    f->dense_neurons[1].ptr = f->dense_neurons1;
    f->dense_neurons[1].len = 2;

    f->stages[0].kind   = G_CNN_CONV;
    f->stages[0].u.conv = &f->conv;
    f->stages[1].kind   = G_CNN_POOL;
    f->stages[1].u.pool = &f->pool;

    g_cnn_vtable(&f->cnn);
    f->cnn.dense_resources.layers     = f->dense_layers;
    f->cnn.dense_resources.neurons    = f->dense_neurons;
    f->cnn.dense_resources.layers_len = 2;
    ok                                = f->cnn.Create(&f->cnn, f->stages, 2, &f->pages_wrap) && ok;

    return ok;
}

static void hybrid_fixture_free(HybridFixture *f) {
    if (f->cnn.Destroy != NULL) {
        f->cnn.Destroy(&f->cnn);
    }
    if (f->pool.Destroy != NULL) {
        f->pool.Destroy(&f->pool);
    }
    if (f->conv.Destroy != NULL) {
        f->conv.Destroy(&f->conv);
    }

    free(f->input);
    free(f->conv_w);
    free(f->conv_b);
    free(f->conv_z);
    free(f->conv_y);
    free(f->conv_dydz);
    free(f->shared_grad);
    free(f->conv_vel);
    free(f->pool_y);
    free(f->pool_dedy);
    free(f->pool_argmax);
    free(f->p0_w);
    free(f->p0_z);
    free(f->p0_y);
    free(f->p0_dydz);
    free(f->p0_dedy);
    free(f->p0_af);
    free(f->p1_w);
    free(f->p1_z);
    free(f->p1_y);
    free(f->p1_dydz);
    free(f->p1_dedy);
    free(f->p1_af);

    // caller-owned dense resources (freed by the test, not the library)
    free(f->dense_layers);
    free(f->dense_neurons);
    free(f->dense_neurons0);
    free(f->dense_neurons1);
    free(f->dense_vel0);
    free(f->dense_vel1);
}

static float hybrid_loss(HybridFixture *f) {
    f->cnn.Step_Forward(&f->cnn);

    float loss = 0.0f;

    for (int j = 0; j < 2; ++j) {
        const float d = f->p1_y[j] - f->target[j];
        loss += d * d;
    }

    return loss;
}

static void test_hybrid_model(void) {
    HybridFixture f;

    CHECK(hybrid_fixture_create(&f), "hybrid: create");

    for (int i = 0; i < 16; ++i) {
        f.input[i] = 0.05f * (float)((i % 5) + 1);
    }

    f.target[0] = 1.0f;
    f.target[1] = 0.0f;

    f.cnn.Init_Weights_Seeded(&f.cnn, 0.0f, 1234u);

    float *snap_conv = copy_f(f.conv_w, 2);
    float *snap_p0   = copy_f(f.p0_w, 27);
    float *snap_p1   = copy_f(f.p1_w, 8);

    f.cnn.Init_Weights_Seeded(&f.cnn, 0.0f, 1234u);

    CHECK(memcmp(f.conv_w, snap_conv, sizeof(float) * 2) == 0, "hybrid: seeded conv determinism");
    CHECK(memcmp(f.p0_w, snap_p0, sizeof(float) * 27) == 0, "hybrid: seeded dense0 determinism");
    CHECK(memcmp(f.p1_w, snap_p1, sizeof(float) * 8) == 0, "hybrid: seeded dense1 determinism");

    free_f(snap_conv);
    free_f(snap_p0);
    free_f(snap_p1);

    f.cnn.Step_Forward(&f.cnn);
    CHECK(f.cnn._fwd_done, "hybrid: forward done");

    for (int j = 0; j < 2; ++j) {
        CHECK(isfinite(f.p1_y[j]), "hybrid: finite output after forward");
    }

    f_vector_t bad_target = {f.target, 1};
    f.cnn.Step_Errors(&f.cnn, &bad_target);
    CHECK(!f.cnn._err_done, "hybrid: wrong target width no-op");

    f_vector_t target = {f.target, 2};

    float *old_conv_w = copy_f(f.conv_w, 2);
    float *old_conv_b = copy_f(f.conv_b, 2);
    float *old_p0_w   = copy_f(f.p0_w, 27);
    float *old_p1_w   = copy_f(f.p1_w, 8);

    f.cnn.Step_Forward(&f.cnn);
    f.cnn.Step_Errors(&f.cnn, &target);
    CHECK(f.cnn._err_done, "hybrid: errors done");

    f.cnn.Step_Adjust(&f.cnn);
    CHECK(f.cnn._adj_done, "hybrid: adjust done");

    const float conv_lr = f.conv.lr;
    const float p0_lr   = f.pages[0].lr;
    const float p1_lr   = f.pages[1].lr;

    f.cnn.Step_Backward(&f.cnn);
    CHECK(!f.cnn._fwd_done && !f.cnn._err_done && !f.cnn._adj_done, "hybrid: flags cleared");

    CHECK(memcmp(f.conv_w, old_conv_w, sizeof(float) * 2) != 0, "hybrid: conv weights updated");
    CHECK(memcmp(f.p0_w, old_p0_w, sizeof(float) * 27) != 0, "hybrid: dense0 weights updated");
    CHECK(memcmp(f.p1_w, old_p1_w, sizeof(float) * 8) != 0, "hybrid: dense1 weights updated");

    float *g_conv = alloc_f(2);
    float *g_p0   = alloc_f(27);
    float *g_p1   = alloc_f(8);

    for (int i = 0; i < 2; ++i) {
        g_conv[i] = (old_conv_w[i] - f.conv_w[i]) / conv_lr;
    }
    for (int i = 0; i < 27; ++i) {
        g_p0[i] = (old_p0_w[i] - f.p0_w[i]) / p0_lr;
    }
    for (int i = 0; i < 8; ++i) {
        g_p1[i] = (old_p1_w[i] - f.p1_w[i]) / p1_lr;
    }

    memcpy(f.conv_w, old_conv_w, sizeof(float) * 2);
    memcpy(f.conv_b, old_conv_b, sizeof(float) * 2);
    memcpy(f.p0_w, old_p0_w, sizeof(float) * 27);
    memcpy(f.p1_w, old_p1_w, sizeof(float) * 8);

    const float eps = 1e-3f;

    int   best_conv   = 0;
    float best_conv_g = fabsf(g_conv[0]);
    for (int i = 1; i < 2; ++i) {
        if (fabsf(g_conv[i]) > best_conv_g) {
            best_conv_g = fabsf(g_conv[i]);
            best_conv   = i;
        }
    }

    int   best_p0   = 0;
    float best_p0_g = fabsf(g_p0[0]);
    for (int i = 1; i < 27; ++i) {
        if (fabsf(g_p0[i]) > best_p0_g) {
            best_p0_g = fabsf(g_p0[i]);
            best_p0   = i;
        }
    }

    {
        const float orig    = f.conv_w[best_conv];
        f.conv_w[best_conv] = orig + eps;
        const float lp      = hybrid_loss(&f);
        f.conv_w[best_conv] = orig - eps;
        const float lm      = hybrid_loss(&f);
        f.conv_w[best_conv] = orig;

        const float num = (lp - lm) / (2.0f * eps);
        CHECK(fabsf(num - g_conv[best_conv]) < 1e-2f, "hybrid: conv weight gradient");
    }

    {
        const float orig = f.p0_w[best_p0];
        f.p0_w[best_p0]  = orig + eps;
        const float lp   = hybrid_loss(&f);
        f.p0_w[best_p0]  = orig - eps;
        const float lm   = hybrid_loss(&f);
        f.p0_w[best_p0]  = orig;

        const float num = (lp - lm) / (2.0f * eps);
        CHECK(fabsf(num - g_p0[best_p0]) < 1e-2f, "hybrid: dense0 weight gradient");
    }

    free_f(old_conv_w);
    free_f(old_conv_b);
    free_f(old_p0_w);
    free_f(old_p1_w);
    free_f(g_conv);
    free_f(g_p0);
    free_f(g_p1);

    {
        g_cnn_t badcnn;
        g_cnn_vtable(&badcnn);

        float *saved     = f.pool.de_dx.ptr;
        f.pool.de_dx.ptr = NULL;

        CHECK(!badcnn.Create(&badcnn, f.stages, 2, &f.pages_wrap), "hybrid: bad gradient alias rejected");
        badcnn.Destroy(&badcnn);

        f.pool.de_dx.ptr = saved;
    }

    hybrid_fixture_free(&f);
}

static void test_cnn_dense_resources_validation(void) {
    HybridFixture f;

    CHECK(hybrid_fixture_create(&f), "cnn res: fixture");

    // Corrupt the dense neuron descriptors (length mismatch) and re-Create:
    // must be rejected before releasing the existing safe runner.
    g_neurons_t bad_neurons[2] = {f.dense_neurons[0], f.dense_neurons[1]};
    bad_neurons[1].len         = 3; // page 1 has 2 outputs

    f.cnn.dense_resources.neurons = bad_neurons;
    CHECK(!f.cnn.Create(&f.cnn, f.stages, 2, &f.pages_wrap), "cnn res: invalid dense resources rejected");
    CHECK(f.cnn._is_safe, "cnn res: old runner intact after invalid re-Create");

    // Restore valid resources and re-Create successfully.
    f.cnn.dense_resources.neurons = f.dense_neurons;
    CHECK(f.cnn.Create(&f.cnn, f.stages, 2, &f.pages_wrap), "cnn res: recreate with valid resources");

    f.cnn.Destroy(&f.cnn);
    hybrid_fixture_free(&f);
}

static void test_cnn_stage_page_aliasing(void) {
    HybridFixture f;

    CHECK(hybrid_fixture_create(&f), "cnn alias: fixture");
    CHECK(f.pool.y.ptr == f.pages[0].x.ptr, "cnn alias: intended last y/page x alias");

    // Intended last-stage y / first-page x alias remains accepted.
    CHECK(f.cnn.Check(&f.cnn, f.stages, 2, &f.pages_wrap), "cnn alias: intended y/x alias accepted");

    // Exact overlap: last stage de_dy aliases pages[0].de_dy.
    {
        float *saved     = f.pool.de_dy.ptr;
        f.pool.de_dy.ptr = f.pages[0].de_dy.ptr;

        CHECK(!f.cnn.Check(&f.cnn, f.stages, 2, &f.pages_wrap), "cnn alias: stage de_dy/page de_dy overlap rejected");
        CHECK(!f.cnn.Create(&f.cnn, f.stages, 2, &f.pages_wrap), "cnn alias: Create rejects stage/page overlap");
        CHECK(f.cnn._is_safe, "cnn alias: old runner intact after rejected Create");

        f.pool.de_dy.ptr = saved;
    }

    // Offset overlap: last stage de_dy sits inside pages[0].w.
    {
        float *saved     = f.pool.de_dy.ptr;
        f.pool.de_dy.ptr = f.pages[0].w.ptr + 1;

        CHECK(!f.cnn.Check(&f.cnn, f.stages, 2, &f.pages_wrap), "cnn alias: offset stage/page overlap rejected");

        f.pool.de_dy.ptr = saved;
    }

    CHECK(f.cnn.Check(&f.cnn, f.stages, 2, &f.pages_wrap), "cnn alias: restored fixture accepted");
    f.cnn.Destroy(&f.cnn);
    hybrid_fixture_free(&f);
}

static void test_conv_momentum(void) {
    ConvFixture f;

    conv_fixture_setup(&f, 1, 3, 3, 1, 3, 3, 1, 1, 0, 0, LINEAR, 1.0f, false);

    const int n_w = f.conv.w.len; // 9
    float    *vel = alloc_f(n_w);

    f.conv.velocity = (f_vector_t){vel, n_w};
    f.conv.momentum = 0.5f;

    CHECK(f.conv.Create(&f.conv), "conv momentum: create with velocity");
    CHECK(f.conv._is_safe, "conv momentum: safe");

    for (int i = 0; i < 9; ++i) {
        f.x[i] = 0.1f * (float)(i + 1);
        f.w[i] = 0.05f * (float)(i - 4);
    }
    f.b[0] = 0.01f;

    f.dedy[0] = 0.35f;

    float w_old[9];
    float b_old[1];
    memcpy(w_old, f.w, sizeof(w_old));
    memcpy(b_old, f.b, sizeof(b_old));

    // First run: velocity starts at zero, so v = lr * grad and W -= v.
    f.conv.Step_Forward(&f.conv);
    f.conv.Step_Errors(&f.conv);
    f.conv._adj_done = true;
    f.conv.Step_Backward(&f.conv);

    float grad[9];
    for (int i = 0; i < n_w; ++i) {
        grad[i] = (w_old[i] - f.w[i]) / 1.0f;
    }
    const float b_grad = (b_old[0] - f.b[0]) / 1.0f;

    CHECK(fabsf(f.b[0] - (b_old[0] - b_grad)) < 1e-5f, "conv momentum: bias uses plain SGD");

    // Same run again with a zero velocity buffer: identical update.
    memcpy(f.w, w_old, sizeof(w_old));
    memcpy(f.b, b_old, sizeof(b_old));
    for (int i = 0; i < n_w; ++i) {
        vel[i] = 0.0f;
    }

    f.conv.Step_Forward(&f.conv);
    f.conv.Step_Errors(&f.conv);
    f.conv._adj_done = true;
    f.conv.Step_Backward(&f.conv);

    int mismatch = 0;
    for (int i = 0; i < n_w; ++i) {
        if (fabsf(f.w[i] - (w_old[i] - grad[i])) > 1e-5f) {
            mismatch++;
        }
    }
    CHECK(mismatch == 0, "conv momentum: zero velocity matches plain SGD");

    // Third run with a seeded velocity: v = momentum * v_old + lr * grad.
    memcpy(f.w, w_old, sizeof(w_old));
    memcpy(f.b, b_old, sizeof(b_old));
    for (int i = 0; i < n_w; ++i) {
        vel[i] = 0.5f;
    }

    f.conv.Step_Forward(&f.conv);
    f.conv.Step_Errors(&f.conv);
    f.conv._adj_done = true;
    f.conv.Step_Backward(&f.conv);

    mismatch = 0;
    for (int i = 0; i < n_w; ++i) {
        const float expect_v = (0.5f * 0.5f) + grad[i];
        const float expect_w = w_old[i] - expect_v;

        if ((fabsf(vel[i] - expect_v) > 1e-5f) || (fabsf(f.w[i] - expect_w) > 1e-5f)) {
            mismatch++;
        }
    }
    CHECK(mismatch == 0, "conv momentum: velocity accumulation matches formula");

    // Hot weight updates clear the velocity buffer.
    float src[10];
    for (int i = 0; i < 10; ++i) {
        src[i] = 0.01f * (float)(i + 1);
    }
    CHECK(f.conv.Set_Weights(&f.conv, src, 10), "conv momentum: hot set");
    int nonzero = 0;
    for (int i = 0; i < n_w; ++i) {
        if (vel[i] != 0.0f) {
            nonzero++;
        }
    }
    CHECK(nonzero == 0, "conv momentum: hot set clears velocity");

    free_f(vel);
    conv_fixture_free(&f);
}

static void test_conv_momentum_validation(void) {
    {
        ConvFixture f;

        conv_fixture_setup(&f, 1, 2, 2, 1, 2, 2, 1, 1, 0, 0, LINEAR, 0.01f, false);
        f.conv.momentum = -0.1f;
        CHECK(!f.conv.Create(&f.conv), "conv momentum val: negative rejected");
        conv_fixture_free(&f);
    }

    {
        ConvFixture f;

        conv_fixture_setup(&f, 1, 2, 2, 1, 2, 2, 1, 1, 0, 0, LINEAR, 0.01f, false);
        f.conv.momentum = 1.0f;
        CHECK(!f.conv.Create(&f.conv), "conv momentum val: 1.0 rejected");
        conv_fixture_free(&f);
    }

    {
        ConvFixture f;

        conv_fixture_setup(&f, 1, 2, 2, 1, 2, 2, 1, 1, 0, 0, LINEAR, 0.01f, false);
        f.conv.momentum = NAN;
        CHECK(!f.conv.Create(&f.conv), "conv momentum val: NaN rejected");
        conv_fixture_free(&f);
    }

    {
        ConvFixture f;

        conv_fixture_setup(&f, 1, 2, 2, 1, 2, 2, 1, 1, 0, 0, LINEAR, 0.01f, false);
        float *vel      = alloc_f(f.conv.w.len + 1);
        f.conv.velocity = (f_vector_t){vel, f.conv.w.len + 1};
        f.conv.momentum = 0.5f;
        CHECK(!f.conv.Create(&f.conv), "conv momentum val: bad velocity length rejected");
        conv_fixture_free(&f);
        free_f(vel);
    }
}

static void test_cnn_conv_lr_schedule(void) {
    HybridFixture f;

    CHECK(hybrid_fixture_create(&f), "cnn lr: create");

    // Keep the scheduled lr below the heuristic's 0.1 clamp so the schedule
    // value is observable (with only the ±0.0001/0.0005 heuristic delta).
    f.conv.lr_base       = 0.08f;
    f.conv.lr_decay      = 0.5f;
    f.conv.lr_multiplier = 1.0f;
    f.conv.lr            = 0.08f;

    for (int i = 0; i < 16; ++i) {
        f.input[i] = 0.05f * (float)((i % 5) + 1);
    }
    f.target[0] = 1.0f;
    f.target[1] = 0.0f;

    f_vector_t target = {f.target, 2};

    f.cnn.Step_Forward(&f.cnn);
    f.cnn.Step_Errors(&f.cnn, &target);
    f.cnn.Step_Adjust(&f.cnn);

    // Schedule sets lr = lr_base * lr_multiplier, then the local heuristic
    // adds at most +0.0005 (or -0.0001) before clamping.
    CHECK(fabsf(f.conv.lr - 0.08f) <= 0.0005f + 1e-6f, "cnn lr: conv uses lr_base schedule");
    CHECK(fabsf(f.conv.lr_multiplier - 0.5f) < 1e-6f, "cnn lr: conv multiplier decayed once");

    f.cnn.Step_Backward(&f.cnn);

    f.cnn.Step_Forward(&f.cnn);
    f.cnn.Step_Errors(&f.cnn, &target);
    f.cnn.Step_Adjust(&f.cnn);

    CHECK(fabsf(f.conv.lr - 0.04f) <= 0.0005f + 1e-6f, "cnn lr: conv schedule decays per sample");
    CHECK(fabsf(f.conv.lr_multiplier - 0.25f) < 1e-6f, "cnn lr: conv multiplier decays again");

    f.cnn.Step_Backward(&f.cnn);

    hybrid_fixture_free(&f);
}

static void test_hot_weight_update_cnn(void) {
    // Convolution layer get/set
    {
        ConvFixture f;

        conv_fixture_setup(&f, 1, 4, 4, 2, 1, 1, 1, 1, 0, 0, TANH, 0.01f, true);
        CHECK(f.conv.Create(&f.conv), "conv hot: create");

        float src[4] = {1.25f, -0.5f, 0.75f, 2.0f};
        float dst[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        CHECK(f.conv.Set_Weights(&f.conv, src, 4), "conv hot: set");
        CHECK(memcmp(f.w, src, sizeof(float) * 2) == 0, "conv hot: weights set");
        CHECK(memcmp(f.b, src + 2, sizeof(float) * 2) == 0, "conv hot: biases set");

        CHECK(f.conv.Get_Weights(&f.conv, dst, 4), "conv hot: get");
        CHECK(memcmp(dst, src, sizeof(float) * 4) == 0, "conv hot: get round trip");

        CHECK(!f.conv.Get_Weights(&f.conv, NULL, 4), "conv hot: NULL dst rejected");
        CHECK(!f.conv.Get_Weights(&f.conv, dst, 3), "conv hot: get wrong count rejected");
        CHECK(!f.conv.Set_Weights(&f.conv, NULL, 4), "conv hot: NULL src rejected");
        CHECK(!f.conv.Set_Weights(&f.conv, src, 3), "conv hot: set wrong count rejected");

        float snap[4];
        memcpy(snap, src, sizeof(float) * 4);

        src[3] = NAN;
        CHECK(!f.conv.Set_Weights(&f.conv, src, 4), "conv hot: non-finite rejected");
        CHECK(memcmp(f.w, snap, sizeof(float) * 2) == 0, "conv hot: weights unchanged on failure");
        CHECK(memcmp(f.b, snap + 2, sizeof(float) * 2) == 0, "conv hot: biases unchanged on failure");
        src[3] = 2.0f;

        f.conv.Step_Forward(&f.conv);
        CHECK(f.conv._fwd_done, "conv hot: forward done");
        CHECK(!f.conv.Set_Weights(&f.conv, src, 4), "conv hot: set rejected mid-sample");
        CHECK(memcmp(f.w, snap, sizeof(float) * 2) == 0, "conv hot: weights unchanged mid-sample");
        CHECK(memcmp(f.b, snap + 2, sizeof(float) * 2) == 0, "conv hot: biases unchanged mid-sample");
        CHECK(f.conv.Get_Weights(&f.conv, dst, 4), "conv hot: get allowed mid-sample");
        CHECK(memcmp(dst, src, sizeof(float) * 4) == 0, "conv hot: mid-sample get matches");

        conv_fixture_free(&f);
    }

    // Hybrid CNN get/set
    {
        HybridFixture f;

        CHECK(hybrid_fixture_create(&f), "cnn hot: create");

        const int n_conv = 2;
        const int n_p0   = 27;
        const int n_p1   = 8;
        const int total  = n_conv + 2 + n_p0 + n_p1; // 39

        float src[39];
        float dst[39];
        float snap[39];

        for (int i = 0; i < total; ++i) {
            src[i] = 0.0625f * (float)(i + 1);
        }

        f.pages[0].velocity.ptr[0] = 0.5f;
        f.pages[1].velocity.ptr[0] = 0.5f;
        f.conv_vel[0]              = 0.5f;
        f.conv_vel[1]              = 0.5f;

        CHECK(f.cnn.Set_Weights(&f.cnn, src, total), "cnn hot: set");
        CHECK(memcmp(f.conv_w, src, sizeof(float) * (size_t)n_conv) == 0, "cnn hot: conv weights set");
        CHECK(memcmp(f.conv_b, src + n_conv, sizeof(float) * 2) == 0, "cnn hot: conv biases set");
        CHECK(memcmp(f.p0_w, src + 4, sizeof(float) * (size_t)n_p0) == 0, "cnn hot: layer 0 weights set");
        CHECK(memcmp(f.p1_w, src + 31, sizeof(float) * (size_t)n_p1) == 0, "cnn hot: layer 1 weights set");
        CHECK(f.pages[0].velocity.ptr[0] == 0.0f && f.pages[1].velocity.ptr[0] == 0.0f, "cnn hot: dense velocities cleared");
        CHECK(f.conv_vel[0] == 0.0f && f.conv_vel[1] == 0.0f, "cnn hot: conv velocity cleared");

        CHECK(f.cnn.Get_Weights(&f.cnn, dst, total), "cnn hot: get");
        CHECK(memcmp(dst, src, sizeof(float) * (size_t)total) == 0, "cnn hot: get round trip");

        memcpy(snap, src, sizeof(float) * (size_t)total);

        f.conv_vel[0] = 0.25f;
        f.conv_vel[1] = 0.25f;

        CHECK(!f.cnn.Set_Weights(&f.cnn, NULL, total), "cnn hot: NULL src rejected");
        CHECK(!f.cnn.Set_Weights(&f.cnn, src, total - 1), "cnn hot: set wrong count rejected");
        CHECK(!f.cnn.Get_Weights(&f.cnn, NULL, total), "cnn hot: NULL dst rejected");
        CHECK(!f.cnn.Get_Weights(&f.cnn, dst, total - 1), "cnn hot: get wrong count rejected");

        src[total - 1] = INFINITY;
        CHECK(!f.cnn.Set_Weights(&f.cnn, src, total), "cnn hot: non-finite rejected");
        CHECK(memcmp(f.conv_w, snap, sizeof(float) * (size_t)n_conv) == 0, "cnn hot: conv weights unchanged on failure");
        CHECK(memcmp(f.conv_b, snap + n_conv, sizeof(float) * 2) == 0, "cnn hot: conv biases unchanged on failure");
        CHECK(memcmp(f.p0_w, snap + 4, sizeof(float) * (size_t)n_p0) == 0, "cnn hot: layer 0 unchanged on failure");
        CHECK(memcmp(f.p1_w, snap + 31, sizeof(float) * (size_t)n_p1) == 0, "cnn hot: layer 1 unchanged on failure");
        CHECK(f.conv_vel[0] == 0.25f && f.conv_vel[1] == 0.25f, "cnn hot: conv velocity unchanged on failure");
        src[total - 1] = 0.0625f * (float)total;

        f.cnn.Step_Forward(&f.cnn);
        CHECK(f.cnn._fwd_done, "cnn hot: forward done");
        CHECK(!f.cnn.Set_Weights(&f.cnn, src, total), "cnn hot: set rejected mid-sample");
        CHECK(memcmp(f.conv_w, snap, sizeof(float) * (size_t)n_conv) == 0, "cnn hot: conv weights unchanged mid-sample");
        CHECK(memcmp(f.conv_b, snap + n_conv, sizeof(float) * 2) == 0, "cnn hot: conv biases unchanged mid-sample");
        CHECK(memcmp(f.p0_w, snap + 4, sizeof(float) * (size_t)n_p0) == 0, "cnn hot: layer 0 unchanged mid-sample");
        CHECK(memcmp(f.p1_w, snap + 31, sizeof(float) * (size_t)n_p1) == 0, "cnn hot: layer 1 unchanged mid-sample");
        CHECK(f.conv_vel[0] == 0.25f && f.conv_vel[1] == 0.25f, "cnn hot: conv velocity unchanged mid-sample");
        CHECK(f.cnn.Get_Weights(&f.cnn, dst, total), "cnn hot: get allowed mid-sample");
        CHECK(memcmp(dst, snap, sizeof(float) * (size_t)total) == 0, "cnn hot: mid-sample get matches");

        hybrid_fixture_free(&f);
    }
}

// -----------------------------------------------------------------------------

int main(void) {
    test_tensor_helpers();
    test_conv_forward_hand();
    test_conv_gradients();
    test_conv_validation();
    test_pool_forward_backward();
    test_pool_gradient();
    test_pool_validation();
    test_hybrid_model();
    test_cnn_dense_resources_validation();
    test_cnn_stage_page_aliasing();
    test_conv_momentum();
    test_conv_momentum_validation();
    test_cnn_conv_lr_schedule();
    test_hot_weight_update_cnn();

    printf("%d checks, %d failures\n", g_checks, g_failures);

    return g_failures ? 1 : 0;
}

// -----------------------------------------------------------------------------
// End of File
