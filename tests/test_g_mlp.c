/**
 * @file test_g_mlp.c
 *
 * @brief Regression tests for the MLP src/ fixes.
 *
 * @date December, 2026
 * @author Gino Francesco Bogo
 * @copyright Copyright (c) 2026 Gino Francesco Bogo. MIT License.
 * @version 1.0.0
 */

// -----------------------------------------------------------------------------
// Build & run:
//   clang -std=c11 -Wall -Wextra -fsanitize=address,undefined -I src all-sources tests/test_g_mlp.c -lm -o /tmp/opencode/test_g_mlp
//   /tmp/opencode/test_g_mlp
// -----------------------------------------------------------------------------

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "g_mlp.h"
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

typedef struct Storage {
    float      *x, *w, *z, *y, *dydz, *dedy, *af;
    g_neuron_t *neurons;  ///< Caller-owned neuron array (one per output neuron).
    float      *velocity; ///< Caller-owned momentum buffer (same shape as w).
} Storage;

typedef struct Fixture {
    g_page_t    *pages;
    Storage     *st;
    int          L;
    g_layer_t   *layers;       ///< Caller-owned layer array.
    g_neurons_t *neurons_desc; ///< Caller-owned neuron descriptors (one per layer).
    g_pages_t    wrap;
} Fixture;

static float *alloc_f(int n) {
    return calloc(n > 0 ? n : 1, sizeof(float));
}

static void storage_alloc(Storage *s, int fan_in, int fan_out, int af_len) {
    s->x        = alloc_f(fan_in);
    s->w        = alloc_f(fan_out * (fan_in + 1));
    s->z        = alloc_f(fan_out);
    s->y        = alloc_f(fan_out);
    s->dydz     = alloc_f(fan_out);
    s->dedy     = alloc_f(fan_out);
    s->af       = (af_len > 0) ? alloc_f(af_len) : NULL;
    s->neurons  = calloc(fan_out > 0 ? fan_out : 1, sizeof(g_neuron_t));
    s->velocity = alloc_f(fan_out * (fan_in + 1)); // zeroed: old calloc behavior
}

static void storage_free(Storage *s) {
    free(s->x);
    free(s->w);
    free(s->z);
    free(s->y);
    free(s->dydz);
    free(s->dedy);
    free(s->af);
    free(s->neurons);
    free(s->velocity);
    s->neurons  = NULL;
    s->velocity = NULL;
}

static void page_fill(g_page_t *p, Storage *s, int id, int fan_in, int fan_out, g_act_func_type_t af, int af_len, float lr) {
    g_page_reset(p);
    p->l_id = id;

    p->x.ptr = s->x;
    p->x.len = fan_in;

    p->w.ptr = s->w;
    p->w.row = fan_out;
    p->w.col = fan_in + 1;

    p->z.ptr = s->z;
    p->z.len = fan_out;

    p->y.ptr = s->y;
    p->y.len = fan_out;

    p->dy_dz.ptr = s->dydz;
    p->dy_dz.len = fan_out;

    p->de_dy.ptr = s->dedy;
    p->de_dy.len = fan_out;

    p->lr          = lr;
    p->mse         = 0.0f;
    p->af_type     = af;
    p->af_call     = NULL;
    p->af_args.ptr = s->af;
    p->af_args.len = af_len;

    // caller-owned momentum buffer (same shape as w), zeroed by storage_alloc
    p->velocity.ptr = s->velocity;
    p->velocity.row = fan_out;
    p->velocity.col = fan_in + 1;
}

// dims has L+1 entries; acts/af_lens have L entries (af_lens may be NULL -> 1)
static int fixture_build(Fixture *f, const int *dims, int L, const g_act_func_type_t *acts, const int *af_lens, float lr) {
    f->L            = L;
    f->pages        = calloc(L, sizeof(g_page_t));
    f->st           = calloc(L, sizeof(Storage));
    f->layers       = calloc(L, sizeof(g_layer_t));
    f->neurons_desc = calloc(L, sizeof(g_neurons_t));

    if ((f->pages == NULL) || (f->st == NULL) || (f->layers == NULL) || (f->neurons_desc == NULL)) {
        return 0;
    }

    for (int k = 0; k < L; ++k) {
        const int fan_in  = dims[k];
        const int fan_out = dims[k + 1];
        const int af_len  = af_lens ? af_lens[k] : 1;

        storage_alloc(&f->st[k], fan_in, fan_out, af_len);
        page_fill(&f->pages[k], &f->st[k], k, fan_in, fan_out, acts[k], af_len, lr);

        f->neurons_desc[k].ptr = f->st[k].neurons;
        f->neurons_desc[k].len = fan_out;
        g_layer_vtable(&f->layers[k]);

        // activation-arg defaults
        if (f->st[k].af != NULL) {
            if (acts[k] == ELU) {
                f->st[k].af[0] = 1.0f;
            } else if (acts[k] == LEAKY_RELU) {
                f->st[k].af[0] = 0.1f;
            } else if (acts[k] == PRELU) {
                for (int j = 0; j < fan_out; ++j) {
                    f->st[k].af[j] = 0.1f;
                }
            }
        }

        if (k > 0) {
            free(f->st[k].x);
            f->st[k].x        = NULL;
            f->pages[k].x.ptr = f->pages[k - 1].y.ptr; // chain y[k-1] -> x[k]
            f->pages[k].x.len = f->pages[k - 1].y.len;
        }
    }

    f->wrap.ptr = f->pages;
    f->wrap.len = L;

    return 1;
}

static void fixture_free(Fixture *f) {
    if (f->st != NULL) {
        for (int k = 0; k < f->L; ++k) {
            storage_free(&f->st[k]);
        }
    }
    free(f->st);
    free(f->pages);
    free(f->layers);
    free(f->neurons_desc);
    f->st           = NULL;
    f->pages        = NULL;
    f->layers       = NULL;
    f->neurons_desc = NULL;
}

/**
 * @brief Bind an MLP to a fixture's caller-owned resources (vtable + config).
 *
 * Must be called after any Destroy/re-Create and before Create(); it vtable's
 * the network and points its resources at the fixture's layer/neuron arrays.
 */
static void fixture_attach(Fixture *f, g_mlp_t *net) {
    g_mlp_vtable(net);
    net->resources.layers     = f->layers;
    net->resources.neurons    = f->neurons_desc;
    net->resources.layers_len = f->L;
}

/**
 * @brief Configure a standalone layer with a Storage's caller-owned neurons.
 */
static void layer_configure(g_layer_t *layer, const g_page_t *page, Storage *s) {
    layer->neurons.ptr = s->neurons;
    layer->neurons.len = page->y.len;
}

/**
 * @brief Configure a standalone layer with fixture layer k's neurons.
 */
static void fixture_layer_configure(g_layer_t *layer, Fixture *f, int k) {
    layer->neurons = f->neurons_desc[k];
}

static float net_error(Fixture *f, const float *target) {
    g_page_t *last = &f->pages[f->L - 1];
    float     e    = 0.0f;

    for (int j = 0; j < last->y.len; ++j) {
        const float d = last->y.ptr[j] - target[j];
        e += d * d;
    }

    return e;
}

// Numerical gradient check of one full training step.
// Returns number of mismatched weights.
static int grad_check(const char              *label,
                      const int               *dims,
                      int                      L,
                      const g_act_func_type_t *acts,
                      const int               *af_lens,
                      const float             *inputs,
                      const float             *target) {
    Fixture f;
    g_mlp_t net;
    int     mismatches = 0;

    if (!fixture_build(&f, dims, L, acts, af_lens, 0.01f)) {
        printf("FAIL grad_check(%s): fixture build\n", label);
        return 1;
    }

    fixture_attach(&f, &net);

    if (!net.Create(&net, &f.wrap)) {
        printf("FAIL grad_check(%s): network Create\n", label);
        fixture_free(&f);
        return 1;
    }

    net.Init_Weights_Seeded(&net, 0.0f, 42u);

    memcpy(f.pages[0].x.ptr, inputs, sizeof(float) * (size_t)dims[0]);

    // snapshot weights (+ af_args, for PReLU beta restore)
    float **snap_w   = calloc(L, sizeof(float *));
    float **snap_af  = calloc(L, sizeof(float *));
    float **analytic = calloc(L, sizeof(float *));
    int    *nw       = calloc(L, sizeof(int));
    float  *lr_used  = calloc(L, sizeof(float));

    for (int k = 0; k < L; ++k) {
        const int n = f.pages[k].w.row * f.pages[k].w.col;
        nw[k]       = n;
        snap_w[k]   = alloc_f(n);
        analytic[k] = alloc_f(n);
        memcpy(snap_w[k], f.st[k].w, sizeof(float) * (size_t)n);

        if ((f.pages[k].af_args.ptr != NULL) && (f.pages[k].af_args.len > 0)) {
            snap_af[k] = alloc_f(f.pages[k].af_args.len);
            memcpy(snap_af[k], f.st[k].af, sizeof(float) * (size_t)f.pages[k].af_args.len);
        }
    }

    // analytic step
    f_vector_t tgt;
    tgt.ptr = (float *)target;
    tgt.len = dims[L];

    net.Step_Forward(&net);
    net.Step_Errors(&net, &tgt);
    net.Step_Adjust(&net);

    for (int k = 0; k < L; ++k) {
        lr_used[k] = f.pages[k].lr;
    }

    net.Step_Backward(&net);

    for (int k = 0; k < L; ++k) {
        for (int i = 0; i < nw[k]; ++i) {
            analytic[k][i] = (snap_w[k][i] - f.st[k].w[i]) / lr_used[k];
        }
    }

    // restore pre-step weights and af_args
    for (int k = 0; k < L; ++k) {
        memcpy(f.st[k].w, snap_w[k], sizeof(float) * (size_t)nw[k]);

        if (snap_af[k] != NULL) {
            memcpy(f.st[k].af, snap_af[k], sizeof(float) * (size_t)f.pages[k].af_args.len);
        }
    }

    // finite differences
    const float eps = 1e-3f;

    for (int k = 0; k < L; ++k) {
        for (int i = 0; i < nw[k]; ++i) {
            const float orig = f.st[k].w[i];

            f.st[k].w[i] = orig + eps;
            net.Step_Forward(&net);
            const float ep = net_error(&f, target);

            f.st[k].w[i] = orig - eps;
            net.Step_Forward(&net);
            const float em = net_error(&f, target);

            f.st[k].w[i] = orig;

            const float fd  = (ep - em) / (2.0f * eps);
            const float an  = analytic[k][i];
            const float tol = 1e-2f + 1e-2f * fabsf(fd);

            if (fabsf(an - fd) > tol) {
                if (mismatches < 5) {
                    printf("  grad mismatch %s layer %d w[%d]: analytic=%f fd=%f\n", label, k, i, an, fd);
                }
                mismatches++;
            }
        }
    }

    for (int k = 0; k < L; ++k) {
        free(snap_w[k]);
        free(snap_af[k]);
        free(analytic[k]);
    }
    free(snap_w);
    free(snap_af);
    free(analytic);
    free(nw);
    free(lr_used);

    net.Destroy(&net);
    fixture_free(&f);

    printf("%s grad_check(%s): %d mismatches\n", mismatches ? "FAIL" : "ok  ", label, mismatches);
    g_checks++;
    if (mismatches) {
        g_failures++;
    }

    return mismatches;
}

// -----------------------------------------------------------------------------
// SECTION: RNG / Reproducibility
// -----------------------------------------------------------------------------

static void test_rng(void) {
    uint32_t a[8], b[8];

    g_random_seed(42u);
    for (int i = 0; i < 8; ++i) {
        a[i] = g_random_next();
    }
    g_random_seed(42u);
    for (int i = 0; i < 8; ++i) {
        b[i] = g_random_next();
    }
    CHECK(memcmp(a, b, sizeof(a)) == 0, "rng: same seed reproduces stream");

    // Known-answer check for the standard xoshiro256** stream (splitmix64 seed,
    // 16 discarded outputs, upper 32 bits returned).
    {
        const uint32_t expect[8] = {2648970654u, 3656692564u, 3038863171u, 3040103614u, 398830931u, 768897114u, 1873449034u, 2585633364u};

        g_random_seed(42u);
        int match = 1;
        for (int i = 0; i < 8; ++i) {
            if (g_random_next() != expect[i]) {
                match = 0;
            }
        }
        CHECK(match, "rng: matches xoshiro256** reference vector");
    }

    g_random_seed(0u);
    for (int i = 0; i < 8; ++i) {
        a[i] = g_random_next();
    }
    g_random_seed(1u);
    for (int i = 0; i < 8; ++i) {
        b[i] = g_random_next();
    }
    CHECK(memcmp(a, b, sizeof(a)) != 0, "rng: seed 0 differs from seed 1");

    // seed 0 stream must not be degenerate
    g_random_seed(0u);
    uint32_t first = g_random_next();
    int      same  = 0;
    for (int i = 0; i < 1000; ++i) {
        if (g_random_next() == first) {
            same++;
        }
    }
    CHECK(same < 100, "rng: seed 0 stream is not degenerate");

    // range bounds + mean
    g_random_seed(123u);
    double    sum = 0.0;
    int       inb = 1;
    const int N   = 100000;
    for (int i = 0; i < N; ++i) {
        const float v = g_random_range(2.0f, 3.0f);
        if (!((v >= 2.0f) && (v <= 3.0f))) {
            inb = 0;
        }
        sum += v;
    }
    CHECK(inb, "rng: range values within [min,max]");
    CHECK(fabs(sum / N - 2.5) < 0.01, "rng: range mean near midpoint");
}

static void test_seeded_init_reproducibility(void) {
    const int               dims[] = {3, 4, 2};
    const g_act_func_type_t acts[] = {TANH, SIGMOID};
    Fixture                 fa, fb;
    g_mlp_t                 na, nb;

    CHECK(fixture_build(&fa, dims, 2, acts, NULL, 0.01f) == 1, "seeded: fixture A");
    CHECK(fixture_build(&fb, dims, 2, acts, NULL, 0.01f) == 1, "seeded: fixture B");

    fixture_attach(&fa, &na);
    fixture_attach(&fb, &nb);
    CHECK(na.Create(&na, &fa.wrap) == true, "seeded: create A");
    CHECK(nb.Create(&nb, &fb.wrap) == true, "seeded: create B");

    na.Init_Weights_Seeded(&na, 0.25f, 123u);
    nb.Init_Weights_Seeded(&nb, 0.25f, 123u);

    int equal = 1;
    for (int k = 0; k < 2; ++k) {
        const int n = fa.pages[k].w.row * fa.pages[k].w.col;
        if (memcmp(fa.st[k].w, fb.st[k].w, sizeof(float) * (size_t)n) != 0) {
            equal = 0;
        }
    }
    CHECK(equal, "seeded: same seed gives identical weights");

    nb.Init_Weights_Seeded(&nb, 0.25f, 124u);
    int differ = 0;
    for (int k = 0; k < 2; ++k) {
        const int n = fa.pages[k].w.row * fa.pages[k].w.col;
        if (memcmp(fa.st[k].w, fb.st[k].w, sizeof(float) * (size_t)n) != 0) {
            differ = 1;
        }
    }
    CHECK(differ, "seeded: different seed gives different weights");

    // legacy time-seeded path still runs
    na.Init_Weights(&na, 0.0f);

    na.Destroy(&na);
    nb.Destroy(&nb);
    fixture_free(&fa);
    fixture_free(&fb);
}

// -----------------------------------------------------------------------------
// SECTION: Validation / Safety
// -----------------------------------------------------------------------------

static void test_partial_layer_create(void) {
    Storage   s;
    g_page_t  page;
    g_layer_t layer;
    float    *afbuf = NULL;

    storage_alloc(&s, 2, 2, 0); // LEAKY_RELU with NULL af_args: neuron Create must fail
    page_fill(&page, &s, 0, 2, 2, LEAKY_RELU, 0, 0.01f);

    g_layer_vtable(&layer);
    layer_configure(&layer, &page, &s);
    CHECK(layer.Create(&layer, &page, 0) == false, "partial layer: invalid af_args rejected");
    CHECK(page.af_call == NULL, "partial layer: af_call not left stale after failure");

    // retry after fixing af_args must succeed (previously bypassed/poisoned)
    afbuf            = alloc_f(1);
    afbuf[0]         = 0.1f;
    page.af_args.ptr = afbuf;
    page.af_args.len = 1;

    CHECK(layer.Create(&layer, &page, 0) == true, "partial layer: retry after fix succeeds");
    layer.Destroy(&layer);

    free(afbuf);
    storage_free(&s);
}

static void test_partial_network_create(void) {
    const int               dims[] = {2, 3, 2};
    const g_act_func_type_t acts[] = {TANH, LEAKY_RELU};
    Fixture                 f;
    g_mlp_t                 net;

    CHECK(fixture_build(&f, dims, 2, acts, NULL, 0.01f) == 1, "partial net: fixture");

    f.pages[1].af_args.ptr = NULL; // break layer 1 only
    f.pages[1].af_args.len = 0;

    fixture_attach(&f, &net);
    CHECK(net.Create(&net, &f.wrap) == false, "partial net: invalid 2nd layer rejected");

    f.pages[1].af_args.ptr = f.st[1].af;
    f.pages[1].af_args.len = 1;

    CHECK(net.Create(&net, &f.wrap) == true, "partial net: retry after fix succeeds");
    net.Destroy(&net);
    fixture_free(&f);
}

static void test_softmax_args_validation(void) {
    Storage   s;
    g_page_t  page;
    g_layer_t layer;

    // len 1 < 2
    storage_alloc(&s, 2, 3, 1);
    page_fill(&page, &s, 0, 2, 3, SOFTMAX, 1, 0.01f);
    g_layer_vtable(&layer);
    layer_configure(&layer, &page, &s);
    CHECK(layer.Create(&layer, &page, 0) == false, "softmax: short af_args rejected");
    CHECK(page.af_call == NULL, "softmax: af_call not set on failure");
    storage_free(&s);

    // NULL
    storage_alloc(&s, 2, 3, 0);
    page_fill(&page, &s, 0, 2, 3, SOFTMAX, 0, 0.01f);
    g_layer_vtable(&layer);
    layer_configure(&layer, &page, &s);
    CHECK(layer.Create(&layer, &page, 0) == false, "softmax: NULL af_args rejected");
    storage_free(&s);

    // aliased with z
    storage_alloc(&s, 2, 3, 2);
    page_fill(&page, &s, 0, 2, 3, SOFTMAX, 2, 0.01f);
    page.af_args.ptr = s.z;
    g_layer_vtable(&layer);
    layer_configure(&layer, &page, &s);
    CHECK(layer.Create(&layer, &page, 0) == false, "softmax: af_args aliasing z rejected");
    storage_free(&s);

    // valid
    storage_alloc(&s, 2, 3, 2);
    page_fill(&page, &s, 0, 2, 3, SOFTMAX, 2, 0.01f);
    g_layer_vtable(&layer);
    layer_configure(&layer, &page, &s);
    CHECK(layer.Create(&layer, &page, 0) == true, "softmax: len-2 af_args accepted");
    layer.Destroy(&layer);
    storage_free(&s);
}

static void test_page_validation(void) {
    Storage   s;
    g_page_t  page;
    g_layer_t layer;

    // UNKNOWN activation
    storage_alloc(&s, 2, 2, 1);
    page_fill(&page, &s, 0, 2, 2, UNKNOWN, 1, 0.01f);
    g_layer_vtable(&layer);
    layer_configure(&layer, &page, &s);
    CHECK(layer.Create(&layer, &page, 0) == false, "validation: UNKNOWN af_type rejected");
    storage_free(&s);

    // negative lr
    storage_alloc(&s, 2, 2, 1);
    page_fill(&page, &s, 0, 2, 2, TANH, 1, -0.1f);
    g_layer_vtable(&layer);
    layer_configure(&layer, &page, &s);
    CHECK(layer.Create(&layer, &page, 0) == false, "validation: negative lr rejected");
    storage_free(&s);

    // zero neurons
    storage_alloc(&s, 2, 0, 1);
    memset(&page, 0, sizeof(page));
    page_fill(&page, &s, 0, 2, 0, TANH, 1, 0.01f);
    g_layer_vtable(&layer);
    layer_configure(&layer, &page, &s);
    CHECK(layer.Create(&layer, &page, 0) == false, "validation: zero-row page rejected");
    storage_free(&s);
}

static void test_neuron_standalone_check(void) {
    Storage    s;
    g_page_t   page;
    g_neuron_t neuron;

    storage_alloc(&s, 1, 2, 1);
    page_fill(&page, &s, 0, 1, 2, TANH, 1, 0.01f);
    page.y.len = 1; // y shorter than z: neuron 1 must be rejected

    g_neuron_vtable(&neuron);
    CHECK(neuron.Create(&neuron, &page, 1) == false, "neuron: short y rejected");
    CHECK(neuron.Create(&neuron, &page, 0) == true, "neuron: valid index accepted");
    neuron.Destroy(&neuron);
    storage_free(&s);
}

static void test_matrix_corruption_guard(void) {
    const int               dims[] = {2, 3, 2};
    const g_act_func_type_t acts[] = {TANH, SIGMOID};
    Fixture                 f;
    g_mlp_t                 net;

    CHECK(fixture_build(&f, dims, 2, acts, NULL, 0.01f) == 1, "corrupt: fixture");

    fixture_attach(&f, &net);
    CHECK(net.Create(&net, &f.wrap) == true, "corrupt: create");

    f.pages[0].w.row = 0;   // simulate post-Create mutation
    net.Step_Forward(&net); // must not crash (ASan verifies)

    net.Destroy(&net);
    fixture_free(&f);
    CHECK(1, "corrupt: survived mutated page (see ASan)");
}

static void test_af_args_length_validation(void) {
    Storage   s;
    g_page_t  page;
    g_layer_t layer;

    // LEAKY_RELU: len must be >= 1
    storage_alloc(&s, 2, 2, 0);
    page_fill(&page, &s, 0, 2, 2, LEAKY_RELU, 0, 0.01f);
    g_layer_vtable(&layer);
    layer_configure(&layer, &page, &s);
    CHECK(layer.Create(&layer, &page, 0) == false, "af_args: LEAKY_RELU len=0 rejected");
    storage_free(&s);

    // ELU: len must be >= 1
    storage_alloc(&s, 2, 2, 0);
    page_fill(&page, &s, 0, 2, 2, ELU, 0, 0.01f);
    g_layer_vtable(&layer);
    layer_configure(&layer, &page, &s);
    CHECK(layer.Create(&layer, &page, 0) == false, "af_args: ELU len=0 rejected");
    storage_free(&s);

    // PRELU: len must equal y.len
    storage_alloc(&s, 2, 3, 2); // y.len=3 but af_len=2
    page_fill(&page, &s, 0, 2, 3, PRELU, 2, 0.01f);
    g_layer_vtable(&layer);
    layer_configure(&layer, &page, &s);
    CHECK(layer.Create(&layer, &page, 0) == false, "af_args: PRELU len!=y.len rejected");
    storage_free(&s);

    // PRELU: correct len works
    storage_alloc(&s, 2, 3, 3);
    page_fill(&page, &s, 0, 2, 3, PRELU, 3, 0.01f);
    g_layer_vtable(&layer);
    layer_configure(&layer, &page, &s);
    CHECK(layer.Create(&layer, &page, 0), "af_args: PRELU correct len accepted");
    layer.Destroy(&layer);
    storage_free(&s);
}

static void test_pages_check_alias(void) {
    const int               dims[] = {2, 3, 2};
    const g_act_func_type_t acts[] = {TANH, SIGMOID};
    Fixture                 f;
    g_mlp_t                 net;

    CHECK(fixture_build(&f, dims, 2, acts, NULL, 0.01f) == 1, "pages_check: fixture");
    g_mlp_vtable(&net);
    CHECK(net.Check(&net, &f.wrap) == true, "pages_check: valid chain accepted");

    f.pages[1].z.ptr = f.pages[0].z.ptr; // non-consecutive-style buffer sharing
    CHECK(net.Check(&net, &f.wrap) == false, "pages_check: shared z buffer rejected");

    fixture_free(&f);
}

// -----------------------------------------------------------------------------
// SECTION: Activation Functions
// -----------------------------------------------------------------------------

static void test_softplus_extremes(void) {
    Storage    s;
    g_page_t   page;
    g_neuron_t neuron;

    storage_alloc(&s, 1, 1, 1);
    page_fill(&page, &s, 0, 1, 1, SOFTPLUS, 1, 0.01f);

    g_neuron_vtable(&neuron);
    CHECK(neuron.Create(&neuron, &page, 0) == true, "softplus: create");

    page.z.ptr[0] = 1000.0f;
    neuron.Step_Forward_Y(&neuron);
    CHECK(isfinite(page.y.ptr[0]) && fabsf(page.y.ptr[0] - 1000.0f) < 1e-3f, "softplus: z=+1000 finite");
    CHECK(page.dy_dz.ptr[0] > 0.999f && page.dy_dz.ptr[0] <= 1.0f, "softplus: z=+1000 deriv ~1");

    page.z.ptr[0] = -1000.0f;
    neuron.Step_Forward_Y(&neuron);
    CHECK(isfinite(page.y.ptr[0]) && fabsf(page.y.ptr[0]) < 1e-6f, "softplus: z=-1000 finite");
    CHECK(page.dy_dz.ptr[0] >= 0.0f && page.dy_dz.ptr[0] < 1e-6f, "softplus: z=-1000 deriv ~0");

    page.z.ptr[0] = 0.0f;
    neuron.Step_Forward_Y(&neuron);
    CHECK(fabsf(page.y.ptr[0] - 0.693147f) < 1e-5f, "softplus: z=0 is log(2)");
    CHECK(fabsf(page.dy_dz.ptr[0] - 0.5f) < 1e-6f, "softplus: z=0 deriv 0.5");

    neuron.Destroy(&neuron);
    storage_free(&s);
}

static void test_gelu_hard_swish(void) {
    Storage    s;
    g_page_t   page;
    g_neuron_t neuron;

    storage_alloc(&s, 1, 1, 1);
    page_fill(&page, &s, 0, 1, 1, GELU, 1, 0.01f);

    g_neuron_vtable(&neuron);
    CHECK(neuron.Create(&neuron, &page, 0) == true, "gelu: create");

    page.z.ptr[0] = 0.0f;
    neuron.Step_Forward_Y(&neuron);
    CHECK(fabsf(page.y.ptr[0]) < 1e-6f, "gelu: z=0 is 0");
    CHECK(fabsf(page.dy_dz.ptr[0] - 0.5f) < 1e-6f, "gelu: z=0 deriv 0.5");

    page.z.ptr[0] = 1.0f;
    neuron.Step_Forward_Y(&neuron);
    CHECK(fabsf(page.y.ptr[0] - 0.84119199f) < 1e-4f, "gelu: z=1 value");
    CHECK(fabsf(page.dy_dz.ptr[0] - 1.08296408f) < 1e-4f, "gelu: z=1 deriv");

    page.z.ptr[0] = -1.0f;
    neuron.Step_Forward_Y(&neuron);
    CHECK(fabsf(page.y.ptr[0] + 0.15880801f) < 1e-4f, "gelu: z=-1 value");
    CHECK(fabsf(page.dy_dz.ptr[0] + 0.08296408f) < 1e-4f, "gelu: z=-1 deriv");

    page.z.ptr[0] = 1000.0f;
    neuron.Step_Forward_Y(&neuron);
    CHECK(isfinite(page.y.ptr[0]) && (fabsf(page.y.ptr[0] - 1000.0f) < 1e-3f), "gelu: z=+1000 saturated value");
    CHECK(page.dy_dz.ptr[0] == 1.0f, "gelu: z=+1000 deriv 1");

    page.z.ptr[0] = -1000.0f;
    neuron.Step_Forward_Y(&neuron);
    CHECK(isfinite(page.y.ptr[0]) && (fabsf(page.y.ptr[0]) < 1e-6f), "gelu: z=-1000 saturated value");
    CHECK(page.dy_dz.ptr[0] == 0.0f, "gelu: z=-1000 deriv 0");

    neuron.Destroy(&neuron);
    storage_free(&s);

    storage_alloc(&s, 1, 1, 1);
    page_fill(&page, &s, 0, 1, 1, HARD_SWISH, 1, 0.01f);

    g_neuron_vtable(&neuron);
    CHECK(neuron.Create(&neuron, &page, 0) == true, "hard_swish: create");

    const float hz[] = {0.0f, 1.0f, -2.0f, 3.0f, -3.0f, 4.0f, -4.0f};
    const float hy[] = {0.0f, 0.6666667f, -0.3333333f, 3.0f, 0.0f, 4.0f, 0.0f};
    const float hd[] = {0.5f, 0.8333333f, -0.1666667f, 1.0f, 0.0f, 1.0f, 0.0f};

    for (int i = 0; i < 7; ++i) {
        char label[64];

        page.z.ptr[0] = hz[i];
        neuron.Step_Forward_Y(&neuron);

        snprintf(label, sizeof(label), "hard_swish: z=%.0f value", (double)hz[i]);
        CHECK(fabsf(page.y.ptr[0] - hy[i]) < 1e-5f, label);

        snprintf(label, sizeof(label), "hard_swish: z=%.0f deriv", (double)hz[i]);
        CHECK(fabsf(page.dy_dz.ptr[0] - hd[i]) < 1e-5f, label);
    }

    neuron.Destroy(&neuron);
    storage_free(&s);
}

static void test_init_rows_differ(void) {
    const g_act_func_type_t acts[2] = {SOFTPLUS, LINEAR};

    for (int a = 0; a < 2; ++a) {
        Storage   s;
        g_page_t  page;
        g_layer_t layer;
        int       differ = 0;

        storage_alloc(&s, 3, 4, 1);
        page_fill(&page, &s, 0, 3, 4, acts[a], 1, 0.01f);

        g_layer_vtable(&layer);
        layer_configure(&layer, &page, &s);
        CHECK(layer.Create(&layer, &page, 0) == true, "init: layer create");

        g_random_seed(7u);
        layer.Init_Weights(&layer, 0.0f);

        float *r0 = f_matrix_row(&page.w, 0);
        float *r1 = f_matrix_row(&page.w, 1);

        for (int i = 0; i < 3; ++i) {
            if (r0[i] != r1[i]) {
                differ = 1;
            }
        }

        CHECK(differ, (a == 0) ? "init: SOFTPLUS rows differ (no all-ones)" : "init: LINEAR rows differ (no all-ones)");

        layer.Destroy(&layer);
        storage_free(&s);
    }
}

static void test_activation_extremes(void) {
    const struct {
        g_act_func_type_t af;
        const char       *name;
        float             z_max;
        float             z_min;
        float             y_at_zero;
        float             deriv_at_zero;
    } cases[] = {
        {      TANH,    "tanh", 1.0f,   -1.0f, 0.0f,  1.0f},
        {   SIGMOID, "sigmoid", 1.0f,    0.0f, 0.5f, 0.25f},
        {     SWISH,   "swish", 0.0f, -0.278f, 0.0f,  0.5f}, // approx
        {       ELU,     "elu", 1.0f,   -1.0f, 0.0f,  1.0f}, // alpha=1
        {LEAKY_RELU,   "leaky", 1.0f,   -0.1f, 0.0f,  0.1f}, // alpha=0.1
    };

    for (int c = 0; c < 5; ++c) {
        Storage    s;
        g_page_t   page;
        g_neuron_t neuron;

        storage_alloc(&s, 1, 1, 1);
        page_fill(&page, &s, 0, 1, 1, cases[c].af, 1, 0.01f);

        if (cases[c].af == ELU || cases[c].af == LEAKY_RELU) {
            s.af[0] = (cases[c].af == ELU) ? 1.0f : 0.1f;
        }

        g_neuron_vtable(&neuron);
        CHECK(neuron.Create(&neuron, &page, 0), "extremes: create");

        char label[64];

        page.z.ptr[0] = cases[c].z_max;
        neuron.Step_Forward_Y(&neuron);
        snprintf(label, sizeof(label), "extremes: %s z=max finite", cases[c].name);
        CHECK(isfinite(page.y.ptr[0]), label);

        page.z.ptr[0] = cases[c].z_min;
        neuron.Step_Forward_Y(&neuron);
        snprintf(label, sizeof(label), "extremes: %s z=min finite", cases[c].name);
        CHECK(isfinite(page.y.ptr[0]), label);

        page.z.ptr[0] = 0.0f;
        neuron.Step_Forward_Y(&neuron);
        snprintf(label, sizeof(label), "extremes: %s z=0 value", cases[c].name);
        CHECK(fabsf(page.y.ptr[0] - cases[c].y_at_zero) < 1e-4f, label);

        snprintf(label, sizeof(label), "extremes: %s z=0 deriv", cases[c].name);
        CHECK(fabsf(page.dy_dz.ptr[0] - cases[c].deriv_at_zero) < 1e-4f, label);

        neuron.Destroy(&neuron);
        storage_free(&s);
    }
}

static void test_activation_batch_parity(void) {
    const g_act_func_type_t types[] = {
        LINEAR,
        TANH,
        RELU,
        LEAKY_RELU,
        PRELU,
        SWISH,
        ELU,
        SOFTPLUS,
        GELU,
        HARD_SWISH,
        SIGMOID,
        SOFTMAX,
    };
    const char *names[] = {
        "linear",
        "tanh",
        "relu",
        "leaky_relu",
        "prelu",
        "swish",
        "elu",
        "softplus",
        "gelu",
        "hard_swish",
        "sigmoid",
        "softmax",
    };
    const int   n     = 4;
    const float zs[4] = {-3.0f, -0.75f, 0.0f, 2.0f};

    for (size_t t = 0; t < sizeof(types) / sizeof(types[0]); ++t) {
        Storage   s;
        g_page_t  page;
        const int af_len = (types[t] == PRELU) ? n : ((types[t] == SOFTMAX) ? 2 : 1);

        storage_alloc(&s, 2, n, af_len);
        page_fill(&page, &s, 0, 2, n, types[t], af_len, 0.01f);
        page.af_call = g_act_func_resolve(types[t]);
        CHECK(page.af_call != NULL, "batch parity: resolve");

        memcpy(s.z, zs, sizeof(zs));

        if (types[t] == LEAKY_RELU) {
            s.af[0] = 0.1f;
        } else if (types[t] == ELU) {
            s.af[0] = 1.0f;
        } else if (types[t] == PRELU) {
            for (int i = 0; i < n; ++i) {
                s.af[i] = 0.1f;
            }
        } else if (types[t] == SOFTMAX) {
            float zmax = s.z[0];
            for (int i = 1; i < n; ++i) {
                if (s.z[i] > zmax) {
                    zmax = s.z[i];
                }
            }
            float sum = 0.0f;
            for (int i = 0; i < n; ++i) {
                sum += expf(s.z[i] - zmax);
            }
            s.af[0] = sum;
            s.af[1] = zmax;
        }

        // Baseline: original per-neuron callback calls.
        for (int i = 0; i < n; ++i) {
            page.af_call(&page, i);
        }
        float y_ref[4];
        float dy_ref[4];
        memcpy(y_ref, s.y, sizeof(y_ref));
        memcpy(dy_ref, s.dydz, sizeof(dy_ref));

        // Batch page path.
        memset(s.y, 0, sizeof(y_ref));
        memset(s.dydz, 0, sizeof(dy_ref));
        g_act_func_apply_page(&page, n);

        for (int i = 0; i < n; ++i) {
            char label[64];
            snprintf(label, sizeof(label), "%s batch page y[%d]", names[t], i);
            CHECK(fabsf(s.y[i] - y_ref[i]) <= 1e-6f, label);
            snprintf(label, sizeof(label), "%s batch page dy[%d]", names[t], i);
            CHECK(fabsf(s.dydz[i] - dy_ref[i]) <= 1e-6f, label);
        }

        // Batch flat path.
        memset(s.y, 0, sizeof(y_ref));
        memset(s.dydz, 0, sizeof(dy_ref));
        g_act_func_apply(page.af_call, page.af_args, s.z, s.y, s.dydz, n);

        for (int i = 0; i < n; ++i) {
            char label[64];
            snprintf(label, sizeof(label), "%s batch flat y[%d]", names[t], i);
            CHECK(fabsf(s.y[i] - y_ref[i]) <= 1e-6f, label);
            snprintf(label, sizeof(label), "%s batch flat dy[%d]", names[t], i);
            CHECK(fabsf(s.dydz[i] - dy_ref[i]) <= 1e-6f, label);
        }

        storage_free(&s);
    }
}

static int g_custom_af_calls = 0;

static void custom_af(g_page_t *page, int n_id) {
    g_custom_af_calls++;
    page->y.ptr[n_id]     = page->z.ptr[n_id] + 1.0f;
    page->dy_dz.ptr[n_id] = 2.0f;
}

static void test_activation_custom_fallback(void) {
    Storage  s;
    g_page_t page;

    storage_alloc(&s, 1, 2, 1);
    page_fill(&page, &s, 0, 1, 2, TANH, 1, 0.01f);
    page.af_call = custom_af;
    s.z[0]       = 1.0f;
    s.z[1]       = 2.0f;

    g_custom_af_calls = 0;
    g_act_func_apply_page(&page, 2);
    CHECK(g_custom_af_calls == 2, "custom fallback: page calls");
    CHECK(s.y[0] == 2.0f && s.y[1] == 3.0f, "custom fallback: page output");
    CHECK(s.dydz[0] == 2.0f && s.dydz[1] == 2.0f, "custom fallback: page deriv");

    g_act_func_apply(page.af_call, page.af_args, s.z, s.y, s.dydz, 2);
    CHECK(g_custom_af_calls == 4, "custom fallback: flat calls");

    storage_free(&s);
}

// -----------------------------------------------------------------------------
// SECTION: Training Flow / Step Order
// -----------------------------------------------------------------------------

static void test_step_order(void) {
    const int               dims[]   = {2, 3, 2};
    const g_act_func_type_t acts[]   = {TANH, SIGMOID};
    const float             inputs[] = {0.5f, -0.25f};
    const float             target[] = {0.8f, 0.1f};
    Fixture                 f;
    g_mlp_t                 net;
    float                   before[64];

    CHECK(fixture_build(&f, dims, 2, acts, NULL, 0.01f) == 1, "order: fixture");

    fixture_attach(&f, &net);
    CHECK(net.Create(&net, &f.wrap) == true, "order: create");
    net.Init_Weights_Seeded(&net, 0.0f, 11u);
    memcpy(f.pages[0].x.ptr, inputs, sizeof(inputs));
    memcpy(before, f.st[0].w, sizeof(float) * 9); // 3 rows x (2 inputs + bias)

    f_vector_t tgt;
    tgt.ptr = (float *)target;
    tgt.len = 2;

    net.Step_Forward(&net);
    net.Step_Backward(&net); // no Errors/Adjust yet
    CHECK(memcmp(before, f.st[0].w, sizeof(float) * 9) == 0, "order: Backward before Errors is a no-op");

    net.Step_Errors(&net, &tgt);
    net.Step_Backward(&net); // no Adjust yet
    CHECK(memcmp(before, f.st[0].w, sizeof(float) * 9) == 0, "order: Backward before Adjust is a no-op");

    net.Step_Adjust(&net);
    net.Step_Backward(&net);
    CHECK(memcmp(before, f.st[0].w, sizeof(float) * 9) != 0, "order: full cycle updates weights");

    // repeated forward (inference-style) must still work
    net.Step_Forward(&net);
    net.Step_Forward(&net);

    net.Destroy(&net);
    fixture_free(&f);
}

static void test_recreate_network(void) {
    const int               dimsA[] = {2, 3, 2};
    const g_act_func_type_t actsA[] = {TANH, SIGMOID};
    const int               dimsB[] = {2, 4, 3};
    const g_act_func_type_t actsB[] = {RELU, TANH};
    Fixture                 fa, fb;
    g_mlp_t                 net;

    CHECK(fixture_build(&fa, dimsA, 2, actsA, NULL, 0.01f) == 1, "recreate: fixture A");
    CHECK(fixture_build(&fb, dimsB, 2, actsB, NULL, 0.01f) == 1, "recreate: fixture B");

    fixture_attach(&fa, &net);
    CHECK(net.Create(&net, &fa.wrap) == true, "recreate: first Create");

    // Invalid re-Create with stale fa resources against fb pages must be
    // rejected without destroying the still-valid network.
    CHECK(net.Create(&net, &fb.wrap) == false, "recreate: invalid resources rejected");
    CHECK(net._is_safe, "recreate: old network intact after invalid re-Create");

    net.Step_Forward(&net); // old (fa) config still usable
    CHECK(net._fwd_done, "recreate: old network still forwardable");

    // Destroy, then re-configure resources to fb and Create again.
    net.Destroy(&net);
    fixture_attach(&fb, &net);
    CHECK(net.Create(&net, &fb.wrap) == true, "recreate: second Create with new resources");

    fb.pages[0].x.ptr[0] = 0.5f;
    net.Step_Forward(&net); // must run against config B

    net.Destroy(&net);
    fixture_free(&fa);
    fixture_free(&fb);
}

static void test_multiple_forward_no_backward(void) {
    const int               dims[] = {2, 3, 2};
    const g_act_func_type_t acts[] = {TANH, SIGMOID};
    Fixture                 f;
    g_mlp_t                 net;

    CHECK(fixture_build(&f, dims, 2, acts, NULL, 0.01f), "multi_fwd: fixture");
    fixture_attach(&f, &net);
    CHECK(net.Create(&net, &f.wrap), "multi_fwd: create");
    net.Init_Weights_Seeded(&net, 0.0f, 3u);

    f.pages[0].x.ptr[0] = 0.5f;
    f.pages[0].x.ptr[1] = -0.5f;

    net.Step_Forward(&net);
    float y1[2];
    memcpy(y1, f.pages[1].y.ptr, sizeof(float) * 2);

    net.Step_Forward(&net);
    float y2[2];
    memcpy(y2, f.pages[1].y.ptr, sizeof(float) * 2);

    CHECK(memcmp(y1, y2, sizeof(float) * 2) == 0, "multi_fwd: repeated forward deterministic");
    CHECK(net._is_safe && f.pages[0].y.ptr != NULL, "multi_fwd: state intact");

    net.Destroy(&net);
    fixture_free(&f);
}

static void test_skip_step_adjust(void) {
    const int               dims[] = {2, 2, 1};
    const g_act_func_type_t acts[] = {LINEAR, SIGMOID};
    Fixture                 f;
    g_mlp_t                 net;
    const float             target[] = {0.5f};

    CHECK(fixture_build(&f, dims, 2, acts, NULL, 0.01f), "skip_adj: fixture");
    fixture_attach(&f, &net);
    CHECK(net.Create(&net, &f.wrap), "skip_adj: create");
    net.Init_Weights_Seeded(&net, 0.0f, 8u);

    f_vector_t tgt      = {(float *)target, 1};
    f.pages[0].x.ptr[0] = 0.5f;
    f.pages[0].x.ptr[1] = -0.5f;

    // Full cycle: works
    net.Step_Forward(&net);
    net.Step_Errors(&net, &tgt);
    net.Step_Adjust(&net);
    net.Step_Backward(&net);
    CHECK(f.pages[0].lr > 0.0f, "skip_adj: lr updated after full cycle");

    // Skip Adjust: Backward must be no-op
    float snap_w[2 * 3];
    int   nw0 = f.pages[0].w.row * f.pages[0].w.col;
    memcpy(snap_w, f.st[0].w, sizeof(float) * (size_t)nw0);

    net.Step_Forward(&net);
    net.Step_Errors(&net, &tgt);
    // Skip Step_Adjust
    net.Step_Backward(&net);

    int changed = 0;
    for (int i = 0; i < nw0; ++i) {
        if (fabsf(f.st[0].w[i] - snap_w[i]) > 1e-6f)
            changed = 1;
    }
    CHECK(!changed, "skip_adj: Backward without Adjust is no-op");

    // Next full cycle works
    net.Step_Forward(&net);
    net.Step_Errors(&net, &tgt);
    net.Step_Adjust(&net);
    net.Step_Backward(&net);
    CHECK(f.pages[0].lr > 0.0f, "skip_adj: subsequent cycle works");

    net.Destroy(&net);
    fixture_free(&f);
}

// -----------------------------------------------------------------------------
// SECTION: Loss Functions
// -----------------------------------------------------------------------------

static void test_cross_entropy_seed(void) {
    Fixture   f;
    g_mlp_t   net;
    const int dims[] = {2, 3, 2};
    const int L      = 2;

    const g_act_func_type_t acts[]    = {LINEAR, SOFTMAX};
    int                     af_lens[] = {1, 2};

    if (!fixture_build(&f, dims, L, acts, af_lens, 0.01f)) {
        printf("FAIL test_cross_entropy_seed: fixture build\n");
        return;
    }

    fixture_attach(&f, &net);
    CHECK(net.Create(&net, &f.wrap), "network Create");
    net.Init_Weights_Seeded(&net, 0.0f, 42u);

    const float in[] = {0.7f, -0.4f};
    const float tg[] = {0.8f, 0.1f};
    f_vector_t  tgt;
    tgt.ptr = (float *)tg;
    tgt.len = dims[L];

    memcpy(f.pages[0].x.ptr, in, sizeof(float) * (size_t)dims[0]);

    // MSE seed
    net.loss_type = LOSS_MSE;
    net.Step_Forward(&net);
    net.Step_Errors(&net, &tgt);
    float mse_grad[2];
    memcpy(mse_grad, f.pages[L - 1].de_dy.ptr, sizeof(float) * (size_t)f.pages[L - 1].de_dy.len);

    // restore weights (Step_Errors doesn't change weights, but Step_Forward is idempotent on y)
    net.Step_Forward(&net);

    // Cross-entropy seed
    net.loss_type = LOSS_CROSS_ENTROPY;
    net.Step_Errors(&net, &tgt);
    float ce_grad[2];
    memcpy(ce_grad, f.pages[L - 1].de_dy.ptr, sizeof(float) * (size_t)f.pages[L - 1].de_dy.len);

    int differ = 0;
    for (int j = 0; j < f.pages[L - 1].de_dy.len; ++j) {
        if (fabsf(mse_grad[j] - ce_grad[j]) > 1e-6f) {
            differ = 1;
        }
    }
    CHECK(differ, "cross-entropy seed gradient differs from MSE");

    net.Destroy(&net);
    fixture_free(&f);
}

static void test_cross_entropy_mismatch(void) {
    const int               dims[] = {2, 3, 2};
    const g_act_func_type_t acts[] = {TANH, SIGMOID}; // not SOFTMAX
    Fixture                 f;
    g_mlp_t                 net;
    const float             target[] = {0.8f, 0.1f};

    CHECK(fixture_build(&f, dims, 2, acts, NULL, 0.01f), "ce_mismatch: fixture");
    fixture_attach(&f, &net);
    CHECK(net.Create(&net, &f.wrap), "ce_mismatch: create");
    net.Init_Weights_Seeded(&net, 0.0f, 4u);
    net.loss_type = LOSS_CROSS_ENTROPY;

    f_vector_t tgt      = {(float *)target, 2};
    f.pages[0].x.ptr[0] = 0.5f;
    f.pages[0].x.ptr[1] = -0.5f;

    net.Step_Forward(&net);
    net.Step_Errors(&net, &tgt);

    // Cross-entropy requires SOFTMAX: Step_Errors must not seed anything.
    CHECK(!net._err_done, "ce_mismatch: Step_Errors is a no-op with SIGMOID output");
    CHECK(f.pages[1].de_dy.ptr[0] == 0.0f && f.pages[1].de_dy.ptr[1] == 0.0f, "ce_mismatch: gradient not seeded");

    net.Destroy(&net);
    fixture_free(&f);
}

static float ce_error(Fixture *f, const float *target) {
    g_page_t *last = &f->pages[f->L - 1];
    float     e    = 0.0f;

    for (int j = 0; j < last->y.len; ++j) {
        if (target[j] > 0.0f) {
            e -= target[j] * logf(last->y.ptr[j]);
        }
    }

    return e;
}

static void test_cross_entropy_gradient(void) {
    const int               dims[]    = {2, 3, 2};
    const g_act_func_type_t acts[]    = {TANH, SOFTMAX};
    int                     af_lens[] = {1, 2};
    Fixture                 f;
    g_mlp_t                 net;
    const float             inputs[] = {0.7f, -0.4f};
    const float             target[] = {0.0f, 1.0f}; // normalized (sum == 1)

    if (!fixture_build(&f, dims, 2, acts, af_lens, 0.01f)) {
        printf("FAIL ce_grad: fixture build\n");
        g_checks++;
        g_failures++;
        return;
    }

    fixture_attach(&f, &net);

    if (!net.Create(&net, &f.wrap)) {
        printf("FAIL ce_grad: network Create\n");
        g_checks++;
        g_failures++;
        fixture_free(&f);
        return;
    }

    net.Init_Weights_Seeded(&net, 0.0f, 42u);
    net.loss_type = LOSS_CROSS_ENTROPY;
    memcpy(f.pages[0].x.ptr, inputs, sizeof(inputs));

    const int n0 = f.pages[0].w.row * f.pages[0].w.col;
    const int n1 = f.pages[1].w.row * f.pages[1].w.col;

    float *snap0 = alloc_f(n0);
    float *snap1 = alloc_f(n1);
    memcpy(snap0, f.st[0].w, sizeof(float) * (size_t)n0);
    memcpy(snap1, f.st[1].w, sizeof(float) * (size_t)n1);

    f_vector_t tgt = {(float *)target, 2};

    net.Step_Forward(&net);
    net.Step_Errors(&net, &tgt);
    net.Step_Adjust(&net);

    const float lr0 = f.pages[0].lr;
    const float lr1 = f.pages[1].lr;

    net.Step_Backward(&net);

    float *an0 = alloc_f(n0);
    float *an1 = alloc_f(n1);

    for (int i = 0; i < n0; ++i) {
        an0[i] = (snap0[i] - f.st[0].w[i]) / lr0;
    }
    for (int i = 0; i < n1; ++i) {
        an1[i] = (snap1[i] - f.st[1].w[i]) / lr1;
    }

    int mismatches = 0;

    for (int k = 0; k < 2; ++k) {
        float       *W    = f.st[k].w;
        const float *snap = (k == 0) ? snap0 : snap1;
        const float *an   = (k == 0) ? an0 : an1;
        const int    nw   = (k == 0) ? n0 : n1;

        memcpy(W, snap, sizeof(float) * (size_t)nw);

        for (int i = 0; i < nw; ++i) {
            W[i] = snap[i] + 1e-3f;
            net.Step_Forward(&net);
            const float ep = ce_error(&f, target);

            W[i] = snap[i] - 1e-3f;
            net.Step_Forward(&net);
            const float em = ce_error(&f, target);

            W[i] = snap[i];

            const float fd  = (ep - em) / 2e-3f;
            const float tol = 1e-2f + 1e-2f * fabsf(fd);

            if (fabsf(an[i] - fd) > tol) {
                if (mismatches < 5) {
                    printf("  ce grad mismatch layer %d w[%d]: analytic=%f fd=%f\n", k, i, an[i], fd);
                }
                mismatches++;
            }
        }

        memcpy(W, snap, sizeof(float) * (size_t)nw);
    }

    CHECK(mismatches == 0, "cross-entropy: analytic gradient matches finite differences");

    free(an0);
    free(an1);
    free(snap0);
    free(snap1);
    net.Destroy(&net);
    fixture_free(&f);
}

static void test_target_out_of_range(void) {
    const int               dims[] = {2, 2, 1};
    const g_act_func_type_t acts[] = {LINEAR, SIGMOID};
    Fixture                 f;
    g_mlp_t                 net;

    CHECK(fixture_build(&f, dims, 2, acts, NULL, 0.01f), "target_range: fixture");
    fixture_attach(&f, &net);
    CHECK(net.Create(&net, &f.wrap), "target_range: create");
    net.Init_Weights_Seeded(&net, 0.0f, 6u);

    f.pages[0].x.ptr[0] = 0.5f;
    f.pages[0].x.ptr[1] = -0.5f;

    // Negative target
    float      tgt_neg[] = {-0.5f};
    f_vector_t tgt       = {tgt_neg, 1};
    net.Step_Forward(&net);
    net.Step_Errors(&net, &tgt);
    CHECK(isfinite(f.pages[1].de_dy.ptr[0]), "target_range: negative target finite");
    net.Step_Adjust(&net);
    net.Step_Backward(&net);

    // Target > 1
    float tgt_big[] = {2.0f};
    tgt.ptr         = tgt_big;
    net.Init_Weights_Seeded(&net, 0.0f, 6u);
    net.Step_Forward(&net);
    net.Step_Errors(&net, &tgt);
    CHECK(isfinite(f.pages[1].de_dy.ptr[0]), "target_range: >1 target finite");
    net.Step_Adjust(&net);
    net.Step_Backward(&net);

    net.Destroy(&net);
    fixture_free(&f);
}

// -----------------------------------------------------------------------------
// SECTION: Gradient Correctness
// -----------------------------------------------------------------------------

static void test_gradient_checks(void) {
    {
        const int               dims[] = {2, 3, 2};
        const g_act_func_type_t acts[] = {TANH, SIGMOID};
        const float             in[]   = {0.7f, -0.4f};
        const float             tg[]   = {0.8f, 0.1f};
        (void)grad_check("tanh->sigmoid", dims, 2, acts, NULL, in, tg);
    }
    {
        const int               dims[] = {2, 3, 3};
        const g_act_func_type_t acts[] = {TANH, SOFTMAX};
        const int               afl[]  = {1, 2};
        const float             in[]   = {0.7f, -0.4f};
        const float             tg[]   = {0.2f, 0.5f, 0.3f};
        (void)grad_check("tanh->softmax(out)", dims, 2, acts, afl, in, tg);
    }
    {
        const int               dims[] = {2, 3, 2};
        const g_act_func_type_t acts[] = {SOFTMAX, SIGMOID};
        const int               afl[]  = {2, 1};
        const float             in[]   = {0.7f, -0.4f};
        const float             tg[]   = {0.8f, 0.1f};
        (void)grad_check("softmax(hidden)->sigmoid", dims, 2, acts, afl, in, tg);
    }

    // every hidden activation -> sigmoid output
    const g_act_func_type_t hidden_acts[] = {
        LINEAR, TANH, RELU, LEAKY_RELU, PRELU, SWISH, ELU, SOFTPLUS, GELU, HARD_SWISH, SIGMOID, SOFTMAX};
    const char *names[] = {
        "LINEAR", "TANH", "RELU", "LEAKY_RELU", "PRELU", "SWISH", "ELU", "SOFTPLUS", "GELU", "HARD_SWISH", "SIGMOID", "SOFTMAX"};

    for (int a = 0; a < 12; ++a) {
        const int               dims[] = {2, 4, 2};
        const g_act_func_type_t acts[] = {hidden_acts[a], SIGMOID};
        int                     afl[2] = {1, 1};

        if (hidden_acts[a] == PRELU) {
            afl[0] = 4;
        } else if (hidden_acts[a] == SOFTMAX) {
            afl[0] = 2;
        }

        const float in[] = {0.7f, -0.4f};
        const float tg[] = {0.8f, 0.1f};

        char label[64];
        snprintf(label, sizeof(label), "%s(hidden)->sigmoid", names[a]);
        (void)grad_check(label, dims, 2, acts, afl, in, tg);
    }
}

static void test_prelu_beta_learning(void) {
    const int               dims[]    = {2, 2, 1};
    const g_act_func_type_t acts[]    = {PRELU, SIGMOID};
    const int               af_lens[] = {2, 1};
    Fixture                 f;
    g_mlp_t                 net;
    const float             target[] = {0.2f};

    CHECK(fixture_build(&f, dims, 2, acts, af_lens, 0.01f) == 1, "prelu: fixture");

    f.st[0].af[0] = 0.5f;
    f.st[0].af[1] = 0.5f;

    // page0 weights: all zero except biases -> z = [-1, +2]
    f.st[0].w[0 * 3 + 2] = -1.0f;
    f.st[0].w[1 * 3 + 2] = 2.0f;
    // page1 weights: [1, 1 | 0]
    f.st[1].w[0] = 1.0f;
    f.st[1].w[1] = 1.0f;
    f.st[1].w[2] = 0.0f;

    f.pages[0].x.ptr[0] = 1.0f;
    f.pages[0].x.ptr[1] = -1.0f;

    fixture_attach(&f, &net);
    CHECK(net.Create(&net, &f.wrap) == true, "prelu: create");

    f_vector_t tgt;
    tgt.ptr = (float *)target;
    tgt.len = 1;

    net.Step_Forward(&net);
    net.Step_Errors(&net, &tgt);
    net.Step_Adjust(&net);
    net.Step_Backward(&net);

    CHECK(f.st[0].af[1] == 0.5f, "prelu: beta of positive-z neuron unchanged");
    CHECK(f.st[0].af[0] != 0.5f, "prelu: beta of negative-z neuron learned");

    net.Destroy(&net);
    fixture_free(&f);
}

static void test_deep_network_gradients(void) {
    const int               dims[]    = {4, 8, 8, 4, 2};
    const g_act_func_type_t acts[]    = {TANH, RELU, TANH, SOFTMAX};
    int                     af_lens[] = {1, 1, 1, 2};
    const float             in[]      = {0.5f, -0.3f, 0.7f, -0.1f};
    const float             tg[]      = {0.2f, 0.8f};

    int mismatches = grad_check("deep_4_layer", dims, 4, acts, af_lens, in, tg);
    CHECK(mismatches == 0, "deep: gradient check passes");
}

static void test_large_network(void) {
    const int               dims[]    = {16, 32, 32, 16, 8};
    const g_act_func_type_t acts[]    = {RELU, RELU, RELU, SOFTMAX};
    int                     af_lens[] = {1, 1, 1, 2};
    const float             in[] = {1.0f, -1.0f, 0.5f, -0.5f, 0.2f, -0.2f, 0.1f, -0.1f, 0.9f, -0.9f, 0.3f, -0.3f, 0.7f, -0.7f, 0.4f, -0.4f};
    const float             tg[] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};

    int mismatches = grad_check("large_4_layer", dims, 4, acts, af_lens, in, tg);
    CHECK(mismatches == 0, "large: gradient check passes");
}

static void test_softmax_hidden_gradient(void) {
    const int               dims[]    = {2, 4, 2};
    const int               L         = 2;
    const g_act_func_type_t acts[]    = {SOFTMAX, SIGMOID};
    int                     af_lens[] = {2, 1};
    const float             in[]      = {0.7f, -0.4f};
    const float             tg[]      = {0.8f, 0.1f};

    int mismatches = grad_check("softmax_hidden->sigmoid", dims, L, acts, af_lens, in, tg);
    CHECK(mismatches == 0, "softmax_hidden: gradient check passes");
}

static void test_chained_softmax(void) {
    const int               dims[]    = {2, 3, 3, 2};
    const g_act_func_type_t acts[]    = {SOFTMAX, SOFTMAX, SIGMOID};
    int                     af_lens[] = {2, 2, 1};
    const float             in[]      = {0.5f, -0.3f};
    const float             tg[]      = {0.8f, 0.1f};

    Fixture f;
    g_mlp_t net;

    CHECK(fixture_build(&f, dims, 3, acts, af_lens, 0.01f), "chained_sm: fixture");
    fixture_attach(&f, &net);
    CHECK(net.Create(&net, &f.wrap), "chained_sm: create");
    net.Init_Weights_Seeded(&net, 0.0f, 9u);

    f_vector_t tgt = {(float *)tg, 2};
    memcpy(f.pages[0].x.ptr, in, sizeof(in));

    net.Step_Forward(&net);
    net.Step_Errors(&net, &tgt);
    net.Step_Adjust(&net);
    net.Step_Backward(&net);

    CHECK(isfinite(f.pages[0].lr), "chained_sm: lr stays finite");
    CHECK(isfinite(f.pages[1].lr), "chained_sm: lr2 stays finite");
    CHECK(isfinite(f.pages[2].lr), "chained_sm: lr3 stays finite");

    net.Destroy(&net);
    fixture_free(&f);
}

// -----------------------------------------------------------------------------
// SECTION: Momentum / Learning Rate Scheduling
// -----------------------------------------------------------------------------

static void test_momentum_update(void) {
    Fixture   f;
    g_mlp_t   net;
    const int dims[] = {2, 3, 2};
    const int L      = 2;

    const g_act_func_type_t acts[]    = {LINEAR, SOFTMAX};
    int                     af_lens[] = {1, 2};

    if (!fixture_build(&f, dims, L, acts, af_lens, 0.01f)) {
        printf("FAIL test_momentum_update: fixture build\n");
        return;
    }

    // set momentum on all pages
    for (int k = 0; k < L; ++k) {
        f.pages[k].momentum = 0.9f;
        f.pages[k].lr_base  = 0.01f;
    }

    fixture_attach(&f, &net);
    CHECK(net.Create(&net, &f.wrap), "network Create");
    net.Init_Weights_Seeded(&net, 0.0f, 42u);

    const float in[] = {0.7f, -0.4f};
    const float tg[] = {0.8f, 0.1f};
    f_vector_t  tgt;
    tgt.ptr = (float *)tg;
    tgt.len = dims[L];

    memcpy(f.pages[0].x.ptr, in, sizeof(float) * (size_t)dims[0]);

    // snapshot weights before
    float snap_w[3 * 3];  // layer 0: 3 rows x 3 cols
    float snap_w2[2 * 4]; // layer 1: 2 rows x 4 cols
    int   nw0 = f.pages[0].w.row * f.pages[0].w.col;
    int   nw1 = f.pages[1].w.row * f.pages[1].w.col;
    memcpy(snap_w, f.st[0].w, sizeof(float) * (size_t)nw0);
    memcpy(snap_w2, f.st[1].w, sizeof(float) * (size_t)nw1);

    // two training steps with momentum
    for (int s = 0; s < 2; ++s) {
        net.Step_Forward(&net);
        net.Step_Errors(&net, &tgt);
        net.Step_Adjust(&net);
        net.Step_Backward(&net);
    }

    // velocity should be non-zero after momentum steps
    int velocity_nonzero = 0;
    if (f.pages[0].velocity.ptr != NULL) {
        for (int v = 0; v < f.pages[0].velocity.row * f.pages[0].velocity.col; ++v) {
            if (f.pages[0].velocity.ptr[v] != 0.0f) {
                velocity_nonzero = 1;
                break;
            }
        }
    }
    CHECK(velocity_nonzero, "momentum velocity is non-zero after steps");

    // weights should have changed
    int weights_changed = 0;
    for (int i = 0; i < nw0; ++i) {
        if (fabsf(f.st[0].w[i] - snap_w[i]) > 1e-6f) {
            weights_changed = 1;
            break;
        }
    }
    for (int i = 0; i < nw1 && !weights_changed; ++i) {
        if (fabsf(f.st[1].w[i] - snap_w2[i]) > 1e-6f) {
            weights_changed = 1;
        }
    }
    CHECK(weights_changed, "weights changed after momentum steps");

    net.Destroy(&net);
    fixture_free(&f);
}

static void test_plain_sgd_equivalence(void) {
    const int               dims[]    = {2, 3, 2};
    const g_act_func_type_t acts[]    = {LINEAR, SOFTMAX};
    int                     af_lens[] = {1, 2};
    Fixture                 fv, fn;
    g_mlp_t                 netv, netn;

    CHECK(fixture_build(&fv, dims, 2, acts, af_lens, 0.01f) == 1, "sgd: fixture velocity");
    CHECK(fixture_build(&fn, dims, 2, acts, af_lens, 0.01f) == 1, "sgd: fixture plain");

    // Plain SGD variant: momentum 0 with a NULL velocity buffer.
    for (int k = 0; k < 2; ++k) {
        fn.pages[k].velocity.ptr = NULL;
        fn.pages[k].velocity.row = 0;
        fn.pages[k].velocity.col = 0;
    }

    fixture_attach(&fv, &netv);
    fixture_attach(&fn, &netn);
    CHECK(netv.Create(&netv, &fv.wrap), "sgd: create velocity");
    CHECK(netn.Create(&netn, &fn.wrap), "sgd: create plain");

    netv.Init_Weights_Seeded(&netv, 0.0f, 77u);
    netn.Init_Weights_Seeded(&netn, 0.0f, 77u);

    const float in[] = {0.7f, -0.4f};
    const float tg[] = {0.8f, 0.1f};
    f_vector_t  tgt  = {(float *)tg, 2};
    memcpy(fv.pages[0].x.ptr, in, sizeof(in));
    memcpy(fn.pages[0].x.ptr, in, sizeof(in));

    for (int s = 0; s < 5; ++s) {
        netv.Step_Forward(&netv);
        netv.Step_Errors(&netv, &tgt);
        netv.Step_Adjust(&netv);
        netv.Step_Backward(&netv);

        netn.Step_Forward(&netn);
        netn.Step_Errors(&netn, &tgt);
        netn.Step_Adjust(&netn);
        netn.Step_Backward(&netn);
    }

    int same = 1;
    for (int k = 0; k < 2 && same; ++k) {
        const int n = fv.pages[k].w.row * fv.pages[k].w.col;
        if (memcmp(fv.st[k].w, fn.st[k].w, sizeof(float) * (size_t)n) != 0) {
            same = 0;
        }
    }
    CHECK(same, "sgd: NULL velocity matches velocity path");

    netv.Destroy(&netv);
    netn.Destroy(&netn);
    fixture_free(&fv);
    fixture_free(&fn);
}

static void test_lr_decay(void) {
    Fixture   f;
    g_mlp_t   net;
    const int dims[] = {2, 3, 2};
    const int L      = 2;

    const g_act_func_type_t acts[]    = {LINEAR, SOFTMAX};
    int                     af_lens[] = {1, 2};

    if (!fixture_build(&f, dims, L, acts, af_lens, 0.01f)) {
        printf("FAIL test_lr_decay: fixture build\n");
        return;
    }

    for (int k = 0; k < L; ++k) {
        f.pages[k].lr_base = 0.01f;
    }

    fixture_attach(&f, &net);
    net.lr_decay = 0.5f;
    CHECK(net.Create(&net, &f.wrap), "network Create");
    net.Init_Weights_Seeded(&net, 0.0f, 42u);

    const float in[] = {0.7f, -0.4f};
    const float tg[] = {0.8f, 0.1f};
    f_vector_t  tgt;
    tgt.ptr = (float *)tg;
    tgt.len = dims[L];

    memcpy(f.pages[0].x.ptr, in, sizeof(float) * (size_t)dims[0]);

    float lr0_before = f.pages[0].lr;
    float lr0_after1, lr0_after2;

    net.Step_Forward(&net);
    net.Step_Errors(&net, &tgt);
    net.Step_Adjust(&net);
    lr0_after1 = f.pages[0].lr;

    net.Step_Forward(&net);
    net.Step_Errors(&net, &tgt);
    net.Step_Adjust(&net);
    lr0_after2 = f.pages[0].lr;

    // first Step_Adjust: lr = lr_base * 1.0f (then layer heuristic adjusts slightly)
    CHECK(fabsf(lr0_after1 - lr0_before) < 0.001f, "lr near base on first Step_Adjust");
    // second Step_Adjust: lr = lr_base * 0.5f (decay visible)
    CHECK(lr0_after2 < lr0_after1 - 0.001f, "lr decays after second Step_Adjust");

    net.Destroy(&net);
    fixture_free(&f);
}

static void test_lr_no_base_preserves_lr(void) {
    Fixture   f;
    g_mlp_t   net;
    const int dims[] = {2, 3, 2};
    const int L      = 2;

    const g_act_func_type_t acts[]    = {LINEAR, SOFTMAX};
    int                     af_lens[] = {1, 2};

    if (!fixture_build(&f, dims, L, acts, af_lens, 0.01f)) {
        printf("FAIL test_lr_no_base_preserves_lr: fixture build\n");
        return;
    }

    fixture_attach(&f, &net);
    net.lr_decay = 0.5f;
    CHECK(net.Create(&net, &f.wrap), "no-base lr: network Create");
    net.Init_Weights_Seeded(&net, 0.0f, 42u);

    const float in[] = {0.7f, -0.4f};
    const float tg[] = {0.8f, 0.1f};
    f_vector_t  tgt  = {(float *)tg, dims[L]};

    memcpy(f.pages[0].x.ptr, in, sizeof(in));

    for (int k = 0; k < L; ++k) {
        CHECK(f.pages[k].lr_base == 0.0f, "no-base lr: lr_base is zero");
    }

    const float lr0_before = f.pages[0].lr;
    const float lr1_before = f.pages[1].lr;

    net.Step_Forward(&net);
    net.Step_Errors(&net, &tgt);
    net.Step_Adjust(&net);

    // lr_base == 0 disables the schedule; only the heuristic delta applies.
    CHECK(fabsf(f.pages[0].lr - lr0_before) <= 0.0005f + 1e-6f, "no-base lr: page lr preserved");
    CHECK(fabsf(f.pages[1].lr - lr1_before) <= 0.0005f + 1e-6f, "no-base lr: output lr preserved");

    net.Destroy(&net);
    fixture_free(&f);
}

static void test_extreme_learning_rates(void) {
    const int               dims[] = {2, 2, 1};
    const g_act_func_type_t acts[] = {LINEAR, SIGMOID};
    Fixture                 f;
    g_mlp_t                 net;
    const float             target[] = {0.5f};

    // Large learning rate: must not crash, weights change
    CHECK(fixture_build(&f, dims, 2, acts, NULL, 1.0f), "extreme_lr: fixture large");
    fixture_attach(&f, &net);
    CHECK(net.Create(&net, &f.wrap), "extreme_lr: create large");
    net.Init_Weights_Seeded(&net, 0.0f, 2u);

    float snap_w[2 * 3];
    int   nw0 = f.pages[0].w.row * f.pages[0].w.col;
    memcpy(snap_w, f.st[0].w, sizeof(float) * (size_t)nw0);
    f.pages[0].x.ptr[0] = 0.5f;
    f.pages[0].x.ptr[1] = -0.5f;

    f_vector_t tgt = {(float *)target, 1};
    net.Step_Forward(&net);
    net.Step_Errors(&net, &tgt);
    net.Step_Adjust(&net);
    net.Step_Backward(&net);

    int changed = 0;
    for (int i = 0; i < nw0; ++i) {
        if (fabsf(f.st[0].w[i] - snap_w[i]) > 1e-6f)
            changed = 1;
    }
    CHECK(changed, "extreme_lr: large lr changes weights");
    CHECK(isfinite(f.pages[0].lr) && f.pages[0].lr >= 0.0001f && f.pages[0].lr <= 0.1f, "extreme_lr: lr stays clamped");

    net.Destroy(&net);
    fixture_free(&f);
}

// -----------------------------------------------------------------------------
// SECTION: Hot Weight Updates
// -----------------------------------------------------------------------------

static void test_hot_weight_update(void) {
    Fixture   f;
    g_mlp_t   net;
    const int dims[] = {2, 3, 2};
    const int L      = 2;

    const g_act_func_type_t acts[]    = {LINEAR, SOFTMAX};
    int                     af_lens[] = {1, 2};

    if (!fixture_build(&f, dims, L, acts, af_lens, 0.01f)) {
        printf("FAIL test_hot_weight_update: fixture build\n");
        return;
    }

    const int n0    = f.pages[0].w.row * f.pages[0].w.col;
    const int n1    = f.pages[1].w.row * f.pages[1].w.col;
    const int total = n0 + n1;

    CHECK(n0 == 9 && n1 == 8 && total == 17, "hot: expected fixture sizes");

    fixture_attach(&f, &net);
    CHECK(net.Create(&net, &f.wrap), "hot: network Create");

    float src[17];
    float dst[17];
    float snap[17];

    for (int i = 0; i < total; ++i) {
        src[i] = 0.125f * (float)(i + 1);
    }

    CHECK(net.Set_Weights(&net, src, total), "hot: network set");
    CHECK(memcmp(f.st[0].w, src, sizeof(float) * (size_t)n0) == 0, "hot: layer 0 weights set");
    CHECK(memcmp(f.st[1].w, src + n0, sizeof(float) * (size_t)n1) == 0, "hot: layer 1 weights set");

    CHECK(net.Get_Weights(&net, dst, total), "hot: network get");
    CHECK(memcmp(dst, src, sizeof(float) * (size_t)total) == 0, "hot: network get round trip");

    CHECK(net.Get_Layer_Weights(&net, 1, dst, n1), "hot: per-layer get");
    CHECK(memcmp(dst, src + n0, sizeof(float) * (size_t)n1) == 0, "hot: per-layer get round trip");

    // Momentum velocity is cleared by a successful network update.
    f.pages[0].velocity.ptr[0] = 0.5f;
    f.pages[1].velocity.ptr[0] = 0.5f;
    CHECK(net.Set_Weights(&net, src, total), "hot: network set clears momentum");
    CHECK(f.pages[0].velocity.ptr[0] == 0.0f && f.pages[1].velocity.ptr[0] == 0.0f, "hot: all velocities cleared");

    // Per-layer update clears only the target layer's velocity.
    f.pages[0].velocity.ptr[0] = 0.5f;
    f.pages[1].velocity.ptr[0] = 0.5f;

    float one[8];
    for (int i = 0; i < n1; ++i) {
        one[i] = -0.25f * (float)(i + 1);
    }

    CHECK(net.Set_Layer_Weights(&net, 1, one, n1), "hot: per-layer set");
    CHECK(memcmp(f.st[1].w, one, sizeof(float) * (size_t)n1) == 0, "hot: per-layer weights set");
    CHECK(f.pages[0].velocity.ptr[0] == 0.5f, "hot: other layer velocity preserved");
    CHECK(f.pages[1].velocity.ptr[0] == 0.0f, "hot: target layer velocity cleared");

    // Invalid arguments and non-finite source are rejected without writes.
    memcpy(snap, f.st[0].w, sizeof(float) * (size_t)n0);
    memcpy(snap + n0, f.st[1].w, sizeof(float) * (size_t)n1);

    CHECK(!net.Set_Weights(&net, NULL, total), "hot: NULL source rejected");
    CHECK(!net.Set_Weights(&net, src, total - 1), "hot: wrong count rejected");
    CHECK(!net.Get_Weights(&net, NULL, total), "hot: NULL destination rejected");
    CHECK(!net.Get_Weights(&net, dst, total - 1), "hot: get wrong count rejected");
    CHECK(!net.Get_Layer_Weights(&net, -1, dst, n0), "hot: negative layer index rejected");
    CHECK(!net.Get_Layer_Weights(&net, L, dst, n0), "hot: high layer index rejected");
    CHECK(!net.Set_Layer_Weights(&net, L, src, n0), "hot: set high layer index rejected");

    src[total - 1] = NAN;
    CHECK(!net.Set_Weights(&net, src, total), "hot: non-finite source rejected");
    CHECK(memcmp(f.st[0].w, snap, sizeof(float) * (size_t)n0) == 0, "hot: layer 0 unchanged on failure");
    CHECK(memcmp(f.st[1].w, snap + n0, sizeof(float) * (size_t)n1) == 0, "hot: layer 1 unchanged on failure");
    src[total - 1] = 0.125f * (float)total;

    // Updates are rejected mid-sample; reads still work.
    CHECK(net.Set_Weights(&net, src, total), "hot: restore weights before forward");
    memcpy(snap, f.st[0].w, sizeof(float) * (size_t)n0);
    memcpy(snap + n0, f.st[1].w, sizeof(float) * (size_t)n1);

    net.Step_Forward(&net);

    CHECK(!net.Set_Weights(&net, src, total), "hot: network set rejected mid-sample");
    CHECK(!net.Set_Layer_Weights(&net, 0, src, n0), "hot: per-layer set rejected mid-sample");
    CHECK(net.Get_Weights(&net, dst, total), "hot: network get allowed mid-sample");

    CHECK(memcmp(f.st[0].w, snap, sizeof(float) * (size_t)n0) == 0, "hot: layer 0 unchanged mid-sample");
    CHECK(memcmp(f.st[1].w, snap + n0, sizeof(float) * (size_t)n1) == 0, "hot: layer 1 unchanged mid-sample");
    CHECK(memcmp(dst, snap, sizeof(float) * (size_t)total) == 0, "hot: mid-sample get returns current weights");

    net.Destroy(&net);
    fixture_free(&f);
}

static void test_layer_get_set_weights(void) {
    Storage   s;
    g_page_t  page;
    g_layer_t layer;
    int       fan_in  = 3;
    int       fan_out = 4;

    storage_alloc(&s, fan_in, fan_out, 1);
    page_fill(&page, &s, 0, fan_in, fan_out, TANH, 1, 0.01f);

    g_layer_vtable(&layer);
    layer_configure(&layer, &page, &s);
    CHECK(layer.Create(&layer, &page, 0), "layer hot: create");

    const int count = fan_out * (fan_in + 1);
    float    *src   = alloc_f(count);
    float    *dst   = alloc_f(count);
    float    *snap  = alloc_f(count);

    for (int i = 0; i < count; ++i) {
        src[i] = 0.25f * (float)(i + 1);
    }

    CHECK(layer.Set_Weights(&layer, src, count), "layer hot: set");
    CHECK(memcmp(s.w, src, sizeof(float) * (size_t)count) == 0, "layer hot: weights set");

    CHECK(layer.Get_Weights(&layer, dst, count), "layer hot: get");
    CHECK(memcmp(dst, src, sizeof(float) * (size_t)count) == 0, "layer hot: get round trip");

    // velocity cleared
    page.velocity.ptr[0] = 0.5f;
    CHECK(layer.Set_Weights(&layer, src, count), "layer hot: set clears velocity");
    CHECK(page.velocity.ptr[0] == 0.0f, "layer hot: velocity cleared");

    // Save original weights for later failure test
    memcpy(snap, s.w, sizeof(float) * (size_t)count);

    // invalid arguments
    CHECK(!layer.Set_Weights(&layer, NULL, count), "layer hot: NULL src rejected");
    CHECK(!layer.Set_Weights(&layer, src, count - 1), "layer hot: wrong count rejected");
    CHECK(!layer.Get_Weights(&layer, NULL, count), "layer hot: NULL dst rejected");
    CHECK(!layer.Get_Weights(&layer, dst, count - 1), "layer hot: get wrong count rejected");

    src[count - 1] = NAN;
    CHECK(!layer.Set_Weights(&layer, src, count), "layer hot: non-finite rejected");
    CHECK(memcmp(s.w, snap, sizeof(float) * (size_t)count) == 0, "layer hot: weights unchanged on failure");

    free(src);
    free(dst);
    free(snap);

    layer.Destroy(&layer);
    storage_free(&s);
}

// -----------------------------------------------------------------------------
// SECTION: Edge Cases / Robustness
// -----------------------------------------------------------------------------

static void test_velocity_mismatch(void) {
    Storage   s;
    g_page_t  page;
    g_layer_t layer;
    int       fan_in  = 2;
    int       fan_out = 3;
    int       wlen    = fan_out * (fan_in + 1);

    storage_alloc(&s, fan_in, fan_out, 1);
    page_fill(&page, &s, 0, fan_in, fan_out, TANH, 1, 0.01f);

    g_layer_vtable(&layer);
    layer_configure(&layer, &page, &s);

    // Velocity shape mismatch: Create must reject before linking.
    page.velocity.row = fan_out;
    page.velocity.col = fan_in; // missing bias column
    CHECK(!layer.Create(&layer, &page, 0), "vel_mismatch: Create rejects bad velocity shape");
    CHECK(page.af_call == NULL, "vel_mismatch: no stale af_call after rejection");

    // momentum > 0 with NULL velocity: Create must reject.
    page.velocity.ptr = NULL;
    page.velocity.row = 0;
    page.velocity.col = 0;
    page.momentum     = 0.9f;
    CHECK(!layer.Create(&layer, &page, 0), "vel_mismatch: Create rejects momentum>0 without velocity");

    // momentum 0 with NULL velocity: accepted (plain SGD path).
    page.momentum = 0.0f;
    CHECK(layer.Create(&layer, &page, 0), "vel_mismatch: Create accepts plain SGD");
    CHECK(page.velocity.ptr == NULL, "vel_mismatch: NULL velocity stays NULL");

    // A present velocity is zeroed by Create (re-Create requires Destroy first).
    layer.Destroy(&layer);
    layer_configure(&layer, &page, &s);
    page.velocity.ptr = s.velocity;
    page.velocity.row = fan_out;
    page.velocity.col = fan_in + 1;
    page.momentum     = 0.0f;
    for (int i = 0; i < wlen; ++i) {
        s.velocity[i] = 0.5f;
    }
    CHECK(layer.Create(&layer, &page, 0), "vel_mismatch: recreate with velocity");
    int nonzero = 0;
    for (int i = 0; i < wlen; ++i) {
        if (s.velocity[i] != 0.0f) {
            nonzero = 1;
        }
    }
    CHECK(!nonzero, "vel_mismatch: Create zeroes caller velocity");

    // Destroy/re-create with NULL velocity for the plain SGD path.
    layer.Destroy(&layer);
    layer_configure(&layer, &page, &s);
    page.velocity.ptr = NULL;
    page.velocity.row = 0;
    page.velocity.col = 0;
    page.momentum     = 0.0f;
    CHECK(layer.Create(&layer, &page, 0), "vel_mismatch: recreate plain SGD");

    layer.Destroy(&layer);
    storage_free(&s);
}

static void test_offset_alias_validation(void) {
    // Layer: velocity starting one float into w (same shape) must be rejected.
    {
        Storage   s;
        g_page_t  page;
        g_layer_t layer;

        storage_alloc(&s, 2, 2, 1);
        page_fill(&page, &s, 0, 2, 2, TANH, 1, 0.01f);
        page.velocity.ptr = s.w + 1; // offset-overlapping w, not pointer-equal

        g_layer_vtable(&layer);
        layer_configure(&layer, &page, &s);
        CHECK(layer.Create(&layer, &page, 0) == false, "offset_alias: velocity offset-in-w rejected");
        CHECK(page.af_call == NULL, "offset_alias: no stale af_call after rejection");
        layer.Destroy(&layer);
        storage_free(&s);
    }

    // MLP: two pages sharing an offset-overlapping velocity buffer.
    {
        const int               dims[] = {2, 3, 2};
        const g_act_func_type_t acts[] = {TANH, SIGMOID};
        Fixture                 f;
        g_mlp_t                 net;

        CHECK(fixture_build(&f, dims, 2, acts, NULL, 0.01f) == 1, "offset_alias: fixture");
        f.pages[1].velocity.ptr = f.pages[0].velocity.ptr + 1;
        fixture_attach(&f, &net);
        CHECK(net.Check(&net, &f.wrap) == false, "offset_alias: shared offset velocity rejected by Check");
        CHECK(net.Create(&net, &f.wrap) == false, "offset_alias: shared offset velocity rejected by Create");
        fixture_free(&f);
    }
}

static void test_nan_inf_propagation(void) {
    const int               dims[] = {2, 2, 1};
    const g_act_func_type_t acts[] = {LINEAR, LINEAR}; // Linear output so Inf propagates
    Fixture                 f;
    g_mlp_t                 net;
    const float             target[] = {0.5f};

    CHECK(fixture_build(&f, dims, 2, acts, NULL, 0.01f), "nan_inf: fixture");
    fixture_attach(&f, &net);
    CHECK(net.Create(&net, &f.wrap), "nan_inf: create");
    net.Init_Weights_Seeded(&net, 0.0f, 5u);

    f_vector_t tgt      = {(float *)target, 1};
    f.pages[0].x.ptr[0] = 0.5f;
    f.pages[0].x.ptr[1] = -0.5f;

    // Inject NaN into weight
    f.st[0].w[0] = NAN;
    net.Step_Forward(&net);
    CHECK(!isfinite(f.pages[1].y.ptr[0]), "nan_inf: NaN propagates to output");

    // Restore, inject Inf in output layer bias (directly adds to output)
    net.Init_Weights_Seeded(&net, 0.0f, 5u);
    // f.pages[1] is output layer with 1 neuron, 2 inputs + bias = 3 weights
    // bias is at index 2 (last column)
    f.st[1].w[2] = INFINITY;
    net.Step_Forward(&net);
    CHECK(!isfinite(f.pages[1].y.ptr[0]), "nan_inf: Inf propagates to output");

    // Restore, normal operation still works
    net.Init_Weights_Seeded(&net, 0.0f, 5u);
    net.Step_Forward(&net);
    net.Step_Errors(&net, &tgt);
    net.Step_Adjust(&net);
    net.Step_Backward(&net);
    CHECK(isfinite(f.pages[0].lr), "nan_inf: lr stays finite after normal step");

    net.Destroy(&net);
    fixture_free(&f);
}

static void test_minimal_network(void) {
    const int               dims[] = {2, 1, 1};
    const g_act_func_type_t acts[] = {TANH, SIGMOID};
    const float             in[]   = {0.5f, -0.5f};
    const float             tg[]   = {0.8f};

    Fixture f;
    g_mlp_t net;

    CHECK(fixture_build(&f, dims, 2, acts, NULL, 0.01f), "minimal: fixture");
    fixture_attach(&f, &net);
    CHECK(net.Create(&net, &f.wrap), "minimal: create");
    net.Init_Weights_Seeded(&net, 0.0f, 7u);

    f_vector_t tgt = {(float *)tg, 1};
    memcpy(f.pages[0].x.ptr, in, sizeof(in));

    net.Step_Forward(&net);
    CHECK(f.pages[1].y.len == 1, "minimal: output size 1");
    net.Step_Errors(&net, &tgt);
    net.Step_Adjust(&net);
    net.Step_Backward(&net);
    CHECK(fabsf(f.pages[1].y.ptr[0] - tg[0]) < 1.0f, "minimal: output bounded");

    net.Destroy(&net);
    fixture_free(&f);
}

static void test_out_of_order_steps(void) {
    const int               dims[]   = {2, 3, 2};
    const g_act_func_type_t acts[]   = {TANH, SIGMOID};
    const float             inputs[] = {0.5f, -0.25f};
    const float             target[] = {0.8f, 0.1f};
    Fixture                 f;
    g_mlp_t                 net;
    float                   before[64];

    CHECK(fixture_build(&f, dims, 2, acts, NULL, 0.01f), "order2: fixture");
    fixture_attach(&f, &net);
    CHECK(net.Create(&net, &f.wrap), "order2: create");
    net.Init_Weights_Seeded(&net, 0.0f, 11u);
    memcpy(f.pages[0].x.ptr, inputs, sizeof(inputs));

    const int n0 = f.pages[0].w.row * f.pages[0].w.col;
    const int n1 = f.pages[1].w.row * f.pages[1].w.col;

    memcpy(before, f.st[0].w, sizeof(float) * (size_t)n0);
    memcpy(before + n0, f.st[1].w, sizeof(float) * (size_t)n1);

    f_vector_t tgt = {(float *)target, 2};

    // Errors without Forward must not seed or update anything.
    net.Step_Errors(&net, &tgt);
    CHECK(!net._err_done, "order2: Errors before Forward is a no-op");

    net.Step_Adjust(&net);
    CHECK(!net._adj_done, "order2: Adjust before Errors is a no-op");

    net.Step_Backward(&net);
    CHECK(memcmp(before, f.st[0].w, sizeof(float) * (size_t)n0) == 0, "order2: layer 0 unchanged");
    CHECK(memcmp(before + n0, f.st[1].w, sizeof(float) * (size_t)n1) == 0, "order2: layer 1 unchanged");
    CHECK(!net._fwd_done && !net._err_done && !net._adj_done, "order2: network flags clear");

    // Backward without Errors/Adjust is a no-op.
    net.Step_Forward(&net);
    net.Step_Backward(&net);
    CHECK(memcmp(before, f.st[0].w, sizeof(float) * (size_t)n0) == 0, "order2: no update without Errors");

    // A full cycle works and clears the network flags.
    net.Step_Errors(&net, &tgt);
    net.Step_Adjust(&net);
    net.Step_Backward(&net);
    CHECK(!net._fwd_done && !net._err_done && !net._adj_done, "order2: flags cleared after full cycle");
    CHECK(memcmp(before, f.st[0].w, sizeof(float) * (size_t)n0) != 0, "order2: full cycle updates weights");

    net.Destroy(&net);
    fixture_free(&f);
}

static void test_momentum_validation(void) {
    const int               dims[] = {2, 3};
    const g_act_func_type_t acts[] = {TANH};
    Fixture                 f;

    CHECK(fixture_build(&f, dims, 1, acts, NULL, 0.01f), "momentum: fixture");

    f.pages[0].momentum = 0.0f;
    CHECK(f.layers[0].Check(&f.layers[0], &f.pages[0], 0), "momentum: 0 accepted with velocity");

    f.pages[0].momentum = 0.9f;
    CHECK(f.layers[0].Check(&f.layers[0], &f.pages[0], 0), "momentum: 0.9 accepted with velocity");

    // momentum > 0 requires a caller-owned velocity buffer
    f.pages[0].velocity.ptr = NULL;
    f.pages[0].velocity.row = 0;
    f.pages[0].velocity.col = 0;
    CHECK(!f.layers[0].Check(&f.layers[0], &f.pages[0], 0), "momentum: 0.9 without velocity rejected");

    // momentum 0 allows NULL velocity (plain SGD path)
    f.pages[0].momentum = 0.0f;
    CHECK(f.layers[0].Check(&f.layers[0], &f.pages[0], 0), "momentum: 0 without velocity accepted");

    // restore velocity for the remaining invalid-momentum cases
    f.pages[0].velocity.ptr = f.st[0].velocity;
    f.pages[0].velocity.row = 3;
    f.pages[0].velocity.col = 3;

    f.pages[0].momentum = -0.1f;
    CHECK(!f.layers[0].Check(&f.layers[0], &f.pages[0], 0), "momentum: negative rejected");

    f.pages[0].momentum = 1.0f;
    CHECK(!f.layers[0].Check(&f.layers[0], &f.pages[0], 0), "momentum: 1.0 rejected");

    f.pages[0].momentum = NAN;
    CHECK(!f.layers[0].Check(&f.layers[0], &f.pages[0], 0), "momentum: NaN rejected");

    fixture_free(&f);
}

static void test_softmax_args_len_preserved(void) {
    const int               dims[]    = {2, 3};
    const g_act_func_type_t acts[]    = {SOFTMAX};
    int                     af_lens[] = {4};
    Fixture                 f;
    g_layer_t               layer;

    CHECK(fixture_build(&f, dims, 1, acts, af_lens, 0.01f), "softmax len: fixture");
    g_layer_vtable(&layer);
    fixture_layer_configure(&layer, &f, 0);
    CHECK(layer.Create(&layer, &f.pages[0], 0), "softmax len: create");

    f.pages[0].x.ptr[0] = 0.5f;
    f.pages[0].x.ptr[1] = -0.5f;
    layer.Step_Forward(&layer);

    CHECK(f.pages[0].af_args.len == 4, "softmax len: caller length preserved by forward");

    layer.Destroy(&layer);
    fixture_free(&f);
}

// -----------------------------------------------------------------------------
// Main
// -----------------------------------------------------------------------------
int main(void) {
    // RNG / Reproducibility
    test_rng();
    test_seeded_init_reproducibility();

    // Validation / Safety
    test_partial_layer_create();
    test_partial_network_create();
    test_softmax_args_validation();
    test_page_validation();
    test_neuron_standalone_check();
    test_matrix_corruption_guard();
    test_af_args_length_validation();
    test_pages_check_alias();
    test_momentum_validation();
    test_softmax_args_len_preserved();

    // Activation Functions
    test_softplus_extremes();
    test_gelu_hard_swish();
    test_init_rows_differ();
    test_activation_extremes();
    test_activation_batch_parity();
    test_activation_custom_fallback();

    // Training Flow / Step Order
    test_step_order();
    test_recreate_network();
    test_multiple_forward_no_backward();
    test_skip_step_adjust();
    test_out_of_order_steps();

    // Loss Functions
    test_cross_entropy_seed();
    test_cross_entropy_mismatch();
    test_cross_entropy_gradient();
    test_target_out_of_range();

    // Gradient Correctness
    test_gradient_checks();
    test_prelu_beta_learning();
    test_deep_network_gradients();
    test_large_network();
    test_softmax_hidden_gradient();
    test_chained_softmax();

    // Momentum / Learning Rate Scheduling
    test_momentum_update();
    test_plain_sgd_equivalence();
    test_lr_decay();
    test_lr_no_base_preserves_lr();
    test_extreme_learning_rates();

    // Hot Weight Updates
    test_hot_weight_update();
    test_layer_get_set_weights();

    // Edge Cases / Robustness
    test_velocity_mismatch();
    test_offset_alias_validation();
    test_nan_inf_propagation();
    test_minimal_network();

    printf("\n%d checks, %d failures\n", g_checks, g_failures);

    return g_failures ? 1 : 0;
}

// -----------------------------------------------------------------------------
// End of File
