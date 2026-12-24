/**
 * @file no_alloc_check.c
 *
 * @brief Contract check: src/ must never allocate or free memory.
 *
 * @details Every buffer (pages, layers, neurons, velocity, stages) is
 *          caller-owned static storage here. The link uses
 *          --wrap=malloc/calloc/realloc/free, so any library call to those
 *          symbols traps instead of silently allocating.
 *
 * @date December, 2026
 * @author Gino Francesco Bogo
 * @copyright Copyright (c) 2026 Gino Francesco Bogo. MIT License.
 * @version 1.0.0
 */

#include <stddef.h> // NULL
#include <stdint.h> // uint32_t
#include <stdio.h>  // printf

#include "g_cnn.h"
#include "g_conv.h"
#include "g_elman.h"
#include "g_layer.h"
#include "g_mlp.h"
#include "g_pool.h"
#include "g_rnn.h"

// -----------------------------------------------------------------------------
// Allocation traps (must not be called by src/)
// -----------------------------------------------------------------------------

void *__wrap_malloc(size_t size) {
    (void)size;
    __builtin_trap();
}

void *__wrap_calloc(size_t count, size_t size) {
    (void)count;
    (void)size;
    __builtin_trap();
}

void *__wrap_realloc(void *ptr, size_t size) {
    (void)ptr;
    (void)size;
    __builtin_trap();
}

void __wrap_free(void *ptr) {
    (void)ptr;
    __builtin_trap();
}

// -----------------------------------------------------------------------------
// Static MLP resources: 2 -> 3 -> 2, momentum 0.9 (velocity path)
// -----------------------------------------------------------------------------

static float mlp_x0[2]    = {0.0f};
static float mlp_w0[3][3] = {{0.0f}};
static float mlp_z0[3]    = {0.0f};
static float mlp_y0[3]    = {0.0f};
static float mlp_dydz0[3] = {0.0f};
static float mlp_dedy0[3] = {0.0f};
static float mlp_v0[3][3] = {{0.0f}};

static float mlp_w1[2][4] = {{0.0f}};
static float mlp_z1[2]    = {0.0f};
static float mlp_y1[2]    = {0.0f};
static float mlp_dydz1[2] = {0.0f};
static float mlp_dedy1[2] = {0.0f};
static float mlp_v1[2][4] = {{0.0f}};

static g_neuron_t  mlp_neurons0[3];
static g_neuron_t  mlp_neurons1[2];
static g_layer_t   mlp_layers[2];
static g_neurons_t mlp_neuron_desc[2];
static g_page_t    mlp_pages[2];
static g_pages_t   mlp_pages_wrap;
static g_mlp_t     mlp_net;

// -----------------------------------------------------------------------------
// Static standalone layer resources: 2 -> 3, momentum 0.9
// -----------------------------------------------------------------------------

static float      layer_x[2]    = {0.0f};
static float      layer_w[3][3] = {{0.0f}};
static float      layer_z[3]    = {0.0f};
static float      layer_y[3]    = {0.0f};
static float      layer_dydz[3] = {0.0f};
static float      layer_dedy[3] = {0.0f};
static float      layer_v[3][3] = {{0.0f}};
static g_neuron_t layer_neurons[3];
static g_layer_t  layer_obj;
static g_page_t   layer_page;

// -----------------------------------------------------------------------------
// Static CNN resources: conv 1x4x4 -> 2x4x4, pool -> 2x2x2,
// dense 8 -> 3 -> 2, momentum 0.9 (velocity path)
// -----------------------------------------------------------------------------

static float cnn_input[16]     = {0.0f};
static float cnn_conv_w[2]     = {0.0f};
static float cnn_conv_b[2]     = {0.0f};
static float cnn_conv_z[32]    = {0.0f};
static float cnn_conv_y[32]    = {0.0f};
static float cnn_conv_dydz[32] = {0.0f};
static float cnn_grad[32]      = {0.0f};
static float cnn_pool_y[8]     = {0.0f};
static float cnn_pool_dedy[8]  = {0.0f};
static int   cnn_argmax[8]     = {0};

static float cnn_p0_w[27]     = {0.0f};
static float cnn_p0_z[3]      = {0.0f};
static float cnn_p0_y[3]      = {0.0f};
static float cnn_p0_dydz[3]   = {0.0f};
static float cnn_p0_dedy[3]   = {0.0f};
static float cnn_p0_af[1]     = {0.0f};
static float cnn_p1_w[8]      = {0.0f};
static float cnn_p1_z[2]      = {0.0f};
static float cnn_p1_y[2]      = {0.0f};
static float cnn_p1_dydz[2]   = {0.0f};
static float cnn_p1_dedy[2]   = {0.0f};
static float cnn_p1_af[1]     = {0.0f};
static float cnn_dense_v0[27] = {0.0f};
static float cnn_dense_v1[8]  = {0.0f};

static g_neuron_t    cnn_dense_neurons0[3];
static g_neuron_t    cnn_dense_neurons1[2];
static g_layer_t     cnn_dense_layers[2];
static g_neurons_t   cnn_dense_desc[2];
static g_page_t      cnn_pages[2];
static g_pages_t     cnn_pages_wrap;
static g_cnn_stage_t cnn_stages[2];
static g_cnn_t       cnn_net;
static g_conv_t      cnn_conv;
static g_pool_t      cnn_pool;

static int run_mlp(void) {
    mlp_pages[0].l_id         = 0;
    mlp_pages[0].x.ptr        = mlp_x0;
    mlp_pages[0].x.len        = 2;
    mlp_pages[0].w.ptr        = &mlp_w0[0][0];
    mlp_pages[0].w.row        = 3;
    mlp_pages[0].w.col        = 3;
    mlp_pages[0].z.ptr        = mlp_z0;
    mlp_pages[0].z.len        = 3;
    mlp_pages[0].y.ptr        = mlp_y0;
    mlp_pages[0].y.len        = 3;
    mlp_pages[0].dy_dz.ptr    = mlp_dydz0;
    mlp_pages[0].dy_dz.len    = 3;
    mlp_pages[0].de_dy.ptr    = mlp_dedy0;
    mlp_pages[0].de_dy.len    = 3;
    mlp_pages[0].velocity.ptr = &mlp_v0[0][0];
    mlp_pages[0].velocity.row = 3;
    mlp_pages[0].velocity.col = 3;
    mlp_pages[0].lr           = 0.01f;
    mlp_pages[0].lr_base      = 0.01f;
    mlp_pages[0].mse          = 0.0f;
    mlp_pages[0].momentum     = 0.9f;
    mlp_pages[0].af_type      = TANH;
    mlp_pages[0].af_args.ptr  = NULL;
    mlp_pages[0].af_args.len  = 0;

    mlp_pages[1].l_id         = 1;
    mlp_pages[1].x.ptr        = mlp_y0;
    mlp_pages[1].x.len        = 3;
    mlp_pages[1].w.ptr        = &mlp_w1[0][0];
    mlp_pages[1].w.row        = 2;
    mlp_pages[1].w.col        = 4;
    mlp_pages[1].z.ptr        = mlp_z1;
    mlp_pages[1].z.len        = 2;
    mlp_pages[1].y.ptr        = mlp_y1;
    mlp_pages[1].y.len        = 2;
    mlp_pages[1].dy_dz.ptr    = mlp_dydz1;
    mlp_pages[1].dy_dz.len    = 2;
    mlp_pages[1].de_dy.ptr    = mlp_dedy1;
    mlp_pages[1].de_dy.len    = 2;
    mlp_pages[1].velocity.ptr = &mlp_v1[0][0];
    mlp_pages[1].velocity.row = 2;
    mlp_pages[1].velocity.col = 4;
    mlp_pages[1].lr           = 0.01f;
    mlp_pages[1].lr_base      = 0.01f;
    mlp_pages[1].mse          = 0.0f;
    mlp_pages[1].momentum     = 0.9f;
    mlp_pages[1].af_type      = SOFTMAX;
    mlp_pages[1].af_args.ptr  = NULL; // replaced with dedicated scratch below
    mlp_pages[1].af_args.len  = 2;

    // SOFTMAX scratch must not alias x/y/w; use dedicated static buffers.
    static float mlp_af0[1]  = {0.0f};
    static float mlp_af1[2]  = {0.0f};
    mlp_pages[0].af_args.ptr = mlp_af0;
    mlp_pages[1].af_args.ptr = mlp_af1;

    mlp_neuron_desc[0].ptr = mlp_neurons0;
    mlp_neuron_desc[0].len = 3;
    mlp_neuron_desc[1].ptr = mlp_neurons1;
    mlp_neuron_desc[1].len = 2;

    mlp_pages_wrap.ptr = mlp_pages;
    mlp_pages_wrap.len = 2;

    g_mlp_vtable(&mlp_net);
    mlp_net.resources.layers     = mlp_layers;
    mlp_net.resources.neurons    = mlp_neuron_desc;
    mlp_net.resources.layers_len = 2;

    if (!mlp_net.Create(&mlp_net, &mlp_pages_wrap)) {
        return 0;
    }

    mlp_net.Step_Forward(&mlp_net);

    static float target[2] = {1.0f, 0.0f};
    f_vector_t   tgt       = {target, 2};
    mlp_net.Step_Errors(&mlp_net, &tgt);
    mlp_net.Step_Adjust(&mlp_net);
    mlp_net.Step_Backward(&mlp_net);

    mlp_net.Destroy(&mlp_net);
    return 1;
}

static int run_layer(void) {
    layer_page.l_id          = 0;
    layer_page.x.ptr         = layer_x;
    layer_page.x.len         = 2;
    layer_page.w.ptr         = &layer_w[0][0];
    layer_page.w.row         = 3;
    layer_page.w.col         = 3;
    layer_page.z.ptr         = layer_z;
    layer_page.z.len         = 3;
    layer_page.y.ptr         = layer_y;
    layer_page.y.len         = 3;
    layer_page.dy_dz.ptr     = layer_dydz;
    layer_page.dy_dz.len     = 3;
    layer_page.de_dy.ptr     = layer_dedy;
    layer_page.de_dy.len     = 3;
    layer_page.velocity.ptr  = &layer_v[0][0];
    layer_page.velocity.row  = 3;
    layer_page.velocity.col  = 3;
    layer_page.lr            = 0.01f;
    layer_page.lr_base       = 0.01f;
    layer_page.mse           = 0.0f;
    layer_page.momentum      = 0.9f;
    layer_page.af_type       = TANH;
    static float layer_af[1] = {0.0f};
    layer_page.af_args.ptr   = layer_af;
    layer_page.af_args.len   = 1;

    g_layer_vtable(&layer_obj);
    layer_obj.neurons.ptr = layer_neurons;
    layer_obj.neurons.len = 3;

    if (!layer_obj.Create(&layer_obj, &layer_page, 0)) {
        return 0;
    }

    layer_obj.Step_Forward(&layer_obj);
    layer_obj.Destroy(&layer_obj);
    return 1;
}

static int run_cnn(void) {
    g_conv_vtable(&cnn_conv);
    cnn_conv.l_id        = 0;
    cnn_conv.in_c        = 1;
    cnn_conv.in_h        = 4;
    cnn_conv.in_w        = 4;
    cnn_conv.out_c       = 2;
    cnn_conv.kh          = 1;
    cnn_conv.kw          = 1;
    cnn_conv.sh          = 1;
    cnn_conv.sw          = 1;
    cnn_conv.ph          = 0;
    cnn_conv.pw          = 0;
    cnn_conv.x           = (f_tensor_t){cnn_input, 1, 4, 4};
    cnn_conv.z           = (f_tensor_t){cnn_conv_z, 2, 4, 4};
    cnn_conv.y           = (f_tensor_t){cnn_conv_y, 2, 4, 4};
    cnn_conv.dy_dz       = (f_tensor_t){cnn_conv_dydz, 2, 4, 4};
    cnn_conv.de_dy       = (f_tensor_t){cnn_grad, 2, 4, 4};
    cnn_conv.de_dx       = (f_tensor_t){NULL, 0, 0, 0};
    cnn_conv.w           = (f_vector_t){cnn_conv_w, 2};
    cnn_conv.b           = (f_vector_t){cnn_conv_b, 2};
    cnn_conv.af_type     = GELU;
    cnn_conv.af_args.ptr = NULL;
    cnn_conv.af_args.len = 0;
    cnn_conv.lr          = 0.01f;
    cnn_conv.mse         = 0.0f;

    if (!cnn_conv.Create(&cnn_conv)) {
        return 0;
    }

    g_pool_vtable(&cnn_pool);
    cnn_pool.l_id   = 1;
    cnn_pool.in_c   = 2;
    cnn_pool.in_h   = 4;
    cnn_pool.in_w   = 4;
    cnn_pool.kh     = 2;
    cnn_pool.kw     = 2;
    cnn_pool.sh     = 2;
    cnn_pool.sw     = 2;
    cnn_pool.x      = (f_tensor_t){cnn_conv_y, 2, 4, 4};
    cnn_pool.y      = (f_tensor_t){cnn_pool_y, 2, 2, 2};
    cnn_pool.de_dy  = (f_tensor_t){cnn_pool_dedy, 2, 2, 2};
    cnn_pool.de_dx  = (f_tensor_t){cnn_grad, 2, 4, 4};
    cnn_pool.argmax = cnn_argmax;

    if (!cnn_pool.Create(&cnn_pool)) {
        return 0;
    }

    cnn_pages[0].l_id         = 0;
    cnn_pages[0].x.ptr        = cnn_pool_y;
    cnn_pages[0].x.len        = 8;
    cnn_pages[0].w.ptr        = cnn_p0_w;
    cnn_pages[0].w.row        = 3;
    cnn_pages[0].w.col        = 9;
    cnn_pages[0].z.ptr        = cnn_p0_z;
    cnn_pages[0].z.len        = 3;
    cnn_pages[0].y.ptr        = cnn_p0_y;
    cnn_pages[0].y.len        = 3;
    cnn_pages[0].dy_dz.ptr    = cnn_p0_dydz;
    cnn_pages[0].dy_dz.len    = 3;
    cnn_pages[0].de_dy.ptr    = cnn_p0_dedy;
    cnn_pages[0].de_dy.len    = 3;
    cnn_pages[0].velocity.ptr = cnn_dense_v0;
    cnn_pages[0].velocity.row = 3;
    cnn_pages[0].velocity.col = 9;
    cnn_pages[0].lr           = 0.01f;
    cnn_pages[0].lr_base      = 0.01f;
    cnn_pages[0].mse          = 0.0f;
    cnn_pages[0].momentum     = 0.9f;
    cnn_pages[0].af_type      = TANH;
    cnn_pages[0].af_args.ptr  = cnn_p0_af;
    cnn_pages[0].af_args.len  = 1;

    cnn_pages[1].l_id         = 1;
    cnn_pages[1].x.ptr        = cnn_p0_y;
    cnn_pages[1].x.len        = 3;
    cnn_pages[1].w.ptr        = cnn_p1_w;
    cnn_pages[1].w.row        = 2;
    cnn_pages[1].w.col        = 4;
    cnn_pages[1].z.ptr        = cnn_p1_z;
    cnn_pages[1].z.len        = 2;
    cnn_pages[1].y.ptr        = cnn_p1_y;
    cnn_pages[1].y.len        = 2;
    cnn_pages[1].dy_dz.ptr    = cnn_p1_dydz;
    cnn_pages[1].dy_dz.len    = 2;
    cnn_pages[1].de_dy.ptr    = cnn_p1_dedy;
    cnn_pages[1].de_dy.len    = 2;
    cnn_pages[1].velocity.ptr = cnn_dense_v1;
    cnn_pages[1].velocity.row = 2;
    cnn_pages[1].velocity.col = 4;
    cnn_pages[1].lr           = 0.01f;
    cnn_pages[1].lr_base      = 0.01f;
    cnn_pages[1].mse          = 0.0f;
    cnn_pages[1].momentum     = 0.9f;
    cnn_pages[1].af_type      = SIGMOID;
    cnn_pages[1].af_args.ptr  = cnn_p1_af;
    cnn_pages[1].af_args.len  = 1;

    cnn_dense_desc[0].ptr = cnn_dense_neurons0;
    cnn_dense_desc[0].len = 3;
    cnn_dense_desc[1].ptr = cnn_dense_neurons1;
    cnn_dense_desc[1].len = 2;

    cnn_stages[0].kind   = G_CNN_CONV;
    cnn_stages[0].u.conv = &cnn_conv;
    cnn_stages[1].kind   = G_CNN_POOL;
    cnn_stages[1].u.pool = &cnn_pool;

    cnn_pages_wrap.ptr = cnn_pages;
    cnn_pages_wrap.len = 2;

    g_cnn_vtable(&cnn_net);
    cnn_net.dense_resources.layers     = cnn_dense_layers;
    cnn_net.dense_resources.neurons    = cnn_dense_desc;
    cnn_net.dense_resources.layers_len = 2;

    if (!cnn_net.Create(&cnn_net, cnn_stages, 2, &cnn_pages_wrap)) {
        return 0;
    }

    cnn_net.Step_Forward(&cnn_net);

    static float target[2] = {1.0f, 0.0f};
    f_vector_t   tgt       = {target, 2};
    cnn_net.Step_Errors(&cnn_net, &tgt);
    cnn_net.Step_Adjust(&cnn_net);
    cnn_net.Step_Backward(&cnn_net);

    cnn_net.Destroy(&cnn_net);
    return 1;
}

// -----------------------------------------------------------------------------
// Static RNN resources: Elman layer 2 -> 2 -> 2 over 2 steps, plus an optional
// 2-page dense head 4 -> 3 -> 2, all with momentum 0.9 (velocity path)
// -----------------------------------------------------------------------------

enum {
    RNN_I  = 2,
    RNN_H  = 2,
    RNN_O  = 2,
    RNN_T  = 2,
    RNN_P0 = 3,
    RNN_P1 = 2,
    RNN_N  = RNN_T * RNN_O,
};

static float el_x[RNN_T * RNN_I]     = {0.25f, -0.5f, 0.75f, 0.1f};
static float el_a[RNN_T * RNN_H]     = {0.0f};
static float el_h[RNN_T * RNN_H]     = {0.0f};
static float el_dh_da[RNN_T * RNN_H] = {0.0f};
static float el_o[RNN_T * RNN_O]     = {0.0f};
static float el_y[RNN_T * RNN_O]     = {0.0f};
static float el_dy_do[RNN_T * RNN_O] = {0.0f};
static float el_de_dy[RNN_T * RNN_O] = {0.0f};
static float el_de_dx[RNN_T * RNN_I] = {0.0f};
static float el_h_init[RNN_H]        = {0.1f, -0.2f};
static float el_h_prev[RNN_H]        = {0.0f};
static float el_da[RNN_H]            = {0.0f};
static float el_dh[RNN_H]            = {0.0f};

static float el_w_ih[RNN_H * RNN_I]  = {0.0f};
static float el_b_h[RNN_H]           = {0.0f};
static float el_w_hh[RNN_H * RNN_H]  = {0.0f};
static float el_w_hy[RNN_O * RNN_H]  = {0.0f};
static float el_b_y[RNN_O]           = {0.0f};
static float el_gw_ih[RNN_H * RNN_I] = {0.0f};
static float el_gb_h[RNN_H]          = {0.0f};
static float el_gw_hh[RNN_H * RNN_H] = {0.0f};
static float el_gw_hy[RNN_O * RNN_H] = {0.0f};
static float el_gb_y[RNN_O]          = {0.0f};
static float el_vw_ih[RNN_H * RNN_I] = {0.0f};
static float el_vb_h[RNN_H]          = {0.0f};
static float el_vw_hh[RNN_H * RNN_H] = {0.0f};
static float el_vw_hy[RNN_O * RNN_H] = {0.0f};
static float el_vb_y[RNN_O]          = {0.0f};

static float rnn_target[RNN_T * RNN_O] = {1.0f, 0.0f, 0.0f, 1.0f};

static float dense_p0_w[RNN_P0 * (RNN_N + 1)] = {0.0f};
static float dense_p0_z[RNN_P0]               = {0.0f};
static float dense_p0_y[RNN_P0]               = {0.0f};
static float dense_p0_dydz[RNN_P0]            = {0.0f};
static float dense_p0_dedy[RNN_P0]            = {0.0f};
static float dense_p0_v[RNN_P0 * (RNN_N + 1)] = {0.0f};

static float dense_p1_w[RNN_P1 * (RNN_P0 + 1)] = {0.0f};
static float dense_p1_z[RNN_P1]                = {0.0f};
static float dense_p1_y[RNN_P1]                = {0.0f};
static float dense_p1_dydz[RNN_P1]             = {0.0f};
static float dense_p1_dedy[RNN_P1]             = {0.0f};
static float dense_p1_v[RNN_P1 * (RNN_P0 + 1)] = {0.0f};

static float dense_target[RNN_P1] = {1.0f, 0.0f};

static g_neuron_t  dense_neurons0[RNN_P0];
static g_neuron_t  dense_neurons1[RNN_P1];
static g_layer_t   dense_layers[2];
static g_neurons_t dense_desc[2];
static g_page_t    dense_pages[2];
static g_pages_t   dense_wrap;

static g_elman_t el_layer;
static g_rnn_t   rnn_net;

static int run_rnn(void) {
    // --- Primitive layer setup (caller-owned static buffers) ---
    g_elman_vtable(&el_layer);

    el_layer.in_size     = RNN_I;
    el_layer.hidden_size = RNN_H;
    el_layer.out_size    = RNN_O;
    el_layer.seq_len     = RNN_T;
    el_layer.active_len  = RNN_T;

    el_layer.act_h_type     = TANH;
    el_layer.act_y_type     = LINEAR;
    el_layer.act_h_args.ptr = NULL;
    el_layer.act_h_args.len = 0;
    el_layer.act_y_args.ptr = NULL;
    el_layer.act_y_args.len = 0;

    el_layer.lr            = 0.01f;
    el_layer.lr_base       = 0.0f;
    el_layer.lr_decay      = 1.0f;
    el_layer.lr_multiplier = 1.0f;
    el_layer.momentum      = 0.9f;
    el_layer.mse           = 0.0f;

    el_layer.W_ih = (f_matrix_t){el_w_ih, RNN_H, RNN_I};
    el_layer.b_h  = (f_vector_t){el_b_h, RNN_H};
    el_layer.W_hh = (f_matrix_t){el_w_hh, RNN_H, RNN_H};
    el_layer.W_hy = (f_matrix_t){el_w_hy, RNN_O, RNN_H};
    el_layer.b_y  = (f_vector_t){el_b_y, RNN_O};

    el_layer.gW_ih = (f_matrix_t){el_gw_ih, RNN_H, RNN_I};
    el_layer.gb_h  = (f_vector_t){el_gb_h, RNN_H};
    el_layer.gW_hh = (f_matrix_t){el_gw_hh, RNN_H, RNN_H};
    el_layer.gW_hy = (f_matrix_t){el_gw_hy, RNN_O, RNN_H};
    el_layer.gb_y  = (f_vector_t){el_gb_y, RNN_O};

    el_layer.vW_ih = (f_matrix_t){el_vw_ih, RNN_H, RNN_I};
    el_layer.vb_h  = (f_vector_t){el_vb_h, RNN_H};
    el_layer.vW_hh = (f_matrix_t){el_vw_hh, RNN_H, RNN_H};
    el_layer.vW_hy = (f_matrix_t){el_vw_hy, RNN_O, RNN_H};
    el_layer.vb_y  = (f_vector_t){el_vb_y, RNN_O};

    el_layer.h_init = (f_vector_t){el_h_init, RNN_H};
    el_layer.h_prev = (f_vector_t){el_h_prev, RNN_H};

    el_layer.x     = (f_vector_t){el_x, RNN_T * RNN_I};
    el_layer.a     = (f_vector_t){el_a, RNN_T * RNN_H};
    el_layer.h     = (f_vector_t){el_h, RNN_T * RNN_H};
    el_layer.dh_da = (f_vector_t){el_dh_da, RNN_T * RNN_H};
    el_layer.o     = (f_vector_t){el_o, RNN_T * RNN_O};
    el_layer.y     = (f_vector_t){el_y, RNN_T * RNN_O};
    el_layer.dy_do = (f_vector_t){el_dy_do, RNN_T * RNN_O};
    el_layer.de_dy = (f_vector_t){el_de_dy, RNN_T * RNN_O};
    el_layer.de_dx = (f_vector_t){el_de_dx, RNN_T * RNN_I};

    el_layer.da = (f_vector_t){el_da, RNN_H};
    el_layer.dh = (f_vector_t){el_dh, RNN_H};

    if (!el_layer.Create(&el_layer)) {
        return 0;
    }

    // --- Standalone layer smoke (manual upstream de_dy) ---
    el_layer.Init_Weights_Seeded(&el_layer, 0.0f, 2026u);

    for (int i = 0; i < RNN_T * RNN_O; ++i) {
        el_de_dy[i] = ((i % 2) == 0) ? 0.5f : -0.5f;
    }

    el_layer.Step_Forward(&el_layer);
    el_layer.Step_Errors(&el_layer);
    el_layer.Step_Adjust(&el_layer);
    el_layer.Step_Backward(&el_layer);

    // --- Composite smoke, RNN-only mode ---
    f_vector_t rnn_tgt = {rnn_target, RNN_T * RNN_O};

    g_rnn_vtable(&rnn_net);
    rnn_net.active_len = RNN_T;
    rnn_net.loss_type  = LOSS_MSE;

    if (!rnn_net.Create(&rnn_net, &el_layer, 1, NULL)) {
        return 0;
    }

    rnn_net.Init_Weights_Seeded(&rnn_net, 0.0f, 2026u);
    rnn_net.Step_Forward(&rnn_net);
    rnn_net.Step_Errors(&rnn_net, &rnn_tgt);
    rnn_net.Step_Adjust(&rnn_net);
    rnn_net.Step_Backward(&rnn_net);
    rnn_net.Destroy(&rnn_net);

    // --- Composite smoke, dense-head mode ---
    dense_pages[0].l_id        = 0;
    dense_pages[0].x           = (f_vector_t){el_y, RNN_N};
    dense_pages[0].w           = (f_matrix_t){dense_p0_w, RNN_P0, RNN_N + 1};
    dense_pages[0].z           = (f_vector_t){dense_p0_z, RNN_P0};
    dense_pages[0].y           = (f_vector_t){dense_p0_y, RNN_P0};
    dense_pages[0].dy_dz       = (f_vector_t){dense_p0_dydz, RNN_P0};
    dense_pages[0].de_dy       = (f_vector_t){dense_p0_dedy, RNN_P0};
    dense_pages[0].velocity    = (f_matrix_t){dense_p0_v, RNN_P0, RNN_N + 1};
    dense_pages[0].lr          = 0.01f;
    dense_pages[0].lr_base     = 0.01f;
    dense_pages[0].mse         = 0.0f;
    dense_pages[0].momentum    = 0.9f;
    dense_pages[0].af_type     = TANH;
    dense_pages[0].af_args.ptr = NULL;
    dense_pages[0].af_args.len = 0;

    dense_pages[1].l_id        = 1;
    dense_pages[1].x           = (f_vector_t){dense_p0_y, RNN_P0};
    dense_pages[1].w           = (f_matrix_t){dense_p1_w, RNN_P1, RNN_P0 + 1};
    dense_pages[1].z           = (f_vector_t){dense_p1_z, RNN_P1};
    dense_pages[1].y           = (f_vector_t){dense_p1_y, RNN_P1};
    dense_pages[1].dy_dz       = (f_vector_t){dense_p1_dydz, RNN_P1};
    dense_pages[1].de_dy       = (f_vector_t){dense_p1_dedy, RNN_P1};
    dense_pages[1].velocity    = (f_matrix_t){dense_p1_v, RNN_P1, RNN_P0 + 1};
    dense_pages[1].lr          = 0.01f;
    dense_pages[1].lr_base     = 0.01f;
    dense_pages[1].mse         = 0.0f;
    dense_pages[1].momentum    = 0.9f;
    dense_pages[1].af_type     = LINEAR;
    dense_pages[1].af_args.ptr = NULL;
    dense_pages[1].af_args.len = 0;

    dense_desc[0].ptr = dense_neurons0;
    dense_desc[0].len = RNN_P0;
    dense_desc[1].ptr = dense_neurons1;
    dense_desc[1].len = RNN_P1;

    dense_wrap.ptr = dense_pages;
    dense_wrap.len = 2;

    g_rnn_vtable(&rnn_net);
    rnn_net.active_len                 = RNN_T;
    rnn_net.loss_type                  = LOSS_MSE;
    rnn_net.dense_resources.layers     = dense_layers;
    rnn_net.dense_resources.neurons    = dense_desc;
    rnn_net.dense_resources.layers_len = 2;

    if (!rnn_net.Create(&rnn_net, &el_layer, 1, &dense_wrap)) {
        return 0;
    }

    f_vector_t dense_tgt = {dense_target, RNN_P1};

    rnn_net.Init_Weights_Seeded(&rnn_net, 0.0f, 2026u);
    rnn_net.Step_Forward(&rnn_net);
    rnn_net.Step_Errors(&rnn_net, &dense_tgt);
    rnn_net.Step_Adjust(&rnn_net);
    rnn_net.Step_Backward(&rnn_net);
    rnn_net.Destroy(&rnn_net);

    el_layer.Destroy(&el_layer);
    return 1;
}

int main(void) {
    int checks   = 0;
    int failures = 0;

    ++checks;
    if (!run_mlp()) {
        ++failures;
        printf("FAIL [%s:%d] mlp\n", __FILE__, __LINE__);
    }
    ++checks;
    if (!run_layer()) {
        ++failures;
        printf("FAIL [%s:%d] layer\n", __FILE__, __LINE__);
    }
    ++checks;
    if (!run_cnn()) {
        ++failures;
        printf("FAIL [%s:%d] cnn\n", __FILE__, __LINE__);
    }
    ++checks;
    if (!run_rnn()) {
        ++failures;
        printf("FAIL [%s:%d] rnn\n", __FILE__, __LINE__);
    }

    printf("%d checks, %d failures\n", checks, failures);

    return failures ? 1 : 0;
}

// -----------------------------------------------------------------------------
// End of File
