/**
 * @file g_cnn.h
 *
 * @brief Hybrid CNN network: convolution/pooling stages feeding a dense g_mlp
 *        classification head.
 *
 * @date December, 2026
 * @author Gino Francesco Bogo
 * @copyright Copyright (c) 2026 Gino Francesco Bogo. MIT License.
 * @version 1.0.0
 */

#ifndef G_CNN_H
#define G_CNN_H

#include <stdbool.h> // bool
#include <stdint.h>  // uint32_t

#include "g_conv.h" // g_conv_t
#include "g_mlp.h"  // g_mlp_t
#include "g_pool.h" // g_pool_t

/**
 * @par Contract
 * - Lifecycle: call g_cnn_vtable() once before Create/Destroy (or again after
 *   Destroy). Stage objects are caller-owned and must be created (safe) before
 *   g_cnn.Create().
 *
 * - Dense head: ordinary g_mlp_t over @p pages (>= 2 chained). First dense page
 *   x must alias the last stage flat y (same pointer, same element count c*h*w).
 *   Layers/neurons/velocity are caller-owned via dense_resources (see
 *   g_mlp_resources_t); configure dense_resources after g_cnn_vtable() and before
 *   Create(). CNN never allocates/frees them.
 *
 * - Forward chain (zero-copy): stage[k].x aliases stage[k-1].y.
 *
 * - Backward chain (reverse): stage[k].de_dy aliases stage[k+1].de_dx for
 *   k = 0..n_stages-2. stage[0].de_dx may be NULL; last stage de_dy must be
 *   non-NULL.
 *
 * - Step order (per sample): Step_Forward -> Step_Errors -> Step_Adjust ->
 *   Step_Backward. Out-of-order calls are no-ops (tracked by _*_done flags).
 *
 * - Init_Weights_Seeded(): initializes dense head first (seeds global RNG), then
 *   convolution stages in order; same seed/layout => same initialization.
 *
 * - Hot weights: Get_Weights()/Set_Weights(). Set_Weights() is sample-boundary
 *   only, validates count + finite values before copy, and on success clears
 *   every weighted layer's momentum velocity buffer.
 */

// -----------------------------------------------------------------------------
// SECTION: public types

/**
 * @brief Kind of a CNN stage in g_cnn_stage_t.
 */
typedef enum g_cnn_stage_kind_t {
    G_CNN_CONV = 0, ///< Convolution stage (@c u.conv).
    G_CNN_POOL = 1  ///< Pooling stage (@c u.pool).
} g_cnn_stage_kind_t;

/**
 * @brief One CNN stage: a tagged union holding a conv or pool layer.
 *
 * The pointed-to stage object is caller-owned.
 */
typedef struct g_cnn_stage_t {
    g_cnn_stage_kind_t kind; ///< Active union member selector.

    /**
     * @brief Stage implementation pointer (selected by @c kind).
     */
    union {
        g_conv_t *conv; ///< Convolution layer when @c kind == G_CNN_CONV.
        g_pool_t *pool; ///< Pooling layer when @c kind == G_CNN_POOL.
    } u;                ///< Stage-specific layer pointer.
} g_cnn_stage_t;

/**
 * @brief Hybrid CNN network: convolution/pooling stages feeding a dense head.
 *
 * Stages and pages are caller-owned; the embedded dense head is created and
 * destroyed by the runner, but its layer/neuron arrays and velocity are
 * caller-owned via dense_resources. See the Contract block above for chaining
 * rules.
 */
typedef struct g_cnn_t {
    // variables
    g_cnn_stage_t    *stages;          ///< Caller-owned stage array.
    int               stages_len;      ///< Number of stages.
    g_pages_t        *pages;           ///< Caller-owned page array for the dense head.
    g_mlp_t           dense;           ///< Embedded dense classification head (layers/neurons/velocity caller-owned via dense_resources).
    g_mlp_resources_t dense_resources; ///< Caller-owned dense layers/neurons, configured before Create.

    // functions
    /**
     * @brief Validate the stage/pages chain and create the dense head.
     */
    bool (*Create)(struct g_cnn_t *self, g_cnn_stage_t *stages, int stages_len, g_pages_t *pages);

    /**
     * @brief Destroy the dense head and reset the runner.
     */
    void (*Destroy)(struct g_cnn_t *self);

    /**
     * @brief Randomize weights (legacy time(NULL) seeding).
     */
    void (*Init_Weights)(struct g_cnn_t *self, float bias);

    /**
     * @brief Randomize weights with an explicit seed (reproducible).
     */
    void (*Init_Weights_Seeded)(struct g_cnn_t *self, float bias, uint32_t seed);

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
    bool (*Get_Weights)(const struct g_cnn_t *self, float *dst, int count);

    /**
     * @brief Replace all CNN weights in place.
     *
     * Hot weight update: accepted only at a sample boundary. Validates the whole
     * source buffer (exact count, all finite values) before copying into
     * convolution stages and dense head. On success clears dense head layer
     * momentum velocity buffers. On failure no weights are modified.
     *
     * @param[in,out] self   CNN network to update.
     * @param[in]     src    Source weights (same layout as Get_Weights).
     * @param[in]     count  Source length in floats; must equal the total weight
     *                       count.
     * @return true on success; false on invalid arguments, unsafe point, size
     *         mismatch or non-finite source values.
     */
    bool (*Set_Weights)(struct g_cnn_t *self, const float *src, int count);

    /**
     * @brief Forward pass through every stage, then the dense head.
     */
    void (*Step_Forward)(struct g_cnn_t *self);

    /**
     * @brief Seed output MSE gradient, backprop the dense head, then stages.
     */
    void (*Step_Errors)(struct g_cnn_t *self, f_vector_t *actual_outputs);

    /**
     * @brief Adjust learning rates for all weighted layers.
     *
     * The dense head applies its @c lr_base * @c lr_multiplier schedule;
     * convolution stages with @c lr_base > 0 apply the same per-sample
     * schedule before their local heuristic (and then decay
     * @c lr_multiplier by @c lr_decay). Stages with @c lr_base == 0 keep the
     * heuristic-only behavior.
     */
    void (*Step_Adjust)(struct g_cnn_t *self);

    /**
     * @brief Apply SGD updates to the dense head and every convolution stage.
     */
    void (*Step_Backward)(struct g_cnn_t *self);

    /**
     * @brief Validate the stage stack and the dense head pages.
     *
     * Checks forward/backward buffer chaining across stages and delegates the
     * dense head pages to @c dense.Check.
     *
     * @param[in] self        CNN network to validate.
     * @param[in] stages      Stage array.
     * @param[in] stages_len  Number of stages.
     * @param[in] pages       Dense head pages.
     * @return true if and only if every chain invariant holds.
     */
    bool (*Check)(const struct g_cnn_t *self, g_cnn_stage_t *stages, int stages_len, g_pages_t *pages);

    // intrinsic
    bool _is_safe;  ///< Runner passed Create.
    bool _fwd_done; ///< Step_Forward ran since last Backward.
    bool _err_done; ///< Step_Errors ran since last Forward.
    bool _adj_done; ///< Step_Adjust ran since last Errors.
} g_cnn_t;

// -----------------------------------------------------------------------------
// SECTION: public API

/**
 * @brief Bind a CNN network object's function pointers and reset its state.
 *
 * Must be called exactly once before Create/Destroy (or again after Destroy).
 * Clears the stage/page pointers and dense_resources (re-supply dense_resources
 * before Create), resets the embedded MLP network and clears the safety/step
 * flags. Destroy does not clear dense_resources or free caller-owned buffers.
 *
 * @param[in,out] self  CNN network object to link. NULL is tolerated (no-op).
 */
extern void g_cnn_vtable(g_cnn_t *self);

#endif // G_CNN_H

// -----------------------------------------------------------------------------
// End of File
