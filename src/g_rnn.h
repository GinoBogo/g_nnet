/**
 * @file g_rnn.h
 *
 * @brief Composite RNN network: stacked Elman layers with an optional dense
 *        g_mlp head.
 *
 * @date December, 2026
 * @author Gino Francesco Bogo
 * @copyright Copyright (c) 2026 Gino Francesco Bogo. MIT License.
 * @version 1.0.0
 */

#ifndef G_RNN_H
#define G_RNN_H

#include <stdbool.h> // bool
#include <stdint.h>  // uint32_t

#include "g_elman.h" // g_elman_t
#include "g_mlp.h"   // g_mlp_t, g_mlp_resources_t
#include "g_page.h"  // g_pages_t, g_loss_type_t

/**
 * @par Contract
 * - Lifecycle: call g_rnn_vtable() once per object before Create/Destroy (or
 *   again after Destroy). Layer objects are caller-owned and must already be
 *   created (safe) before g_rnn.Create(). Configure dense_resources after
 *   g_rnn_vtable() when a dense head is used; Create() embeds a g_mlp_t over
 *   pages and destroys it on Destroy(). Layers remain caller-owned.
 *
 * - Modes:
 *   - RNN-only (@c pages == NULL): loss_type is LOSS_MSE or LOSS_CROSS_ENTROPY.
 *     Targets length is active_len * last_layer.out_size.
 *   - Dense head (@c pages != NULL): pages has at least two chained pages and
 *     the embedded g_mlp_t owns its loss_type. Targets length is the last
 *     dense page's y.len. active_len must equal seq_len.
 *
 * - Chain (zero-copy): layers[k].x aliases layers[k-1].y (forward) and
 *   layers[k].de_dx aliases layers[k-1].de_dy (backward), for
 *   k = 1..layers_len-1, with intermediate de_dx non-NULL.
 *   layers[0].de_dx may be NULL. All layers share
 *   the same seq_len and consecutive input/output widths match. Dense mode
 *   additionally requires pages->ptr[0].x to alias the last layer's y.
 *   Unintended cross-layer or cross-page buffer sharing is rejected.
 *
 * - active_len: owned by the composite, validated in [1, seq_len] (must equal
 *   seq_len in dense mode) and copied into every layer before Step_Forward().
 *
 * - Step order (per sample): Step_Forward -> Step_Errors -> Step_Adjust ->
 *   Step_Backward. Out-of-order and invalid calls are no-ops that leave flags
 *   unchanged. Step_Errors() propagates target/dense gradients through layers
 *   in reverse; Step_Adjust() adjusts the dense head and applies each layer's
 *   lr_base * lr_multiplier schedule (with lr_decay); Step_Backward() applies
 *   the updates and clears flags.
 *
 * - Initialization: Init_Weights_Seeded() initializes the dense head first
 *   (seeding the RNG) and then layers in order; without a dense head it seeds
 *   through layers[0] and then initializes the remaining layers from the same
 *   stream. Init_Weights() uses legacy time(NULL) seeding.
 *
 * - Hot weights: Get_Weights()/Set_Weights(). Layout: layers 0..len-1 in
 *   order (W_ih, b_h, W_hh, W_hy, b_y), then dense page weight matrices in
 *   page order (row-major, bias in the last column). Get works mid-sample;
 *   Set is sample-boundary only, validates count and finite values before
 *   copying, and clears all layer/dense velocity buffers on success.
 *
 * - No allocation: every buffer, layer array and dense resource is
 *   caller-owned. The library never allocates, resizes or frees memory.
 *
 * - Limit: vanilla Elman layers only (no LSTM/GRU), no batching, no gradient
 *   clipping. Dense mode flattens all time steps into the dense input (not a
 *   last-step readout).
 */

// -----------------------------------------------------------------------------
// SECTION: public types

/**
 * @brief Composite RNN runner: caller-owned Elman layers plus optional dense head.
 *
 * See the Contract block above for chaining, loss/target and lifecycle rules.
 */
typedef struct g_rnn_t {
    // configuration / views
    g_elman_t        *layers;          ///< Caller-owned, already-created Elman layer array.
    int               layers_len;      ///< Number of layers (>= 1).
    g_pages_t        *pages;           ///< NULL => RNN-only; else caller-owned dense pages (>= 2).
    g_mlp_t           dense;           ///< Embedded dense head (used when pages != NULL).
    g_mlp_resources_t dense_resources; ///< Caller-owned dense layers/neurons, configured before Create.
    int               active_len;      ///< Steps for the next sample, in [1, seq_len]; must be seq_len in dense mode.
    g_loss_type_t     loss_type;       ///< Loss used in RNN-only mode (ignored by dense head).

    // functions
    /**
     * @brief Validate the layer chain/pages and create the embedded dense head.
     *
     * @param[in,out] self         Runner to create.
     * @param[in]     layers       Caller-owned, already-created layer array.
     * @param[in]     layers_len   Number of layers (>= 1).
     * @param[in]     pages        NULL for RNN-only; else dense head pages.
     * @return true on success; false if validation or dense creation fails.
     */
    bool (*Create)(struct g_rnn_t *self, g_elman_t *layers, int layers_len, g_pages_t *pages);

    /**
     * @brief Destroy the embedded dense head and reset the runner.
     *
     * Caller-owned layers and dense_resources are untouched.
     *
     * @param[in,out] self  Runner to destroy. NULL is tolerated.
     */
    void (*Destroy)(struct g_rnn_t *self);

    /**
     * @brief Randomize the dense head (when present) and layers (legacy time seeding).
     *
     * @param[in,out] self  Safe runner.
     * @param[in]     bias  Constant bias passed to each component.
     */
    void (*Init_Weights)(struct g_rnn_t *self, float bias);

    /**
     * @brief Reproducible initialization with an explicit seed.
     *
     * @param[in,out] self  Safe runner.
     * @param[in]     bias  Constant bias passed to each component.
     * @param[in]     seed  Seed for g_random_seed().
     */
    void (*Init_Weights_Seeded)(struct g_rnn_t *self, float bias, uint32_t seed);

    /**
     * @brief Copy all weights into @p dst.
     *
     * Layout: layers 0..layers_len-1 in order (W_ih row-major, b_h, W_hh
     * row-major, W_hy row-major, b_y), then dense page weight matrices in page
     * order (row-major, bias in the last column).
     *
     * @param[in]  self   Safe runner.
     * @param[out] dst    Destination buffer; must be non-NULL.
     * @param[in]  count  Destination length; must equal total weight count.
     * @return true on success; false on invalid arguments/size/unsafe runner.
     */
    bool (*Get_Weights)(const struct g_rnn_t *self, float *dst, int count);

    /**
     * @brief Replace all weights in place at a sample boundary.
     *
     * Validates the entire source buffer before copying. On success clears
     * every layer and dense velocity buffer; on failure no weights change.
     *
     * @param[in,out] self   Runner to update.
     * @param[in]     src    Source weights (same layout as Get_Weights).
     * @param[in]     count  Source length; must equal total weight count.
     * @return true on success; false otherwise.
     */
    bool (*Set_Weights)(struct g_rnn_t *self, const float *src, int count);

    /**
     * @brief Forward pass through layers in order, then the dense head.
     *
     * Syncs active_len into every layer and clears error/adjust flags.
     *
     * @param[in,out] self  Runner to evaluate.
     */
    void (*Step_Forward)(struct g_rnn_t *self);

    /**
     * @brief Seed upstream gradients from targets and propagate backwards.
     *
     * Dense mode: validates targets against the last dense page, backprops the
     * dense head, computes its input gradient into the last layer's de_dy, then
     * calls layers in reverse. RNN-only: seeds the last layer's de_dy from
     * targets (MSE or cross-entropy with softmax) and calls layers in reverse.
     * Sets _err_done and clears _adj_done only after all stages succeed.
     *
     * @param[in,out] self     Runner to propagate errors through.
     * @param[in]     targets  Target vector (mode-dependent length).
     */
    void (*Step_Errors)(struct g_rnn_t *self, f_vector_t *targets);

    /**
     * @brief Adjust the dense head and every layer's learning rate.
     *
     * Dense head applies its own schedule. For each layer, if lr_base > 0 sets
     * lr = lr_base * lr_multiplier before the layer heuristic and then multiplies
     * lr_multiplier by lr_decay.
     *
     * @param[in,out] self  Runner to adjust.
     */
    void (*Step_Adjust)(struct g_rnn_t *self);

    /**
     * @brief Apply SGD updates to the dense head and layers in reverse order.
     *
     * Clears composite step-order flags on completion.
     *
     * @param[in,out] self  Runner to update.
     */
    void (*Step_Backward)(struct g_rnn_t *self);

    /**
     * @brief Validate the layer chain, mode configuration and dense pages.
     *
     * @param[in] self        Runner configuration (dense resources).
     * @param[in] layers      Caller-owned layer array.
     * @param[in] layers_len  Number of layers.
     * @param[in] pages       NULL for RNN-only; else dense pages.
     * @return true if and only if every invariant holds.
     */
    bool (*Check)(const struct g_rnn_t *self, g_elman_t *layers, int layers_len, g_pages_t *pages);

    // intrinsic
    bool _is_safe;  ///< Runner passed Create.
    bool _fwd_done; ///< Step_Forward ran since last Backward.
    bool _err_done; ///< Step_Errors ran since last Forward.
    bool _adj_done; ///< Step_Adjust ran since last Errors.
} g_rnn_t;

// -----------------------------------------------------------------------------
// SECTION: public API

/**
 * @brief Bind an RNN runner object's function pointers and reset its state.
 *
 * Must be called exactly once before Create/Destroy (or again after Destroy).
 * Clears layers/pages pointers, active_len, clears dense_resources (re-supply
 * it before Create in dense mode), resets the embedded MLP state and clears
 * safety/step flags. Sets loss_type = LOSS_MSE. Caller-owned buffers are never
 * freed here.
 *
 * @param[in,out] self  Runner object to link. NULL is tolerated (no-op).
 */
extern void g_rnn_vtable(g_rnn_t *self);

#endif // G_RNN_H

// -----------------------------------------------------------------------------
// End of File
