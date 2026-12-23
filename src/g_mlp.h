/**
 * @file g_mlp.h
 *
 * @brief Multi-Layer Perceptron (MLP) over chained pages: creation,
 *        initialization and the per-sample training steps.
 *
 * @date December, 2024
 * @author Gino Francesco Bogo
 * @copyright Copyright (c) 2024 Gino Francesco Bogo. MIT License.
 * @version 1.0.0
 */

#ifndef G_MLP_H
#define G_MLP_H

#include <stdbool.h> // bool
#include <stdint.h>  // uint32_t

#include "g_layer.h"

/**
 * @par Contract
 * - Lifecycle: call g_mlp_vtable() once per object before Create/Destroy (or
 *   again after Destroy). Re-linking a live network is unsupported.
 *
 * - Ownership: layer array, per-layer neuron arrays, and momentum velocity are
 *   caller-owned. Configure self->resources (after g_mlp_vtable()) and pages
 *   before Create(). MLP never allocates/frees them. momentum > 0 on a page
 *   requires a matching caller-owned velocity (see g_layer.Check()).
 *
 * - Re-Create/Destroy: re-Create requires re-configuring self->resources.
 *   Destroy() clears bound views but not caller-owned buffers.
 *
 * - Step order (per sample): Step_Forward -> Step_Errors -> Step_Adjust ->
 *   Step_Backward (enforced per layer and network). Out-of-order calls are no-ops.
 *
 * - Loss: LOSS_CROSS_ENTROPY requires a SOFTMAX output layer; otherwise
 *   Step_Errors() is a no-op.
 *
 * - Initialization: prefer Init_Weights_Seeded() for reproducibility.
 *   Init_Weights() uses legacy time(NULL) seeding (same-second calls can match).
 *
 * - Hot weights: Get_Weights()/Set_Weights() and
 *   Get_Layer_Weights()/Set_Layer_Weights(). Setters require a sample boundary
 *   and perform all-or-nothing validated in-place copies.
 */

// -----------------------------------------------------------------------------
// SECTION: public types

/**
 * @brief Caller-owned layer/neuron resources for an MLP.
 *
 * The MLP does not allocate or free these; the caller must configure
 * @c resources after g_mlp_vtable() and before Create(). @c layers is the
 * writable layer array, @c neurons one neuron descriptor per layer, and
 * @c layers_len the number of layers (must equal pages->len).
 */
typedef struct g_mlp_resources_t {
    g_layer_t         *layers;     ///< Caller-owned writable layer array.
    const g_neurons_t *neurons;    ///< Caller-owned neuron descriptors (one per layer).
    int                layers_len; ///< Number of layers/neuron descriptors.
} g_mlp_resources_t;

/**
 * @brief Multi-Layer Perceptron over chained pages.
 *
 * Does not own the layer array, neuron arrays or velocity; all are supplied
 * through @c resources and the pages. The page array is caller-owned. See the
 * Contract block above for step order and cross-entropy pairing rules.
 */
typedef struct g_mlp_t {
    // variables
    g_pages_t        *pages;     ///< Caller-owned page array.
    g_layers_t        layers;    ///< Bound view of the caller-owned layer array (set by Create).
    g_mlp_resources_t resources; ///< Caller-owned layers/neuron descriptors, configured before Create.

    // loss / scheduling
    g_loss_type_t loss_type;       ///< Loss function used by Step_Errors.
    float         lr_decay;        ///< Multiplicative LR decay per sample (< 1.0f decays).
    float         lr_multiplier;   ///< Running decay multiplier applied when page lr_base > 0.
    int           samples_trained; ///< Step_Adjust calls (one per sample).

    // functions
    /**
     * @brief Create one layer per page using caller-owned resources.
     *
     * Uses self->resources (configured after g_mlp_vtable); never allocates
     * or frees. Re-Create requires re-configuring resources.
     */
    bool (*Create)(struct g_mlp_t *self, g_pages_t *pages);

    /**
     * @brief Destroy all layers without freeing caller-owned buffers.
     *
     * Resets layer state and clears the bound views/resources; the caller
     * remains the owner of the layer/neuron arrays and page velocities.
     */
    void (*Destroy)(struct g_mlp_t *self);

    /**
     * @brief Randomize all weights (legacy time(NULL) seeding).
     */
    void (*Init_Weights)(struct g_mlp_t *self, float bias);

    /**
     * @brief Randomize all weights with an explicit seed (reproducible).
     */
    void (*Init_Weights_Seeded)(struct g_mlp_t *self, float bias, uint32_t seed);

    /**
     * @brief Copy all network weights into @p dst.
     *
     * Layout: layers 0 .. L-1 in order, each @c page->w row-major with the bias in
     * the last column of each row. Allowed mid-sample; requires a safe network.
     *
     * @param[in]  self   Safe network.
     * @param[out] dst    Destination buffer; must be non-NULL.
     * @param[in]  count  Destination length in floats; must equal the total
     *                    weight count.
     * @return true on success; false on invalid arguments, size mismatch or
     *         unsafe network.
     */
    bool (*Get_Weights)(const struct g_mlp_t *self, float *dst, int count);

    /**
     * @brief Replace all network weights in place.
     *
     * Hot weight update: accepted only at a sample boundary. Validates the whole
     * source buffer (exact count, all finite values) before copying into the
     * layers in order. On success clears every layer's momentum velocity buffer.
     * On failure no weights are modified.
     *
     * @param[in,out] self   Network to update.
     * @param[in]     src    Source weights (same layout as Get_Weights).
     * @param[in]     count  Source length in floats; must equal the total weight
     *                       count.
     * @return true on success; false on invalid arguments, unsafe point, size
     *         mismatch or non-finite source values.
     */
    bool (*Set_Weights)(struct g_mlp_t *self, const float *src, int count);

    /**
     * @brief Copy one layer's weights into @p dst.
     *
     * @param[in]  self       Safe network.
     * @param[in]  layer_idx  Layer index in [0, layers.len).
     * @param[out] dst        Destination buffer; must be non-NULL.
     * @param[in]  count      Destination length in floats; must equal the layer's
     *                        w.row * w.col.
     * @return true on success; false on invalid arguments, index, size mismatch
     *         or unsafe network/layer.
     */
    bool (*Get_Layer_Weights)(const struct g_mlp_t *self, int layer_idx, float *dst, int count);

    /**
     * @brief Replace one layer's weights in place.
     *
     * Hot weight update: accepted only when the whole network is at a sample
     * boundary. Validates size and finite values before copying; on success clears
     * only that layer's momentum velocity buffer.
     *
     * @param[in,out] self       Network to update.
     * @param[in]     layer_idx  Layer index in [0, layers.len).
     * @param[in]     src        Source weights for the layer.
     * @param[in]     count      Source length in floats; must equal the layer's
     *                           w.row * w.col.
     * @return true on success; false on invalid arguments, index, unsafe point,
     *         size mismatch or non-finite source values.
     */
    bool (*Set_Layer_Weights)(struct g_mlp_t *self, int layer_idx, const float *src, int count);

    /**
     * @brief Forward pass over all layers, in order.
     */
    void (*Step_Forward)(struct g_mlp_t *self);

    /**
     * @brief Seed the output error gradient and propagate it backwards.
     *
     * LOSS_MSE seeds de_dy = 2*(y - target). LOSS_CROSS_ENTROPY seeds
     * de_dy = -target / y so that the layer softmax Jacobian yields
     * dE/dz = y - target; it requires a SOFTMAX output layer and is a no-op
     * otherwise.
     */
    void (*Step_Errors)(struct g_mlp_t *self, f_vector_t *actual_outputs);

    /**
     * @brief Adjust every layer's learning rate, in order.
     *
     * Applies lr_base * lr_multiplier to pages with lr_base > 0 and leaves
     * other pages' lr unchanged before the per-layer heuristic.
     */
    void (*Step_Adjust)(struct g_mlp_t *self);

    /**
     * @brief Apply every layer's SGD update, in reverse order.
     */
    void (*Step_Backward)(struct g_mlp_t *self);

    /**
     * @brief Validate a page array before network creation.
     *
     * @param[in] self   Network object (bound via g_mlp_vtable).
     * @param[in] pages  Page array to validate.
     * @return true if and only if all conditions hold. Per-page invariants are
     *         checked separately during creation (g_layer.Check).
     */
    bool (*Check)(const struct g_mlp_t *self, const g_pages_t *pages);

    // intrinsic
    bool _is_safe;  ///< Network passed Create.
    bool _fwd_done; ///< Step_Forward ran since last Backward.
    bool _err_done; ///< Step_Errors ran since last Forward.
    bool _adj_done; ///< Step_Adjust ran since last Errors.
} g_mlp_t;

/**
 * @brief Array of networks (caller-owned storage).
 */
typedef struct g_mlps_t {
    g_mlp_t *ptr; ///< First network.
    int      len; ///< Number of networks.
} g_mlps_t;

// -----------------------------------------------------------------------------
// SECTION: public API

/**
 * @brief Bind a network object's function pointers and reset its state.
 *
 * Must be called exactly once before Create/Destroy (or again after Destroy);
 * re-binding a live network is unsupported. Clears @c pages, empties @c layers
 * and @c resources, and clears @c _is_safe. Caller-owned buffers are not
 * destroyed here (call Destroy instead).
 *
 * @param[in,out] self  Network object to link. NULL is tolerated (no-op).
 */
extern void g_mlp_vtable(g_mlp_t *self);

#endif // G_MLP_H

// -----------------------------------------------------------------------------
// End of File
