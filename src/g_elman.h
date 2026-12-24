/**
 * @file g_elman.h
 *
 * @brief Vanilla Elman recurrent layer: fixed-shape sequence unrolling, BPTT
 *        gradient computation and caller-owned buffers.
 *
 * @date December, 2026
 * @author Gino Francesco Bogo
 * @copyright Copyright (c) 2026 Gino Francesco Bogo. MIT License.
 * @version 1.0.0
 */

#ifndef G_ELMAN_H
#define G_ELMAN_H

#include <stdbool.h> // bool
#include <stdint.h>  // uint32_t

#include "g_act_func.h"  // g_act_func_type_t, g_act_func_alone_call_t, g_act_func_args_t
#include "g_container.h" // f_vector_t, f_matrix_t

/**
 * @par Contract
 * - Lifecycle: call g_elman_vtable() once per object before Create/Destroy (or
 *   again after Destroy). Configure fields/buffers, then call Create(). On
 *   failure Create() invokes Destroy() and resets the object; reconfigure and
 *   retry. Re-Create on a safe object is unsupported until Destroy().
 *
 * - No allocation: every buffer is caller-owned and must outlive the object.
 *   The library never allocates, resizes or frees caller memory.
 *
 * - Fixed shape: in_size, hidden_size, out_size and seq_len define buffer
 *   capacities. active_len (1..seq_len) selects how many time steps run for the
 *   next sample; it is captured at Step_Forward() and used by the remaining
 *   steps of that sample.
 *
 * - Sequence layout (per-step flat vectors, time-major): step t of a vector of
 *   width N lives at index t*N + i.
 *   x:      seq_len*in_size;
 *   a:      seq_len*hidden_size (hidden pre-activation);
 *   h:      seq_len*hidden_size (hidden state);
 *   dh_da:  seq_len*hidden_size (hidden activation derivative);
 *   o:      seq_len*out_size (output pre-activation);
 *   y:      seq_len*out_size (output);
 *   dy_do:  seq_len*out_size (output activation derivative);
 *   de_dy:  seq_len*out_size (upstream gradient dE/dy, provided by the caller
 *           or the next layer; Step_Errors() never overwrites it);
 *   de_dx:  optional seq_len*in_size view (dE/dx written by Step_Errors() when
 *           non-NULL; NULL skips input-gradient computation).
 *   h_prev: hidden_size (working previous hidden state; copied from h_init at
 *           Step_Forward() start and updated to h_t each step).
 *   h_init: optional hidden_size initial hidden state; when NULL the initial
 *           state is zeros.
 *   da, dh: hidden_size each (BPTT scratch).
 *
 * - Parameters (caller-owned row-major matrices; biases are separate vectors):
 *   W_ih: hidden_size x in_size; b_h: hidden_size;
 *   W_hh: hidden_size x hidden_size;
 *   W_hy: out_size x hidden_size; b_y: out_size.
 *   Gradient accumulators (caller-owned, same shapes as parameters):
 *   gW_ih, gb_h, gW_hh, gW_hy, gb_y.
 *   Momentum velocities (caller-owned, same shapes): vW_ih, vb_h, vW_hh,
 *   vW_hy, vb_y. Provide either all five or none; momentum > 0 requires all
 *   five. Present velocities are zeroed by Create(), Init_Weights() and after
 *   a successful Set_Weights().
 *
 * - Activation rules:
 *   act_h: elementwise activation without learnable slopes: LINEAR, TANH,
 *   RELU, LEAKY_RELU, SWISH, ELU, SOFTPLUS, GELU, HARD_SWISH, SIGMOID.
 *   PRELU and SOFTMAX are rejected.
 *   act_y: the same set plus SOFTMAX (for multi-class outputs). PRELU is
 *   rejected. LEAKY_RELU/ELU require af_args.ptr != NULL and len >= 1;
 *   SOFTMAX requires af_args.ptr != NULL and len >= 2 (scratch: ptr[0] =
 *   sum_exp, ptr[1] = Z_max).
 *
 * - Loss: this primitive has no loss function or target seeding. The calling
 *   network (for example g_rnn_t) seeds de_dy before Step_Errors().
 *
 * - Step order (per sample): Step_Forward -> Step_Errors -> Step_Adjust ->
 *   Step_Backward. Out-of-order calls are no-ops (tracked by _*_done flags).
 *   Step_Errors() computes the BPTT gradients and optional de_dx from de_dy;
 *   Step_Backward() applies the accumulated gradients. A repeated Step_Errors()
 *   before Step_Backward() recomputes gradients from the same de_dy.
 *
 * - Hot weights: Get_Weights()/Set_Weights(). Get works mid-sample; Set is
 *   accepted only at a sample boundary, validates count and finite values, and
 *   on success clears every present velocity buffer. Layout: W_ih row-major,
 *   b_h, W_hh row-major, W_hy row-major, b_y.
 *
 * - No aliasing: all non-NULL configuration/state/parameter/scratch buffers
 *   must be pairwise non-overlapping. h_init, de_dx and the velocity buffers
 *   are optional (velocity all-or-none).
 *
 * - BPTT: gradients are accumulated across active steps in Step_Errors() and
 *   applied once per sample in Step_Backward(). No gradient clipping is
 *   applied; long sequences may suffer vanishing/exploding gradients.
 *
 * - Limit: vanilla Elman layer only (no LSTM/GRU), no batching, no
 *   allocations.
 */

// -----------------------------------------------------------------------------
// SECTION: public types

/**
 * @brief Vanilla Elman recurrent layer over caller-owned buffers.
 *
 * See the Contract block above for layouts, activation rules and step-order
 * semantics.
 */
typedef struct g_elman_t {
    // dimensions (set before Create)
    int in_size;     ///< Input vector width (I).
    int hidden_size; ///< Hidden state width (H).
    int out_size;    ///< Output vector width (O).
    int seq_len;     ///< Maximum number of time steps (T_max).
    int active_len;  ///< Steps to run for the next sample, in [1, seq_len].

    // training configuration
    g_act_func_type_t act_h_type; ///< Hidden activation type.
    g_act_func_type_t act_y_type; ///< Output activation type.
    g_act_func_alone_call_t act_h_call; ///< Resolved hidden activation callback.
    g_act_func_alone_call_t act_y_call; ///< Resolved output activation callback.
    g_act_func_args_t act_h_args; ///< Hidden activation arguments.
    g_act_func_args_t act_y_args; ///< Output activation arguments.

    float lr;              ///< Learning rate (adjusted by Step_Adjust).
    float lr_base;         ///< > 0 enables the lr_base * lr_multiplier schedule.
    float lr_decay;        ///< Multiplicative decay per sample (0, 1].
    float lr_multiplier;   ///< Running decay multiplier.
    float momentum;        ///< Momentum coefficient in [0, 1).
    float mse;             ///< Mean squared gradient (lr heuristic, not loss).
    int   samples_trained; ///< Step_Adjust calls (one per sample).

    // caller-owned parameters
    f_matrix_t W_ih; ///< Input-to-hidden weights, hidden_size x in_size.
    f_vector_t b_h;  ///< Hidden biases, hidden_size.
    f_matrix_t W_hh; ///< Recurrent weights, hidden_size x hidden_size.
    f_matrix_t W_hy; ///< Hidden-to-output weights, out_size x hidden_size.
    f_vector_t b_y;  ///< Output biases, out_size.

    // caller-owned gradient accumulators (same shapes as parameters)
    f_matrix_t gW_ih; ///< dE/dW_ih accumulator.
    f_vector_t gb_h;  ///< dE/db_h accumulator.
    f_matrix_t gW_hh; ///< dE/dW_hh accumulator.
    f_matrix_t gW_hy; ///< dE/dW_hy accumulator.
    f_vector_t gb_y;  ///< dE/db_y accumulator.

    // caller-owned momentum velocities (all five or none; same shapes)
    f_matrix_t vW_ih; ///< Momentum buffer for W_ih.
    f_vector_t vb_h;  ///< Momentum buffer for b_h.
    f_matrix_t vW_hh; ///< Momentum buffer for W_hh.
    f_matrix_t vW_hy; ///< Momentum buffer for W_hy.
    f_vector_t vb_y;  ///< Momentum buffer for b_y.

    // caller-owned hidden state
    f_vector_t h_init; ///< Optional initial hidden state (NULL => zeros).
    f_vector_t h_prev; ///< Working previous hidden state, hidden_size.

    // caller-owned per-step buffers (time-major; lengths seq_len * width)
    f_vector_t x;     ///< Inputs, seq_len * in_size.
    f_vector_t a;     ///< Hidden pre-activations, seq_len * hidden_size.
    f_vector_t h;     ///< Hidden states, seq_len * hidden_size.
    f_vector_t dh_da; ///< Hidden activation derivatives, seq_len * hidden_size.
    f_vector_t o;     ///< Output pre-activations, seq_len * out_size.
    f_vector_t y;     ///< Outputs, seq_len * out_size.
    f_vector_t dy_do; ///< Output activation derivatives, seq_len * out_size.
    f_vector_t de_dy; ///< Per-step upstream output gradients, seq_len * out_size.
    f_vector_t de_dx; ///< Optional per-step input gradients, seq_len * in_size.

    // caller-owned BPTT scratch
    f_vector_t da; ///< Hidden pre-activation gradient carry, hidden_size.
    f_vector_t dh; ///< Hidden gradient working vector, hidden_size.

    // functions
    /**
     * @brief Validate the configuration/buffers and resolve activation calls.
     *
     * On success zeroes gradient accumulators and velocities, clears step-order
     * flags and marks the object safe. On failure invokes Destroy() (resetting
     * configuration and views) and returns false. Never allocates or frees.
     *
     * @param[in,out] self  Linked Elman layer to create.
     * @return true on success; false if validation fails.
     */
    bool (*Create)(struct g_elman_t *self);

    /**
     * @brief Reset configuration, buffer views and step flags.
     *
     * Releases no caller-owned memory; the caller remains the owner of every
     * buffer. Idempotent; NULL is tolerated (no-op).
     *
     * @param[in,out] self  Elman layer to destroy.
     */
    void (*Destroy)(struct g_elman_t *self);

    /**
     * @brief Randomize weights from the current RNG stream and set biases.
     *
     * He or Xavier initialization by activation. Recurrent weights W_hh use
     * the hidden activation rule with fan_in = H and fan_out = H. Also clears
     * gradient accumulators and present velocities. It does not seed the RNG.
     *
     * @param[in,out] self  Safe Elman layer.
     * @param[in]     bias  Constant bias written to b_h and b_y.
     */
    void (*Init_Weights)(struct g_elman_t *self, float bias);

    /**
     * @brief Seed the RNG, then call Init_Weights().
     *
     * The same seed and layout always produce the same initial weights.
     *
     * @param[in,out] self  Safe Elman layer.
     * @param[in]     bias  Constant bias written to b_h and b_y.
     * @param[in]     seed  Seed for g_random_seed().
     */
    void (*Init_Weights_Seeded)(struct g_elman_t *self, float bias, uint32_t seed);

    /**
     * @brief Copy all weights into @p dst.
     *
     * Layout: W_ih row-major, b_h, W_hh row-major, W_hy row-major, b_y.
     * Allowed mid-sample; requires a safe object with valid weight buffers.
     *
     * @param[in]  self   Safe Elman layer.
     * @param[out] dst    Destination buffer; must be non-NULL.
     * @param[in]  count  Destination length in floats; must equal total count.
     * @return true on success; false on invalid arguments, size mismatch or
     *         unsafe object.
     */
    bool (*Get_Weights)(const struct g_elman_t *self, float *dst, int count);

    /**
     * @brief Replace all weights in place at a sample boundary.
     *
     * Validates @p src (non-NULL, exact count, finite values) before copying.
     * On success clears every present velocity buffer. On failure no weights
     * are modified.
     *
     * @param[in,out] self   Elman layer to update.
     * @param[in]     src    Source weights (same layout as Get_Weights).
     * @param[in]     count  Source length in floats; must equal total count.
     * @return true on success; false on invalid arguments, unsafe point, size
     *         mismatch or non-finite source values.
     */
    bool (*Set_Weights)(struct g_elman_t *self, const float *src, int count);

    /**
     * @brief Run the forward pass over active_len steps.
     *
     * Copies h_init (or zeros) into h_prev, computes hidden states and per-step
     * outputs for t = 0 .. active_len-1. Captures active_len for the rest of
     * the sample. On completion sets _fwd_done and clears _err_done/_adj_done.
     *
     * @param[in,out] self  Elman layer to evaluate.
     */
    void (*Step_Forward)(struct g_elman_t *self);

    /**
     * @brief Compute BPTT gradients and optional dE/dx from the upstream de_dy.
     *
     * Requires _fwd_done and a caller-provided de_dy (never overwritten).
     * Accumulates dE/dW_ih, dE/db_h, dE/dW_hh, dE/dW_hy and dE/db_y, and writes
     * dE/dx into de_dx when de_dx.ptr != NULL. Does not modify weights. Sets
     * _err_done and clears _adj_done.
     *
     * @param[in,out] self  Elman layer whose gradients are computed.
     */
    void (*Step_Errors)(struct g_elman_t *self);

    /**
     * @brief Adapt the learning rate from the gradient magnitude heuristic.
     *
     * Updates lr by the same +/- step and [0.0001, 0.1] clamp as g_layer,
     * updates mse and increments samples_trained. The network owns any
     * lr_base * lr_multiplier schedule and lr_decay handling.
     *
     * @param[in,out] self  Elman layer to adjust.
     */
    void (*Step_Adjust)(struct g_elman_t *self);

    /**
     * @brief Apply one SGD/momentum update from the accumulated gradients.
     *
     * Updates W_ih, b_h, W_hh, W_hy and b_y once, clears gradients and clears
     * the step-order flags.
     *
     * @param[in,out] self  Elman layer to update.
     */
    void (*Step_Backward)(struct g_elman_t *self);

    /**
     * @brief Validate configuration, buffer views, activations and settings.
     *
     * @param[in] self  Elman layer to validate.
     * @return true if and only if every invariant holds.
     */
    bool (*Check)(const struct g_elman_t *self);

    // intrinsic
    bool _is_safe;  ///< Object passed Create.
    bool _fwd_done; ///< Step_Forward ran since last Backward.
    bool _err_done; ///< Step_Errors ran since last Forward.
    bool _adj_done; ///< Step_Adjust ran since last Errors.
    int  _steps;    ///< active_len captured by the current Step_Forward.
} g_elman_t;

// -----------------------------------------------------------------------------
// SECTION: public API

/**
 * @brief Bind an Elman layer object's function pointers and reset its state.
 *
 * Must be called exactly once before Create/Destroy (or again after Destroy);
 * re-binding a live object is unsupported. Clears all configuration, buffer
 * views, safety/step-order flags and restores default learning settings
 * (lr_decay = 1.0, lr_multiplier = 1.0).
 *
 * @param[in,out] self  Elman layer object to link. NULL is tolerated (no-op).
 */
extern void g_elman_vtable(g_elman_t *self);

#endif // G_ELMAN_H

// -----------------------------------------------------------------------------
// End of File
