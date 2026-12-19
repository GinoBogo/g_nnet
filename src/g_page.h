/**
 * @file g_page.h
 * @brief Plain data containers shared by all modules: float vectors, row-major
 *        matrices, activation types and per-layer pages.
 *
 * @date April, 2025
 *
 * @author Gino Francesco Bogo
 */

#ifndef G_PAGE_H
#define G_PAGE_H

#include "g_act_func.h" // g_act_func_type_t, g_act_func_call_t, g_act_func_args_t

// -----------------------------------------------------------------------------
// SECTION: public types

/**
 * @brief Plain float vector view over caller-owned storage.
 */
typedef struct f_vector_t {
    float *ptr; ///< First element; may be NULL when @c len == 0.
    int    len; ///< Number of elements.
} f_vector_t;

/**
 * @brief Plain row-major matrix view over caller-owned storage.
 */
typedef struct f_matrix_t {
    float *ptr; ///< First element; may be NULL when the matrix is empty.
    int    row; ///< Number of neurons in a layer.
    int    col; ///< Number of weights per neuron.
} f_matrix_t;

/**
 * @brief Plain CHW feature-map container (planar, row-major).
 *
 * Element (channel, row, column) lives at
 * @c ptr[(channel * h + row) * w + column]. The buffer is caller-owned.
 */
typedef struct f_tensor_t {
    float *ptr; ///< First element; may be NULL when the tensor is empty.
    int    c;   ///< Number of channels.
    int    h;   ///< Number of rows.
    int    w;   ///< Number of columns.
} f_tensor_t;

/**
 * @brief Loss function identifier selected on a network.
 */
typedef enum g_loss_type_t {
    LOSS_MSE,          ///< Mean squared error (current default).
    LOSS_CROSS_ENTROPY ///< Cross-entropy; pairs with SOFTMAX output.
} g_loss_type_t;

struct g_page_t; // forward declaration

/**
 * @brief Per-layer page holding the neuron buffers and training state.
 *
 * Buffers are caller-owned views; the page does not allocate or free them.
 * For SOFTMAX pages, @c af_args is layer-owned scratch with @c len >= 2.
 */
typedef struct g_page_t {
    int l_id; ///< Layer index.
    // forward propagation
    f_vector_t x; ///< X[neuron].
    f_matrix_t w; ///< W[layer][neuron].
    f_vector_t z; ///< Z[layer] pre-activation.
    f_vector_t y; ///< Y[layer] activation output.

    // backward propagation
    f_vector_t dy_dz; ///< dY/dZ[layer].
    f_vector_t de_dy; ///< dE/dY[layer].
    float      lr;    ///< Learning rate (adjusted per layer by Step_Adjust).
    float      mse;   ///< Mean squared gradient de_dy (lr heuristic, not loss).

    // momentum / scheduling
    f_matrix_t velocity; ///< Caller-owned momentum buffer, same shape as w; required when momentum > 0, zeroed by Create (may be NULL for
                         ///< momentum 0 / plain SGD).
    float      momentum; ///< Momentum coefficient in [0, 1).
    float      lr_base;  ///< Base learning rate for scheduling; 0 disables the schedule.

    // activation function
    g_act_func_type_t af_type; ///< Activation function identifier.
    g_act_func_call_t af_call; ///< Resolved activation callback.
    g_act_func_args_t af_args; ///< Activation arguments.
} g_page_t;

/**
 * @brief Array of pages.
 */
typedef struct g_pages_t {
    g_page_t *ptr; ///< First page.
    int       len; ///< Number of pages.
} g_pages_t;

// -----------------------------------------------------------------------------
// SECTION: public API

/**
 * @brief Return a pointer to the first element of a matrix row.
 *
 * The matrix is row-major: row @p row starts at @c mat->ptr + row * mat->col.
 * The returned pointer aliases the @c mat->ptr storage and remains valid as
 * long as the caller-owned buffer lives.
 *
 * @param[in] mat  Matrix to index; must have a non-NULL @c ptr.
 * @param[in] row  Zero-based row index.
 * @return Pointer to the row's first element, or NULL if @p mat or @c mat->ptr
 *         is NULL, or @p row is out of range (@c row < 0, @c row >= mat->row,
 *         or @c mat->col <= 0).
 */
extern float *f_matrix_row(const f_matrix_t *mat, int row);

/**
 * @brief Return a pointer to a single matrix element.
 *
 * The matrix is row-major: element (@p row, @p col) lives at @c mat->ptr + row
 * * mat->col + col. The returned pointer aliases the @c mat->ptr storage.
 *
 * @param[in] mat  Matrix to index; must have a non-NULL @c ptr.
 * @param[in] row  Zero-based row index.
 * @param[in] col  Zero-based column index.
 * @return Pointer to the element, or NULL if @p mat or @c mat->ptr is NULL, or
 *         (@p row, @p col) is out of range.
 */
extern float *f_matrix_at(const f_matrix_t *mat, int row, int col);

/**
 * @brief Return the number of elements in a tensor.
 *
 * @param[in] ten  Tensor to measure; must have a non-NULL @c ptr.
 * @return @c c * h * w, or 0 if @p ten or @c ten->ptr is NULL, or any
 *         dimension is not positive.
 */
extern int f_tensor_len(const f_tensor_t *ten);

/**
 * @brief Return a pointer to a single tensor element.
 *
 * Element (@p ch, @p y, @p x) lives at
 * @c ten->ptr + (ch * ten->h + y) * ten->w + x. The returned pointer aliases
 * the @c ten->ptr storage.
 *
 * @param[in] ten  Tensor to index; must have a non-NULL @c ptr.
 * @param[in] ch   Zero-based channel index.
 * @param[in] y    Zero-based row index.
 * @param[in] x    Zero-based column index.
 * @return Pointer to the element, or NULL if @p ten or @c ten->ptr is NULL,
 *         any dimension is not positive, or an index is out of range.
 */
extern float *f_tensor_at(const f_tensor_t *ten, int ch, int y, int x);

/**
 * @brief Reset a page to its empty/invalid state.
 *
 * Sets every buffer pointer to NULL and every length to 0, @c l_id to -1, @c lr
 * and @c mse to 0.0f, and the activation to UNKNOWN with no callback.
 * Caller-owned buffers are neither freed nor zeroed; only the page's view of
 * them is cleared.
 *
 * @param[in,out] page  Page to reset. NULL is tolerated (no-op).
 */
extern void g_page_reset(g_page_t *page);

#endif // G_PAGE_H

// -----------------------------------------------------------------------------
// End of File
