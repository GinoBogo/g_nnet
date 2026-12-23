/**
 * @file g_container.h
 *
 * @brief Plain float data containers shared by all modules: float vectors,
 *        row-major matrices, feature-map tensors, and the indexing helpers
 *        for them.
 *
 * @date April, 2025
 * @author Gino Francesco Bogo
 * @copyright Copyright (c) 2025 Gino Francesco Bogo. MIT License.
 * @version 1.0.0
 */

#ifndef G_CONTAINER_H
#define G_CONTAINER_H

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

#endif // G_CONTAINER_H

// -----------------------------------------------------------------------------
// End of File
