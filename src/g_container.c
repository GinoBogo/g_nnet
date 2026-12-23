/**
 * @file g_container.c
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

#include "g_container.h"

#include <stdbool.h> // bool
#include <stddef.h>  // NULL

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
float *f_matrix_row(const f_matrix_t *mat, int row) {
    float *rvalue = NULL;

    if ((mat != NULL) && (mat->ptr != NULL)) {
        const bool chk_1 = row >= 0;
        const bool chk_2 = mat->row > row;
        const bool chk_3 = mat->col > 0;

        if (chk_1 && chk_2 && chk_3) {
            rvalue = mat->ptr + (row * mat->col);
        }
    }

    return rvalue;
}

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
float *f_matrix_at(const f_matrix_t *mat, int row, int col) {
    float *rvalue = NULL;

    if ((mat != NULL) && (mat->ptr != NULL)) {
        const bool chk_1 = row >= 0 && col >= 0;
        const bool chk_2 = mat->row > row;
        const bool chk_3 = mat->col > col;

        if (chk_1 && chk_2 && chk_3) {
            rvalue = mat->ptr + (row * mat->col + col);
        }
    }

    return rvalue;
}

/**
 * @brief Return the number of elements in a tensor.
 *
 * @param[in] ten  Tensor to measure; must have a non-NULL @c ptr.
 * @return @c c * h * w, or 0 if @p ten or @c ten->ptr is NULL, or any
 *         dimension is not positive.
 */
int f_tensor_len(const f_tensor_t *ten) {
    int rvalue = 0;

    if ((ten != NULL) && (ten->ptr != NULL)) {
        if ((ten->c > 0) && (ten->h > 0) && (ten->w > 0)) {
            rvalue = ten->c * ten->h * ten->w;
        }
    }

    return rvalue;
}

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
float *f_tensor_at(const f_tensor_t *ten, int ch, int y, int x) {
    float *rvalue = NULL;

    if ((ten != NULL) && (ten->ptr != NULL)) {
        const bool chk_1 = (ten->c > 0) && (ten->h > 0) && (ten->w > 0);
        const bool chk_2 = (ch >= 0) && (y >= 0) && (x >= 0);
        const bool chk_3 = (ch < ten->c) && (y < ten->h) && (x < ten->w);

        if (chk_1 && chk_2 && chk_3) {
            rvalue = ten->ptr + ((ch * ten->h + y) * ten->w + x);
        }
    }

    return rvalue;
}

// -----------------------------------------------------------------------------
// End of File
