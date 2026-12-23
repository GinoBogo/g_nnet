/**
 * @file data_writer.h
 *
 * @brief Simple text writer for comma-separated float values and remarks.
 *        Writes vectors and matrices as text files, with optional '#' remark lines.
 *
 * @date April, 2025
 * @author Gino Francesco Bogo
 * @copyright Copyright (c) 2025 Gino Francesco Bogo. MIT License.
 * @version 1.0.0
 */

#ifndef DATA_WRITER_H
#define DATA_WRITER_H

#include <stdbool.h> // bool
#include <stdio.h>   // FILE

#include "g_container.h" // f_vector_t, f_matrix_t

// -----------------------------------------------------------------------------
// SECTION: public API

/**
 * @brief Open a text file for writing.
 *
 * Creates or truncates the file.
 *
 * @param[in] filename  Path to the file to open; must be non-NULL.
 * @return Open stream, or NULL if @p filename is NULL or the file cannot be
 *         opened. Prints an error message on failure.
 */
FILE *data_writer_open(const char *filename);

/**
 * @brief Close a file and clear the caller's handle.
 *
 * NULL and @c *file == NULL are tolerated (no-op). Sets @c *file to NULL after
 * closing.
 *
 * @param[in,out] file  Pointer to the file handle to close.
 */
void data_writer_close(FILE **file);

/**
 * @brief Write one '#' remark line.
 *
 * @param[in,out] file    Open file to write to.
 * @param[in]     remark  Remark text; must be non-NULL.
 * @return true on success; false on invalid arguments or write failure.
 */
bool data_writer_next_remark(FILE *file, const char *remark);

/**
 * @brief Write one record of comma-separated floats on a single line.
 *
 * Values use the `%14.6e` format, are separated by commas, and end with a
 * newline.
 *
 * @param[in,out] file        Open file to write to.
 * @param[in]     values      Values to write; must be non-NULL.
 * @param[in]     values_len  Number of values to write; must be > 0.
 * @return true on success; false on invalid arguments or write failure.
 */
bool data_writer_next_values(FILE *file, float *values, int values_len);

/**
 * @brief Write one vector record (a single line of floats).
 *
 * @param[in,out] file    Open file to write to.
 * @param[in]     vector  Vector view; @c ptr holds the values and @c len is the
 *                        count to write.
 * @return true on success; false on invalid arguments or write failure.
 */
bool data_writer_next_vector(FILE *file, f_vector_t *vector);

/**
 * @brief Write one matrix record (@c row lines of floats).
 *
 * @param[in,out] file    Open file to write to.
 * @param[in]     matrix  Matrix view; @c row and @c col define the count to
 *                        write.
 * @return true on success; false on invalid arguments or write failure.
 */
bool data_writer_next_matrix(FILE *file, f_matrix_t *matrix);

#endif // DATA_WRITER_H

// -----------------------------------------------------------------------------
// End of File
