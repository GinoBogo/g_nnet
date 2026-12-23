/**
 * @file data_reader.h
 *
 * @brief Simple text reader for comma-separated float values.
 *        Reads vectors and matrices from text files, skipping '#' comment lines.
 *
 * @date April, 2025
 * @author Gino Francesco Bogo
 * @copyright Copyright (c) 2025 Gino Francesco Bogo. MIT License.
 * @version 1.0.0
 */

#ifndef DATA_READER_H
#define DATA_READER_H

#include <stdbool.h> // bool
#include <stdio.h>   // FILE

#include "g_container.h" // f_vector_t, f_matrix_t

// -----------------------------------------------------------------------------
// SECTION: public API

/**
 * @brief Open a text file for reading.
 *
 * @param[in] filename  Path to the file to open; must be non-NULL.
 * @return Open stream, or NULL if @p filename is NULL or the file cannot be
 *         opened. Prints an error message on failure.
 */
FILE *data_reader_open(const char *filename);

/**
 * @brief Close a file and clear the caller's handle.
 *
 * NULL and @c *file == NULL are tolerated (no-op). Sets @c *file to NULL after
 * closing.
 *
 * @param[in,out] file  Pointer to the file handle to close.
 */
void data_reader_close(FILE **file);

/**
 * @brief Read one record of comma-separated floats from a single line.
 *
 * Skips '#' comment lines and any leading characters that cannot start a
 * number. Reads exactly @p values_len values, then discards the remainder of
 * the line.
 *
 * @param[in,out] file        Open file to read from.
 * @param[out]    values      Destination buffer.
 * @param[in]     values_len  Number of values to read; must be > 0.
 * @return true on success; false on invalid arguments, I/O failure or a
 *         malformed record. Prints an error message on failure.
 */
bool data_reader_next_values(FILE *file, float *values, int values_len);

/**
 * @brief Read one vector record (a single line of floats).
 *
 * @param[in,out] file    Open file to read from.
 * @param[in,out] vector  Vector view; @c ptr receives the values and @c len is
 *                        the count to read.
 * @return true on success; false on invalid arguments or a malformed record.
 */
bool data_reader_next_vector(FILE *file, f_vector_t *vector);

/**
 * @brief Read one matrix record (@c row lines of floats).
 *
 * @param[in,out] file    Open file to read from.
 * @param[in,out] matrix  Matrix view; rows receive the values and @c row and
 *                        @c col define the count to read.
 * @return true on success; false on invalid arguments or a malformed record.
 */
bool data_reader_next_matrix(FILE *file, f_matrix_t *matrix);

#endif // DATA_READER_H

// -----------------------------------------------------------------------------
// End of File
