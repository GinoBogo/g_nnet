/**
 * @file data_reader.c
 *
 * @brief Simple text reader for comma-separated float values.
 *        Reads vectors and matrices from text files, skipping '#' comment lines.
 *
 * @date April, 2025
 * @author Gino Francesco Bogo
 * @copyright Copyright (c) 2025 Gino Francesco Bogo. MIT License.
 * @version 1.0.0
 */

#include "data_reader.h"

#include <ctype.h>  // isdigit
#include <errno.h>  // errno
#include <stdio.h>  // FILE, fopen, fclose, fscanf, fgetc, ungetc, feof, printf
#include <string.h> // strerror

// -----------------------------------------------------------------------------
// SECTION: local helpers

/**
 * @brief Advance the stream to the first character that can start a number.
 *
 * Skips '#' comment lines and any character other than a digit, sign, decimal
 * point, comma or exponent marker.
 *
 * @param[in,out] file  Open file to scan.
 */
static void _skip_invalid_chars(FILE *file) {
    int c;

    while ((c = fgetc(file)) != EOF) {
        // Skip lines that start with '#'
        if (c == '#') {
            while ((c = fgetc(file)) != EOF && c != '\n') {
                // Consume the rest of the line
            }
            continue; // Check the next character after the comment line
        }

        // Check for valid characters
        if (isdigit(c)     //
            || c == '.'    //
            || c == '-'    //
            || c == ','    //
            || c == 'e'    //
            || c == 'E') { //
            ungetc(c, file);
            break;
        }
    }
}

// -----------------------------------------------------------------------------
// SECTION: public API

/**
 * @brief Open a text file for reading.
 *
 * @param[in] filename  Path to the file to open; must be non-NULL.
 * @return Open stream, or NULL if @p filename is NULL or the file cannot be
 *         opened. Prints an error message on failure.
 */
FILE *data_reader_open(const char *filename) {
    if (filename == NULL) {
        printf("[ERROR] Invalid filename\n");
        return NULL;
    }

    FILE *file = fopen(filename, "r");
    if (file == NULL) {
        printf("[ERROR] Unable to open file '%s': %s\n", filename, strerror(errno));
        return NULL;
    }

    return file;
}

/**
 * @brief Close a file and clear the caller's handle.
 *
 * NULL and @c *file == NULL are tolerated (no-op). Sets @c *file to NULL after
 * closing.
 *
 * @param[in,out] file  Pointer to the file handle to close.
 */
void data_reader_close(FILE **file) {
    if ((file != NULL) && (*file != NULL)) {
        fclose(*file);
        *file = NULL;
    }
}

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
bool data_reader_next_values(FILE *file, float *values, int values_len) {
    if (file == NULL) {
        printf("[ERROR] No file open\n");
        return false;
    }

    if ((values == NULL) || (values_len <= 0)) {
        printf("[ERROR] Invalid arguments for next values\n");
        return false;
    }

    _skip_invalid_chars(file);

    int items_read = 0;

    for (int i = 0; i < values_len; ++i) {
        if (fscanf(file, "%f", &values[i]) != 1) {
            break;
        }

        ++items_read;

        if (i < values_len - 1) {
            int c = fgetc(file);

            if ((c != ',') && (c != EOF)) {
                ungetc(c, file);
            }
        }
    }

    if (items_read != values_len) {
        if (!feof(file)) {
            printf("[ERROR] Invalid input format, expected %d values per line\n", values_len);
        }
        return false;
    }

    int c;

    while ((c = fgetc(file)) != EOF && c != '\n') {
        // Do nothing, just consume the characters
    }

    return true;
}

/**
 * @brief Read one vector record (a single line of floats).
 *
 * @param[in,out] file    Open file to read from.
 * @param[in,out] vector  Vector view; @c ptr receives the values and @c len is
 *                        the count to read.
 * @return true on success; false on invalid arguments or a malformed record.
 */
bool data_reader_next_vector(FILE *file, f_vector_t *vector) {
    if (file == NULL) {
        printf("[ERROR] No file open\n");
        return false;
    }

    if ((vector == NULL) || (vector->len <= 0)) {
        printf("[ERROR] Invalid arguments for next vector\n");
        return false;
    }

    return data_reader_next_values(file, vector->ptr, vector->len);
}

/**
 * @brief Read one matrix record (@c row lines of floats).
 *
 * @param[in,out] file    Open file to read from.
 * @param[in,out] matrix  Matrix view; rows receive the values and @c row and
 *                        @c col define the count to read.
 * @return true on success; false on invalid arguments or a malformed record.
 */
bool data_reader_next_matrix(FILE *file, f_matrix_t *matrix) {
    if (file == NULL) {
        printf("[ERROR] No file open\n");
        return false;
    }

    if ((matrix == NULL) || (matrix->row <= 0) || (matrix->col <= 0)) {
        printf("[ERROR] Invalid arguments for next matrix\n");
        return false;
    }

    for (int i = 0; i < matrix->row; ++i) {
        if (!data_reader_next_values(file, f_matrix_row(matrix, i), matrix->col)) {
            return false;
        }
    }

    return true;
}

// -----------------------------------------------------------------------------
// End of File
