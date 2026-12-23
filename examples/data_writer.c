/**
 * @file data_writer.c
 *
 * @brief Simple text writer for comma-separated float values and remarks.
 *        Writes vectors and matrices as text files, with optional '#' remark lines.
 *
 * @date April, 2025
 * @author Gino Francesco Bogo
 * @copyright Copyright (c) 2025 Gino Francesco Bogo. MIT License.
 * @version 1.0.0
 */

#include "data_writer.h"

#include <errno.h>  // errno
#include <stdio.h>  // FILE, fopen, fclose, fprintf, printf
#include <string.h> // strerror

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
FILE *data_writer_open(const char *filename) {
    if (filename == NULL) {
        printf("[ERROR] Invalid filename\n");
        return NULL;
    }

    FILE *file = fopen(filename, "w");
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
void data_writer_close(FILE **file) {
    if ((file != NULL) && (*file != NULL)) {
        fclose(*file);
        *file = NULL;
    }
}

/**
 * @brief Write one '#' remark line.
 *
 * @param[in,out] file    Open file to write to.
 * @param[in]     remark  Remark text; must be non-NULL.
 * @return true on success; false on invalid arguments or write failure.
 */
bool data_writer_next_remark(FILE *file, const char *remark) {
    if (file == NULL) {
        printf("[ERROR] No file open\n");
        return false;
    }

    if (remark == NULL) {
        printf("[ERROR] Invalid arguments for next remark\n");
        return false;
    }

    return fprintf(file, "# %s\n", remark) > 0;
}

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
bool data_writer_next_values(FILE *file, float *values, int values_len) {
    if (file == NULL) {
        printf("[ERROR] No file open\n");
        return false;
    }

    if ((values == NULL) || (values_len <= 0)) {
        printf("[ERROR] Invalid arguments for next values\n");
        return false;
    }

    for (int i = 0; i < values_len; ++i) {
        if (fprintf(file, "%14.6e", values[i]) < 0) {
            return false;
        }

        if (i < values_len - 1) {
            if (fprintf(file, ",") < 0) {
                return false;
            }
        }
    }

    if (fprintf(file, "\n") < 0) {
        return false;
    }

    return true;
}

/**
 * @brief Write one vector record (a single line of floats).
 *
 * @param[in,out] file    Open file to write to.
 * @param[in]     vector  Vector view; @c ptr holds the values and @c len is the
 *                        count to write.
 * @return true on success; false on invalid arguments or write failure.
 */
bool data_writer_next_vector(FILE *file, f_vector_t *vector) {
    if (file == NULL) {
        printf("[ERROR] No file open\n");
        return false;
    }

    if ((vector == NULL) || (vector->len <= 0)) {
        printf("[ERROR] Invalid arguments for next vector\n");
        return false;
    }

    return data_writer_next_values(file, vector->ptr, vector->len);
}

/**
 * @brief Write one matrix record (@c row lines of floats).
 *
 * @param[in,out] file    Open file to write to.
 * @param[in]     matrix  Matrix view; @c row and @c col define the count to
 *                        write.
 * @return true on success; false on invalid arguments or write failure.
 */
bool data_writer_next_matrix(FILE *file, f_matrix_t *matrix) {
    if (file == NULL) {
        printf("[ERROR] No file open\n");
        return false;
    }

    if ((matrix == NULL) || (matrix->row <= 0) || (matrix->col <= 0)) {
        printf("[ERROR] Invalid arguments for next matrix\n");
        return false;
    }

    for (int i = 0; i < matrix->row; ++i) {
        if (!data_writer_next_values(file, f_matrix_row(matrix, i), matrix->col)) {
            return false;
        }
    }

    return true;
}

// -----------------------------------------------------------------------------
// End of File
