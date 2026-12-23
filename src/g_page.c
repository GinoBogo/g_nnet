/**
 * @file g_page.c
 *
 * @brief Per-layer pages and page-level data: activation types and settings.
 *        The float vector/matrix/tensor containers live in g_container.h.
 *
 * @date April, 2025
 * @author Gino Francesco Bogo
 * @copyright Copyright (c) 2025 Gino Francesco Bogo. MIT License.
 * @version 1.0.0
 */

#include "g_page.h"

#include <stddef.h> // NULL

// -----------------------------------------------------------------------------
// SECTION: public API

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
void g_page_reset(g_page_t *page) {
    if (page != NULL) {
        page->l_id = -1;
        // forward propagation
        page->x.ptr = NULL;
        page->x.len = 0;
        page->w.ptr = NULL;
        page->w.row = 0;
        page->w.col = 0;
        page->z.ptr = NULL;
        page->z.len = 0;
        page->y.ptr = NULL;
        page->y.len = 0;

        // backward propagation
        page->dy_dz.ptr = NULL;
        page->dy_dz.len = 0;
        page->de_dy.ptr = NULL;
        page->de_dy.len = 0;
        page->lr        = 0.0f;
        page->mse       = 0.0f;

        // momentum / scheduling
        page->velocity.ptr = NULL;
        page->velocity.row = 0;
        page->velocity.col = 0;
        page->momentum     = 0.0f;
        page->lr_base      = 0.0f;

        page->af_type     = UNKNOWN;
        page->af_call     = NULL;
        page->af_args.ptr = NULL;
        page->af_args.len = 0;
    }
}

// -----------------------------------------------------------------------------
// End of File
