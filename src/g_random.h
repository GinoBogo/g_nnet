/**
 * @file g_random.h
 *
 * @brief Global 32-bit pseudo-random generator (xoshiro256**) used for weight
 *        initialization.
 *
 * @date April, 2025
 * @author Gino Francesco Bogo
 * @copyright Copyright (c) 2025 Gino Francesco Bogo. MIT License.
 * @version 1.0.0
 */

#ifndef G_RANDOM_H
#define G_RANDOM_H

#include <stdint.h> // uint32_t

// -----------------------------------------------------------------------------
// SECTION: public API

/**
 * @brief Seed the global pseudo-random generator.
 *
 * Expands @p seed into the full generator state with splitmix64 and discards
 * the first 16 outputs so early values are well distributed. Seed 0 is valid
 * and does not produce a degenerate stream.
 *
 * @param[in] seed  Initial seed value.
 *
 * @note The generator state is process-wide global state, shared by all callers
 *       and not thread-safe. Use one generator per thread (thread-local state)
 *       or serialize calls with a mutex.
 */
void g_random_seed(uint32_t seed);

/**
 * @brief Return the next pseudo-random 32-bit unsigned integer.
 *
 * Advances the global xoshiro256** state by one step and returns the upper 32
 * bits of the 64-bit result.
 *
 * @return The next 32-bit pseudo-random value.
 *
 * @note Not thread-safe or reentrant (single global state).
 */
uint32_t g_random_next(void);

/**
 * @brief Return a uniformly distributed float in [min, max).
 *
 * Uses the top 24 bits of the next generator output, which map exactly onto
 * float precision.
 *
 * @param[in] min  Lower bound (inclusive).
 * @param[in] max  Upper bound (exclusive).
 * @return A random value in [min, max); returns @p min if @p min >= @p max.
 */
float g_random_range(float min, float max);

#endif // G_RANDOM_H

// -----------------------------------------------------------------------------
// End of File
