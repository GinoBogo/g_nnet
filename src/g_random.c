/**
 * @file g_random.c
 *
 * @brief Global 32-bit pseudo-random generator (xoshiro256**) used for weight
 *        initialization.
 *
 * @date April, 2025
 * @author Gino Francesco Bogo
 * @copyright Copyright (c) 2025 Gino Francesco Bogo. MIT License.
 * @version 1.0.0
 */

#include "g_random.h"

// Standard xoshiro256** (64-bit state, 32-bit public output).
// Source: https://prng.di.unimi.it/

// -----------------------------------------------------------------------------
// SECTION: local helpers

static uint64_t _state[4] = {0xBAD5EED1062081DEULL, //
                             0xEAD3D6C87F4A7C15ULL, //
                             0x3D627E37A5A5A5A5ULL, //
                             0x1234567887654321ULL};

/**
 * @brief Rotate a 64-bit word left by @p k bits.
 *
 * @param[in] x  Value to rotate.
 * @param[in] k  Rotation amount; precondition 0 < k < 64.
 * @return (@c x << k) | (@c x >> (64 - k)).
 */
static inline uint64_t _rotate_left(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

/**
 * @brief Advance a splitmix64 state by one step and return a mixed word.
 *
 * Used by g_random_seed() to expand a single seed into well-distributed
 * generator state words. Unlike a bare xorshift, seed == 0 does not degenerate
 * to zero.
 *
 * @param[in,out] state  Running seed state; advanced by the golden-ratio
 *                       increment 0x9E3779B97F4A7C15 on each call.
 * @return The next mixed 64-bit word.
 */
static uint64_t _splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);

    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;

    return z ^ (z >> 31);
}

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
void g_random_seed(uint32_t seed) {
    uint64_t s        = (uint64_t)seed;
    int      all_zero = 1;

    for (int i = 0; i < 4; ++i) {
        _state[i] = _splitmix64(&s);

        if (_state[i] != 0u) {
            all_zero = 0;
        }
    }

    if (all_zero) {
        _state[0] = 0x9E3779B97F4A7C15ULL; // xoshiro state must not be all zero
    }

    // Discard the first few values to improve randomness
    for (int i = 0; i < 16; ++i) {
        (void)g_random_next();
    }
}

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
uint32_t g_random_next(void) {
    const uint64_t result = _rotate_left(_state[1] * 5, 7) * 9;
    const uint64_t t      = _state[1] << 17;

    _state[2] ^= _state[0];
    _state[3] ^= _state[1];
    _state[1] ^= _state[2];
    _state[0] ^= _state[3];
    _state[2] ^= t;
    _state[3] = _rotate_left(_state[3], 45);

    return (uint32_t)(result >> 32);
}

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
float g_random_range(float min, float max) {
    if (min >= max)
        return min;

    // Top 24 bits map exactly onto float's mantissa: result is in [min, max).
    const float random = (float)(g_random_next() >> 8) * (1.0f / 16777216.0f);

    return min + (random * (max - min));
}

// -----------------------------------------------------------------------------
// End of File
