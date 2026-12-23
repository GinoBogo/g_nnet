#!/usr/bin/env python3

"""
@file wave_surface_dataset.py

@brief Generate a damped 2D wave-surface regression dataset (train/test CSVs).

@date December, 2026
@author Gino Francesco Bogo
@copyright Copyright (c) 2026 Gino Francesco Bogo. MIT License.
@version 1.0.0
"""

import argparse
import math
import random
import time
from pathlib import Path

# -----------------------------------------------------------------------------
# Damped 2D wave surface, embedded analytically (no downloads required).
# -----------------------------------------------------------------------------

DOMAIN_MIN = -1.0
DOMAIN_MAX = 1.0
FREQUENCY = 3.0
DECAY = 0.5


def wave_surface(x, y):
    """Evaluate the damped 2D wave surface.

    Args:
        x: First input coordinate in [DOMAIN_MIN, DOMAIN_MAX].
        y: Second input coordinate in [DOMAIN_MIN, DOMAIN_MAX].

    Returns:
        The scalar target value before optional noise.
    """
    radius_sq = x * x + y * y
    return (
        math.sin(FREQUENCY * x) * math.cos(FREQUENCY * y) * math.exp(-DECAY * radius_sq)
    )


def generate_training_dataset(size, noise_max, rng):
    """Generate random input points and optionally noisy target values.

    Args:
        size: Number of training samples to generate.
        noise_max: Maximum absolute uniform target noise.
        rng: Seeded random number generator.

    Returns:
        A tuple of input rows and target rows.
    """
    inputs = []
    outputs = []

    for _ in range(size):
        x = rng.uniform(DOMAIN_MIN, DOMAIN_MAX)
        y = rng.uniform(DOMAIN_MIN, DOMAIN_MAX)
        target = wave_surface(x, y)

        if noise_max > 0.0:
            target += rng.uniform(-noise_max, noise_max)

        inputs.append([x, y])
        outputs.append([target])

    return inputs, outputs


def generate_grid_dataset(grid_size):
    """Generate a clean rectangular grid covering the input domain.

    Args:
        grid_size: Number of grid points along each axis.

    Returns:
        A tuple of input rows and target rows ordered with x varying fastest.
    """
    inputs = []
    outputs = []

    span = DOMAIN_MAX - DOMAIN_MIN
    denominator = float(grid_size - 1)

    for iy in range(grid_size):
        y = DOMAIN_MIN + span * iy / denominator

        for ix in range(grid_size):
            x = DOMAIN_MIN + span * ix / denominator
            inputs.append([x, y])
            outputs.append([wave_surface(x, y)])

    return inputs, outputs


def save_dataset(inputs, outputs, dataset_file, outputs_file):
    """Write input and target rows to comma-separated text files.

    Args:
        inputs: List of input rows.
        outputs: List of target rows.
        dataset_file: Destination path for the input samples.
        outputs_file: Destination path for the target outputs.
    """
    Path(dataset_file).parent.mkdir(parents=True, exist_ok=True)
    Path(outputs_file).parent.mkdir(parents=True, exist_ok=True)

    with open(dataset_file, "w") as f:
        f.writelines(", ".join(f"{x:.6f}" for x in sample) + "\n" for sample in inputs)

    with open(outputs_file, "w") as f:
        f.writelines(", ".join(f"{x:.6f}" for x in sample) + "\n" for sample in outputs)


def main():
    """Parse arguments, generate the datasets, and write the output files."""
    parser = argparse.ArgumentParser(
        description=(
            "Generate a 2D wave-surface dataset. A missing size is prompted "
            "for interactively."
        )
    )
    parser.add_argument("--size", type=int, help="Training dataset size")
    parser.add_argument(
        "--grid-size",
        type=int,
        default=41,
        help="Validation grid size per axis (default: 41)",
    )
    parser.add_argument(
        "--noise-max",
        type=float,
        default=0.0,
        help="Maximum target noise, 0.0 <= value < 0.5 (default: 0.0)",
    )
    parser.add_argument(
        "--dataset-file",
        default="mlp_dataset.set1",
        help="Training dataset filename (default: mlp_dataset.set1)",
    )
    parser.add_argument(
        "--outputs-file",
        default="mlp_outputs.set1",
        help="Training outputs filename (default: mlp_outputs.set1)",
    )
    parser.add_argument(
        "--test-dataset-file",
        default="mlp_dataset.set2",
        help="Validation dataset filename (default: mlp_dataset.set2)",
    )
    parser.add_argument(
        "--test-outputs-file",
        default="mlp_outputs.set2",
        help="Validation outputs filename (default: mlp_outputs.set2)",
    )
    parser.add_argument("--seed", type=int, help="Random seed (default: current time)")
    args = parser.parse_args()

    if args.size is not None and args.size <= 0:
        parser.error("--size must be a positive integer")
    if args.grid_size < 2:
        parser.error("--grid-size must be at least 2")
    if not (0.0 <= args.noise_max < 0.5):
        parser.error("--noise-max must be in [0.0, 0.5)")

    size = (
        args.size
        if args.size is not None
        else _get_input(
            " Enter training dataset size (positive integer) (default: 5000): ",
            default="5000",
            validate=_validate_positive_int,
        )
    )

    seed = args.seed if args.seed is not None else int(time.time())
    rng = random.Random(seed)

    print("\n")
    print(" ===================================")
    print("  Wave Surface Dataset Generator")
    print(" ===================================")
    print("\n")
    print(" This script generates a regression dataset for the damped 2D")
    print(" wave surface:")
    print(" f(x, y) = sin(3x) * cos(3y) * exp(-0.5 * (x^2 + y^2))")
    print(" over [-1.0, 1.0]^2. Inputs are (x, y); outputs are one scalar.")
    print("\n")
    print(" Generating files...")

    train_inputs, train_outputs = generate_training_dataset(size, args.noise_max, rng)
    test_inputs, test_outputs = generate_grid_dataset(args.grid_size)

    save_dataset(train_inputs, train_outputs, args.dataset_file, args.outputs_file)
    save_dataset(
        test_inputs, test_outputs, args.test_dataset_file, args.test_outputs_file
    )

    print("\n")
    print(" Files generated successfully!")
    print(f" Training set: {len(train_inputs)} samples")
    print(f" - dataset file: {args.dataset_file}")
    print(f" - outputs file: {args.outputs_file}")
    print(f" Validation set: {len(test_inputs)} samples")
    print(f" - dataset file: {args.test_dataset_file}")
    print(f" - outputs file: {args.test_outputs_file}")


# -----------------------------------------------------------------------------
# Private helpers
# -----------------------------------------------------------------------------


def _get_input(prompt, default=None, validate=None):
    """Prompt until valid input is entered.

    Args:
        prompt: Text displayed to the user.
        default: Value returned for an empty response, if provided.
        validate: Optional converter/validator callable.

    Returns:
        The converted value.
    """
    while True:
        try:
            value = input(prompt)
            if not value and default is not None:
                return default
            return validate(value) if validate else value
        except (ValueError, TypeError) as exc:
            print(f"Error: {exc}")


def _validate_positive_int(value):
    """Validate that a value is a positive integer.

    Args:
        value: Raw input string to convert.

    Returns:
        The parsed positive integer.

    Raises:
        ValueError: If the value is not a positive integer.
    """
    parsed = int(value)
    if parsed <= 0:
        raise ValueError("Value must be a positive integer")
    return parsed


if __name__ == "__main__":
    main()

# -----------------------------------------------------------------------------
# End of File
