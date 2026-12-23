#!/usr/bin/env python3

"""
@file shapes_dataset.py

@brief Generate a synthetic 8x8 geometric-shapes dataset (train/test CSVs).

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
# Synthetic 8x8 shape images, embedded analytically (no downloads required).
# -----------------------------------------------------------------------------

IMAGE_SIZE = 8
SHAPE_NAMES = ["square", "circle", "cross"]
EDGE_WIDTH = 0.12
CENTER_JITTER = 0.12

# Coordinate of each pixel mapped from [-1.0, 1.0].
PIXEL_COORDS = [
    (i - (IMAGE_SIZE - 1) / 2.0) / ((IMAGE_SIZE - 1) / 2.0) for i in range(IMAGE_SIZE)
]


def clamp(value, low=0.0, high=1.0):
    """Clamp a value to the [low, high] range."""
    return max(low, min(high, value))


def render_shape(shape_id, rng):
    """Render one noisy 8x8 grayscale image and return 64 flattened floats."""
    cx = rng.uniform(-CENTER_JITTER, CENTER_JITTER)
    cy = rng.uniform(-CENTER_JITTER, CENTER_JITTER)

    if shape_id == 0:
        half = rng.uniform(0.50, 0.58)
    elif shape_id == 1:
        radius = rng.uniform(0.36, 0.44)
    else:
        arm_len = rng.uniform(0.50, 0.62)
        bar_half = rng.uniform(0.18, 0.24)

    pixels = []

    for y_coord in PIXEL_COORDS:
        for x_coord in PIXEL_COORDS:
            dx = x_coord - cx
            dy = y_coord - cy

            if shape_id == 0:
                signed = max(abs(dx), abs(dy)) - half
            elif shape_id == 1:
                signed = math.hypot(dx, dy) - radius
            else:
                vertical = max(abs(dx) - bar_half, abs(dy) - arm_len)
                horizontal = max(abs(dx) - arm_len, abs(dy) - bar_half)
                signed = min(vertical, horizontal)

            pixels.append(clamp(0.5 - signed / EDGE_WIDTH))

    return pixels


def add_noise(pixels, noise_max, rng):
    """Add uniform pixel noise and clip the result to [0.0, 1.0]."""
    return [clamp(p + rng.uniform(-noise_max, noise_max)) for p in pixels]


def encode_label(label):
    """One-hot encode a shape index for the 3-neuron output layer."""
    output = [0] * len(SHAPE_NAMES)
    output[label] = 1
    return output


def generate_dataset(size, noise_max, rng):
    """Generate a class-balanced dataset of noisy shape images."""
    inputs = []
    outputs = []

    order = [i % len(SHAPE_NAMES) for i in range(size)]
    rng.shuffle(order)

    for label in order:
        pixels = render_shape(label, rng)
        inputs.append(add_noise(pixels, noise_max, rng))
        outputs.append(encode_label(label))

    return inputs, outputs


def save_dataset(inputs, outputs, dataset_file, outputs_file):
    """Save the generated samples to files."""
    Path(dataset_file).parent.mkdir(parents=True, exist_ok=True)
    Path(outputs_file).parent.mkdir(parents=True, exist_ok=True)

    with open(dataset_file, "w") as f:
        f.writelines(", ".join(f"{x:.4f}" for x in sample) + "\n" for sample in inputs)

    with open(outputs_file, "w") as f:
        f.writelines(", ".join(map(str, sample)) + "\n" for sample in outputs)


def get_input(prompt, default=None, validate=None):
    """Get user input with validation and default value."""
    while True:
        try:
            value = input(prompt)
            if not value and default is not None:
                return default
            value = validate(value) if validate else value
            return value
        except (ValueError, TypeError) as e:
            print(f"Error: {e}")


def validate_positive_int(value):
    """Validate that a value is a positive integer."""
    value = int(value)
    if value <= 0:
        raise ValueError("Value must be a positive integer")
    return value


def validate_float_range(value, min_val=0.0, max_val=0.5):
    """Validate that a float is within a specified range."""
    value = float(value)
    if not (min_val <= value < max_val):
        raise ValueError(f"Value must be in the range [{min_val}, {max_val})")
    return value


def main():
    parser = argparse.ArgumentParser(
        description="Generate a synthetic 8x8 shape dataset. Missing size or noise values are prompted for interactively."
    )
    parser.add_argument("--size", type=int, help="Training dataset size")
    parser.add_argument(
        "--noise-max",
        type=float,
        help="Maximum training pixel noise, 0.0 <= value < 0.5",
    )
    parser.add_argument(
        "--test-size",
        type=int,
        default=300,
        help="Validation dataset size (default: 300)",
    )
    parser.add_argument(
        "--test-noise-max",
        type=float,
        default=0.05,
        help="Maximum validation pixel noise (default: 0.05)",
    )
    parser.add_argument(
        "--dataset-file",
        default="cnn_dataset.set1",
        help="Training dataset filename (default: cnn_dataset.set1)",
    )
    parser.add_argument(
        "--outputs-file",
        default="cnn_outputs.set1",
        help="Training outputs filename (default: cnn_outputs.set1)",
    )
    parser.add_argument(
        "--test-dataset-file",
        default="cnn_dataset.set2",
        help="Validation dataset filename (default: cnn_dataset.set2)",
    )
    parser.add_argument(
        "--test-outputs-file",
        default="cnn_outputs.set2",
        help="Validation outputs filename (default: cnn_outputs.set2)",
    )
    parser.add_argument("--seed", type=int, help="Random seed (default: current time)")
    args = parser.parse_args()

    if args.size is not None and args.size <= 0:
        parser.error("--size must be a positive integer")
    if args.noise_max is not None and not (0.0 <= args.noise_max < 0.5):
        parser.error("--noise-max must be in [0.0, 0.5)")
    if args.test_size <= 0:
        parser.error("--test-size must be a positive integer")
    if not (0.0 <= args.test_noise_max < 0.5):
        parser.error("--test-noise-max must be in [0.0, 0.5)")

    seed = args.seed if args.seed is not None else int(time.time())
    train_rng = random.Random(seed)
    test_rng = random.Random(seed + 1)

    print("\n")
    print(" ===================================")
    print("  Synthetic Shapes Dataset Generator")
    print(" ===================================")
    print("\n")
    print(" This script generates 8x8 grayscale images of three shapes: square,")
    print(" circle and cross. Inputs are flattened to 64 values; outputs are")
    print(" one-hot encoded class labels.")
    print("\n")
    print(" Classes: square, circle, cross")
    print("\n")

    print(" Parameters:")
    print(" ----------")
    size = (
        args.size
        if args.size is not None
        else get_input(
            " Enter training dataset size (positive integer): ",
            validate=validate_positive_int,
        )
    )
    noise_max = (
        args.noise_max
        if args.noise_max is not None
        else get_input(
            " Enter maximum training pixel noise (0.0 <= value < 0.5) (default: 0.08): ",
            default="0.08",
            validate=lambda x: validate_float_range(x, 0.0, 0.5),
        )
    )

    print("\n")
    print(" Generating files...")

    train_inputs, train_outputs = generate_dataset(size, noise_max, train_rng)
    test_inputs, test_outputs = generate_dataset(
        args.test_size, args.test_noise_max, test_rng
    )

    save_dataset(train_inputs, train_outputs, args.dataset_file, args.outputs_file)
    save_dataset(
        test_inputs, test_outputs, args.test_dataset_file, args.test_outputs_file
    )

    print("\n")
    print(" Files generated successfully!")
    print(f" Training set: {size} samples")
    print(f" - dataset file: {args.dataset_file}")
    print(f" - outputs file: {args.outputs_file}")
    print(f" Validation set: {args.test_size} samples")
    print(f" - dataset file: {args.test_dataset_file}")
    print(f" - outputs file: {args.test_outputs_file}")


if __name__ == "__main__":
    main()

# -----------------------------------------------------------------------------
# End of File
