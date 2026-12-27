#!/usr/bin/env python3

"""
@file sine_forecast_dataset.py

@brief Generate a sine-wave one-step-ahead forecasting dataset.

@date December, 2026
@author Gino Francesco Bogo
@copyright Copyright (c) 2026 Gino Francesco Bogo. MIT License.
@version 1.0.0
"""

import argparse
import math
import random
from pathlib import Path

# -----------------------------------------------------------------------------
# Dataset generation
# -----------------------------------------------------------------------------

SEQUENCE_LENGTH = 16


def generate_sequence(length, period, noise_max, rng):
    """Generate a continuous sine sequence with optional uniform noise.

    Args:
        length: Number of samples to generate.
        period: Number of samples per sine cycle.
        noise_max: Maximum absolute uniform noise added to each sample.
        rng: Seeded random number generator.

    Returns:
        A list of generated sample values.
    """
    sequence = [math.sin(2.0 * math.pi * n / period) for n in range(length)]

    if noise_max > 0.0:
        for i in range(length):
            sequence[i] += rng.uniform(-noise_max, noise_max)

    return sequence


def build_windows(sequence, window_count, stride, seq_len=SEQUENCE_LENGTH):
    """Split a sequence into input/target windows.

    Each input row is ``sequence[t .. t+seq_len-1]`` and the matching target
    row is ``sequence[t+1 .. t+seq_len]``.

    Args:
        sequence: Source sample values.
        window_count: Number of windows to produce.
        stride: Step between consecutive window starts.
        seq_len: Number of time steps per window.

    Returns:
        A tuple of input rows and target rows.
    """
    inputs = []
    outputs = []

    for i in range(window_count):
        start = i * stride
        inputs.append(sequence[start : start + seq_len])
        outputs.append(sequence[start + 1 : start + seq_len + 1])

    return inputs, outputs


def generate_datasets(
    train_windows,
    valid_windows,
    stride,
    period,
    noise_max,
    rng,
    seq_len=SEQUENCE_LENGTH,
):
    """Generate disjoint training and clean validation window sets.

    The training sequence is the first segment of the waveform (with optional
    noise); the validation sequence starts immediately after it and uses clean
    sine values.

    Args:
        train_windows: Number of training windows.
        valid_windows: Number of validation windows.
        stride: Step between consecutive window starts.
        period: Number of samples per sine cycle.
        noise_max: Maximum absolute uniform noise for the training waveform.
        rng: Seeded random number generator.
        seq_len: Number of time steps per window.

    Returns:
        A tuple ``(train_inputs, train_outputs, valid_inputs, valid_outputs)``.
    """
    train_length = (train_windows - 1) * stride + seq_len + 1
    valid_length = (valid_windows - 1) * stride + seq_len + 1
    full_sequence = generate_sequence(train_length + valid_length, period, 0.0, rng)

    if noise_max > 0.0:
        for i in range(train_length):
            full_sequence[i] += rng.uniform(-noise_max, noise_max)

    train_sequence = full_sequence[:train_length]
    valid_sequence = full_sequence[train_length:]

    train_inputs, train_outputs = build_windows(
        train_sequence, train_windows, stride, seq_len
    )
    valid_inputs, valid_outputs = build_windows(
        valid_sequence, valid_windows, stride, seq_len
    )

    return train_inputs, train_outputs, valid_inputs, valid_outputs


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
            "Generate a sine-wave forecasting dataset. Each sample contains a "
            "16-step input window and its shifted 16-step target window."
        )
    )
    parser.add_argument(
        "--train-windows",
        type=int,
        default=512,
        help="Number of training windows (default: 512)",
    )
    parser.add_argument(
        "--valid-windows",
        type=int,
        default=128,
        help="Number of validation windows (default: 128)",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Step between consecutive window starts (default: 1)",
    )
    parser.add_argument(
        "--period",
        type=int,
        default=32,
        help="Number of samples per sine cycle (default: 32)",
    )
    parser.add_argument(
        "--noise-max",
        type=float,
        default=0.0,
        help="Maximum training noise, 0.0 <= value < 0.5 (default: 0.0)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--dataset-file",
        default="sine_dataset.set1",
        help="Training dataset filename (default: sine_dataset.set1)",
    )
    parser.add_argument(
        "--outputs-file",
        default="sine_outputs.set1",
        help="Training outputs filename (default: sine_outputs.set1)",
    )
    parser.add_argument(
        "--test-dataset-file",
        default="sine_dataset.set2",
        help="Validation dataset filename (default: sine_dataset.set2)",
    )
    parser.add_argument(
        "--test-outputs-file",
        default="sine_outputs.set2",
        help="Validation outputs filename (default: sine_outputs.set2)",
    )
    args = parser.parse_args()

    if args.train_windows <= 0:
        parser.error("--train-windows must be a positive integer")
    if args.valid_windows <= 0:
        parser.error("--valid-windows must be a positive integer")
    if args.stride <= 0:
        parser.error("--stride must be a positive integer")
    if args.period <= 0:
        parser.error("--period must be a positive integer")
    if not (0.0 <= args.noise_max < 0.5):
        parser.error("--noise-max must be in [0.0, 0.5)")

    rng = random.Random(args.seed)

    train_inputs, train_outputs, valid_inputs, valid_outputs = generate_datasets(
        args.train_windows,
        args.valid_windows,
        args.stride,
        args.period,
        args.noise_max,
        rng,
    )

    print("\n")
    print(" =========================================")
    print("  Sine Forecast Dataset Generator")
    print(" =========================================")
    print("\n")
    print(" Each sample contains 16 input values x[t..t+15] and 16")
    print(" target values x[t+1..t+16] from a sine wave:")
    print(f" x[n] = sin(2 * pi * n / {args.period})")
    print("\n")
    print(" Generating files...")

    save_dataset(train_inputs, train_outputs, args.dataset_file, args.outputs_file)
    save_dataset(
        valid_inputs, valid_outputs, args.test_dataset_file, args.test_outputs_file
    )

    print("\n")
    print(" Files generated successfully!")
    print(f" Training set: {len(train_inputs)} samples")
    print(f" - dataset file: {args.dataset_file}")
    print(f" - outputs file: {args.outputs_file}")
    print(f" Validation set: {len(valid_inputs)} samples")
    print(f" - dataset file: {args.test_dataset_file}")
    print(f" - outputs file: {args.test_outputs_file}")


if __name__ == "__main__":
    main()
