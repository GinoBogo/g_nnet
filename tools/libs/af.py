# @file af.py
#
# @brief Activation and AF-args helpers shared by layout generators.
#
# @date December, 2026
# @author Gino Francesco Bogo
# @copyright Copyright (c) 2026 Gino Francesco Bogo. MIT License.
# @version 1.0.0

"""Activation and AF-args helpers shared by layout generators."""

from __future__ import annotations

import json
import math

AF_ARGS_EDITABLE = {"LEAKY_RELU", "ELU", "PRELU"}

AF_ARGS_INIT = {
    "LINEAR": ("{0.0f}", 1),
    "TANH": ("{0.0f}", 1),
    "RELU": ("{0.0f}", 1),
    "LEAKY_RELU": ("{0.01f}", 1),
    "PRELU": ("{0.01f}", 1),
    "SWISH": ("{0.01f}", 1),
    "ELU": ("{0.01f}", 1),
    "SOFTPLUS": ("{0.0f}", 1),
    "GELU": ("{0.0f}", 1),
    "HARD_SWISH": ("{0.0f}", 1),
    "SIGMOID": ("{0.0f}", 1),
    "SOFTMAX": ("{0.0f, 0.0f}", 2),
}


def default_output_activation(task, n_outputs):
    """Return the default output activation for the task and output count."""
    if task == "classification":
        return "SOFTMAX" if n_outputs > 1 else "SIGMOID"
    return "LINEAR"


def recommend_loss(activations, task="classification", explicit_loss=None):
    """Return the recommended loss for the activations and task."""
    if explicit_loss:
        return explicit_loss
    if activations and str(activations[-1]).upper() == "SOFTMAX":
        return "LOSS_CROSS_ENTROPY"
    if (
        task == "classification"
        and activations
        and str(activations[-1]).upper() == "SIGMOID"
    ):
        return "LOSS_MSE"
    return "LOSS_MSE"


def default_af_args(act, neurons):
    """Return the default AF args list for an activation and layer size."""
    if act == "PRELU":
        return [0.01] * neurons
    init, _ = AF_ARGS_INIT.get(act, ("{0.0f}", 1))
    inner = init.strip("{}")
    return [float(x.strip().removesuffix("f")) for x in inner.split(",")]


def af_args_editable(act):
    """Return True when AF args are a meaningful user parameter."""
    return act in AF_ARGS_EDITABLE


def format_af_args(values):
    """Format AF args as a comma-separated string for UI/CLI display."""
    return ", ".join(format(v, ".6g") for v in values)


def parse_af_args_text(text, act, neurons, label):
    """Parse a comma-separated AF args string for one layer."""
    raw = str(text).strip()
    if not raw or raw.lower() == "default":
        return default_af_args(act, neurons)
    parts = [p for p in raw.replace(";", ",").split(",") if p.strip()]
    if not parts:
        raise ValueError(f"{label}: AF args must list at least one number.")
    values = []
    for part in parts:
        try:
            value = float(part.strip())
        except ValueError as exc:
            raise ValueError(f"{label}: AF args must be numbers.") from exc
        if not math.isfinite(value):
            raise ValueError(f"{label}: AF args must be finite numbers.")
        values.append(value)
    _validate_af_args_values(values, act, neurons, label)
    return values


def _validate_af_args_values(values, act, neurons, label):
    """Validate AF args length/values for one layer."""
    if not values:
        raise ValueError(f"{label}: AF args must list at least one number.")
    if act == "PRELU" and len(values) != neurons:
        raise ValueError(
            f"{label}: PRELU needs {neurons} AF args (one per neuron), got {len(values)}."
        )
    if act == "SOFTMAX" and len(values) < 2:
        raise ValueError(f"{label}: SOFTMAX needs at least 2 AF args.")


def _coerce_float(value):
    """Coerce a value to a finite float, or return None."""
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def normalize_af_args(af_args, activations, layers, label_prefix="Layer", count_name="hidden+output layers"):
    """Validate and normalize AF args for hidden/output layers."""
    n_pages = len(activations)
    if af_args is None:
        return [
            default_af_args(act, layers[i + 1]) for i, act in enumerate(activations)
        ]
    if not isinstance(af_args, list) or len(af_args) != n_pages:
        raise ValueError(f"AF args count must match {count_name}.")
    out = []
    for i, (act, item) in enumerate(zip(activations, af_args), 1):
        neurons = layers[i]
        label = f"{label_prefix} {i} ({act})"
        if not isinstance(item, list) or not item:
            raise ValueError(f"{label}: AF args must be a non-empty list of numbers.")
        values = []
        for value in item:
            number = _coerce_float(value)
            if number is None:
                raise ValueError(f"{label}: AF args must be finite numbers.")
            values.append(number)
        _validate_af_args_values(values, act, neurons, label)
        out.append(values)
    return out


def parse_af_args_spec(text, activations, layers, label_prefix="Layer", count_name="hidden+output layers"):
    """Parse --af-args from JSON or ';'/' ,' separated layer values."""
    raw = text.strip()
    if raw.startswith("["):
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"--af-args is not valid JSON: {exc}") from exc
        return normalize_af_args(data, activations, layers, label_prefix=label_prefix, count_name=count_name)
    segments = raw.split(";")
    if len(segments) != len(activations):
        raise ValueError(
            f"--af-args needs {len(activations)} layer entries separated by ';'."
        )
    values = []
    for i, (seg, act) in enumerate(zip(segments, activations), 1):
        neurons = layers[i]
        values.append(
            parse_af_args_text(seg, act, neurons, f"{label_prefix} {i} ({act})")
        )
    return values

# -----------------------------------------------------------------------------
# End of File
