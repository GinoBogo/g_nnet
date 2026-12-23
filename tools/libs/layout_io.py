# @file layout_io.py
#
# @brief JSON/layout file helpers shared by layout generators.
#
# @date December, 2026
# @author Gino Francesco Bogo
# @copyright Copyright (c) 2026 Gino Francesco Bogo. MIT License.
# @version 1.0.0

"""JSON/layout file helpers shared by layout generators."""

from __future__ import annotations

import json
import math


def json_int(value):
    """Parse a JSON value as an integer, or return None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def json_float(value):
    """Parse a JSON value as a finite float, or return None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def check_header(data, expected_type, expected_version=1):
    """Validate the layout JSON file type and version."""
    if not isinstance(data, dict):
        raise TypeError("the file must contain a JSON object.")
    kind = data.get("type")
    if kind is not None and kind != expected_type:
        raise ValueError(
            f'this is a "{kind}" file, but this script reads "{expected_type}" files.'
        )
    version = json_int(data.get("version", expected_version))
    if version is None or not 1 <= version <= expected_version:
        raise ValueError(f"unsupported file version {data.get('version')!r}.")


def read_training_keys(data, keys):
    """Read and validate numeric training keys from layout JSON."""
    values = {}
    for key, default, valid, rule in keys:
        value = json_float(data.get(key, default))
        if value is None or not valid(value):
            raise ValueError(f'"{key}" must be {rule}.')
        values[key] = value
    return values


def layout_to_text(data):
    """Serialize a layout dictionary as formatted JSON text."""
    lines = ["{"]
    items = list(data.items())
    for n, (key, value) in enumerate(items):
        comma = "," if n < len(items) - 1 else ""
        if isinstance(value, list) and value and isinstance(value[0], dict):
            lines.append(f"  {json.dumps(key)}: [")
            for j, item in enumerate(value):
                sep = "," if j < len(value) - 1 else ""
                lines.append(f"    {json.dumps(item)}{sep}")
            lines.append(f"  ]{comma}")
        else:
            lines.append(f"  {json.dumps(key)}: {json.dumps(value)}{comma}")
    lines.append("}")
    return "\n".join(lines) + "\n"


def load_layout_file(path, parse_layout_fn):
    """Load and validate a layout JSON file from disk."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except OSError as exc:
        raise ValueError(f"cannot read '{path}': {exc.strerror or exc}") from exc
    except UnicodeDecodeError as exc:
        raise ValueError(f"'{path}' is not a text file.") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"'{path}' is not valid JSON ({exc}).") from exc
    return parse_layout_fn(data)


def save_layout_file(path, data):
    """Write a layout dictionary to a JSON file."""
    with open(path, "w", encoding="utf-8") as f:
        f.write(layout_to_text(data))


def json_numbers(data, key, count, default, valid, rule):
    """Read a fixed-length numeric list from layout JSON."""
    raw = data.get(key)
    if raw is None:
        return [default] * count
    if not isinstance(raw, list) or len(raw) != count:
        raise ValueError(
            f'"{key}" must list {count} numbers (hidden layers, then output).'
        )
    values = []
    for i, item in enumerate(raw, 1):
        number = json_float(item)
        if number is None or not valid(number):
            raise ValueError(f'"{key}" entry {i} must be {rule}.')
        values.append(number)
    return values

# Backward-compatible aliases (scripts historically use underscore names).
_json_int = json_int
_json_float = json_float
_json_numbers = json_numbers
_read_training_keys = read_training_keys
_check_header = check_header

# -----------------------------------------------------------------------------
# End of File
