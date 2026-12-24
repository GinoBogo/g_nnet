#!/usr/bin/env python3

# /// script
# requires-python = ">=3.9"
# dependencies = [
#     "flet>=1.0,<2",
# ]
# ///

"""
@file generate_rnn_layout.py

@brief Interactive RNN layout/header generator (Flet GUI + CLI).

@date December, 2026
@author Gino Francesco Bogo
@copyright Copyright (c) 2026 Gino Francesco Bogo. MIT License.
@version 1.0.0
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import math
import os
import sys

# Allow running as `python tools/generate_rnn_layout.py` or `./generate_rnn_layout.py`.
sys.path.insert(0, os.path.dirname(__file__))

from libs.af import (
    _validate_af_args_values,
    default_af_args,
    default_output_activation,
    format_af_args,
    parse_af_args_spec,
    parse_af_args_text,
    recommend_loss,
)
from libs.codefmt import (
    clang_format_text,
    write_outputs,
)
from libs.layout_io import (
    _json_float,
    _json_int,
    _json_numbers,
    _read_training_keys,
    check_header,
    load_layout_file,
    save_layout_file,
)
from libs.ui_common import (
    BUTTON_CURSOR,
    FIELD_BOX_H,
    FLET_AVAILABLE,
    MONO,
    SRC_SIZE,
    _ask_activation,
    _ask_choice,
    _ask_float,
    _ask_int,
    _to_float,
    _to_int,
    flet_available,
    ft,
    highlight_c_code,
    make_dropdown,
    make_text_field,
)

# ------------------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------------------

# Generated file names
RNN_HEADER_NAME = "rnn_layout.h"
RNN_SOURCE_NAME = "rnn_layout.c"

# Layout file format
# JSON file that stores / restores the network parameters.
LAYOUT_FILE_TYPE = "rnn-layout"
LAYOUT_FILE_VERSION = 1
DEFAULT_LAYOUT_FILE = "rnn_layout.json"

# Activation functions
ELMAN_HIDDEN_ACTIVATIONS = {
    "LINEAR",
    "TANH",
    "RELU",
    "LEAKY_RELU",
    "SWISH",
    "ELU",
    "SOFTPLUS",
    "GELU",
    "HARD_SWISH",
    "SIGMOID",
}
ELMAN_OUTPUT_ACTIVATIONS = ELMAN_HIDDEN_ACTIVATIONS | {"SOFTMAX"}
DENSE_ACTIVATIONS = ELMAN_OUTPUT_ACTIVATIONS | {"PRELU"}
HIDDEN_DEFAULT = "TANH"
DENSE_HIDDEN_DEFAULT = "LEAKY_RELU"

# UI limits
MAX_LAYERS = 16
MAX_DENSE = 8
MAX_SIZE = 10000
LARGE_LAYOUT_WARN_BYTES = 8 * 1024 * 1024

# Presets / defaults
PRESETS = {
    "simple": {
        "task": "regression",
        "loss": "auto",
        "seq_len": 16,
        "active_len": 16,
        "momentum": 0.0,
        "lr_decay": 1.0,
        "lr_multiplier": 1.0,
        "layers": [
            {
                "in_size": 1,
                "hidden_size": 8,
                "out_size": 1,
                "act_h": "TANH",
                "act_y": "LINEAR",
                "af_h_args": [0.0],
                "af_y_args": [0.0],
                "lr": 0.01,
                "lr_base": 0.01,
                "lr_decay": 1.0,
                "lr_multiplier": 1.0,
                "momentum": 0.0,
            }
        ],
        "dense": None,
    },
    "stacked": {
        "task": "classification",
        "loss": "auto",
        "seq_len": 8,
        "active_len": 8,
        "momentum": 0.0,
        "lr_decay": 1.0,
        "lr_multiplier": 1.0,
        "layers": [
            {
                "in_size": 4,
                "hidden_size": 8,
                "out_size": 8,
                "act_h": "TANH",
                "act_y": "TANH",
                "af_h_args": [0.0],
                "af_y_args": [0.0],
                "lr": 0.01,
                "lr_base": 0.01,
                "lr_decay": 1.0,
                "lr_multiplier": 1.0,
                "momentum": 0.0,
            },
            {
                "in_size": 8,
                "hidden_size": 8,
                "out_size": 4,
                "act_h": "TANH",
                "act_y": "SOFTMAX",
                "af_h_args": [0.0],
                "af_y_args": [0.0, 0.0],
                "lr": 0.01,
                "lr_base": 0.01,
                "lr_decay": 1.0,
                "lr_multiplier": 1.0,
                "momentum": 0.0,
            },
        ],
        "dense": None,
    },
    "dense": {
        "task": "classification",
        "loss": "auto",
        "seq_len": 8,
        "active_len": 8,
        "momentum": 0.0,
        "lr_decay": 1.0,
        "lr_multiplier": 1.0,
        "layers": [
            {
                "in_size": 3,
                "hidden_size": 8,
                "out_size": 4,
                "act_h": "TANH",
                "act_y": "LINEAR",
                "af_h_args": [0.0],
                "af_y_args": [0.0],
                "lr": 0.01,
                "lr_base": 0.01,
                "lr_decay": 1.0,
                "lr_multiplier": 1.0,
                "momentum": 0.0,
            }
        ],
        "dense": {
            "layers": [32, 16, 3],
            "activations": ["GELU", "SOFTMAX"],
            "learning_rates": [0.005, 0.01],
            "momentums": [0.0, 0.0],
            "lr_bases": [0.005, 0.01],
            "af_args": [[0.0], [0.0, 0.0]],
        },
    },
}

# ------------------------------------------------------------------------------
# C templates
# ------------------------------------------------------------------------------

HEADER_H = """
/**
 * @file rnn_layout.h
 *
 * @brief Generated RNN layout bundle (static buffers and API).
 *
 * @date {date}
 * @author Generated by generate_rnn_layout.py
 * @copyright Copyright (c) {year} Gino Francesco Bogo. MIT License.
 * @version 1.0.0
 */

#ifndef RNN_LAYOUT_H
#define RNN_LAYOUT_H

#include <stdbool.h> // bool

#include <g_rnn.h>

#define SIZEOF(x) ((int)(sizeof(x) / sizeof(x[0])))

#define RNN_LAYER_COUNT {n_layers}
#define RNN_HAS_DENSE {has_dense}
#define RNN_DENSE_PAGE_COUNT {n_dense_pages}
#define RNN_SEQ_LEN {seq_len}
#define RNN_ACTIVE_LEN {active_len}
#define RNN_INPUT_SIZE {input_size}
#define RNN_INPUT_LEN {input_len}
#define RNN_OUTPUT_SIZE {output_size}
#define RNN_OUTPUT_LEN {output_len}

/* Recommended runtime training defaults for the RNN. */
#define RNN_LAYOUT_LOSS_TYPE {loss_type}
#define RNN_LAYOUT_LR_DECAY {lr_decay}f
#define RNN_LAYOUT_LR_MULTIPLIER {lr_multiplier}f

#ifdef __cplusplus
extern "C" {{
#endif

/**
 * @brief Generated RNN layout bundle.
 *
 * Static storage lives in rnn_layout.c. Call rnn_layout_init() once before
 * use and rnn_layout_destroy() afterwards; do not copy the bundle after
 * initialization.
 */
typedef struct rnn_layout_t {{
    g_rnn_t    rnn;              ///< Composite runner.
    g_elman_t  layers[RNN_LAYER_COUNT]; ///< Caller-owned Elman layers.
    g_pages_t  pages;            ///< {{NULL, 0}} in RNN-only mode.
    int        layers_len;       ///< RNN_LAYER_COUNT.
    f_vector_t input;            ///< Layer 0 x view, len RNN_INPUT_LEN.
    f_vector_t target;           ///< Target buffer view, len RNN_OUTPUT_LEN.
}} rnn_layout_t;

/**
 * @brief Initialize the RNN layout bundle.
 *
 * Zero the struct, set layer fields/buffers, wire zero-copy chain aliases,
 * configure the MLP head when present, create layers and RNN, apply
 * training defaults.
 *
 * @param layout pointer to the layout bundle to initialize.
 * @return true on success, false if layout is NULL or creation fails.
 */
bool rnn_layout_init(rnn_layout_t *layout);

/**
 * @brief Destroy the RNN layout bundle.
 *
 * Release the embedded MLP head and each Elman layer, then zero the struct.
 * Safe to call with NULL.
 *
 * @param layout pointer to the layout bundle to destroy (may be NULL).
 */
void rnn_layout_destroy(rnn_layout_t *layout);

/**
 * @brief Apply recommended runtime training defaults for this layout.
 *
 * Sets loss type, LR decay and LR multiplier. Call after rnn_layout_init().
 *
 * @param layout pointer to the layout bundle (may be NULL).
 */
void rnn_layout_apply_training_defaults(rnn_layout_t *layout);

#ifdef __cplusplus
}}
#endif

#endif // RNN_LAYOUT_H

// -----------------------------------------------------------------------------
// End of File
"""

HEADER_C = """
/**
 * @file rnn_layout.c
 *
 * @brief Generated RNN layout bundle (static buffers and API).
 *
 * @date {date}
 * @author Generated by generate_rnn_layout.py
 * @copyright Copyright (c) {year} Gino Francesco Bogo. MIT License.
 * @version 1.0.0
 */

#include "rnn_layout.h"

#include <stddef.h> // NULL
#include <string.h> // memset

{data_arrays}

// -----------------------------------------------------------------------------
// rnn_layout_init
// -----------------------------------------------------------------------------

/**
 * @brief Initialize the RNN layout bundle.
 *
 * @param layout pointer to the layout bundle to initialize.
 * @return true on success, false if layout is NULL or creation fails.
 */
bool rnn_layout_init(rnn_layout_t *layout) {{
    if (layout == NULL) {{
        return false;
    }}

    memset(layout, 0, sizeof(*layout));

    layout->layers_len = RNN_LAYER_COUNT;

{elman_init}

{chain_alias}

{create_layers}

{public_views}

{g_rnn_vtable}

{dense_init}

{composite_fields}

{create_rnn}

{apply_defaults}

    return true;
}}

// -----------------------------------------------------------------------------
// rnn_layout_destroy
// -----------------------------------------------------------------------------

/**
 * @brief Destroy the RNN layout bundle.
 *
 * @param layout pointer to the layout bundle to destroy (may be NULL).
 */
void rnn_layout_destroy(rnn_layout_t *layout) {{
    if (layout == NULL) {{
        return;
    }}

    if (layout->rnn.Destroy != NULL) {{
        layout->rnn.Destroy(&layout->rnn);
    }}

    for (int k = 0; k < RNN_LAYER_COUNT; ++k) {{
        if (layout->layers[k].Destroy != NULL) {{
            layout->layers[k].Destroy(&layout->layers[k]);
        }}
    }}

    memset(layout, 0, sizeof(*layout));
}}

// -----------------------------------------------------------------------------
// rnn_layout_apply_training_defaults
// -----------------------------------------------------------------------------

/**
 * @brief Apply recommended runtime training defaults for this layout.
 *
 * @param layout pointer to the layout bundle (may be NULL).
 */
void rnn_layout_apply_training_defaults(rnn_layout_t *layout) {{
    if (layout == NULL) {{
        return;
    }}

    if (layout->rnn.pages != NULL) {{
        layout->rnn.dense.loss_type     = RNN_LAYOUT_LOSS_TYPE;
        layout->rnn.dense.lr_decay      = RNN_LAYOUT_LR_DECAY;
        layout->rnn.dense.lr_multiplier = RNN_LAYOUT_LR_MULTIPLIER;
    }} else {{
        layout->rnn.loss_type = RNN_LAYOUT_LOSS_TYPE;
    }}
}}

// -----------------------------------------------------------------------------
// End of File
"""

# ------------------------------------------------------------------------------
# Domain/model helpers
# ------------------------------------------------------------------------------

def _coerce_positive_int(value, label):
    """Coerce a value to a positive integer, or return None."""
    n = _json_int(value)
    if n is None or n < 1:
        raise ValueError(f'{label} must be a whole number >= 1.')
    return n


def _validate_elman_layer(layer, index, seq_len, active_len, task, is_last):
    """Validate one normalized Elman layer spec. Returns warnings list."""
    warnings = []
    label = f'Elman layer {index}'

    layer["in_size"]
    H = layer["hidden_size"]
    O = layer["out_size"]

    act_h = str(layer["act_h"]).upper()
    act_y = str(layer["act_y"]).upper()

    if act_h not in ELMAN_HIDDEN_ACTIVATIONS:
        raise ValueError(
            f'{label}: act_h "{act_h}" is not supported; '
            f'use one of {sorted(ELMAN_HIDDEN_ACTIVATIONS)}.'
        )
    if act_y not in ELMAN_OUTPUT_ACTIVATIONS:
        raise ValueError(
            f'{label}: act_y "{act_y}" is not supported; '
            f'use one of {sorted(ELMAN_OUTPUT_ACTIVATIONS)}.'
        )

    for af_name, args in (("act_h_args", layer["af_h_args"]), ("act_y_args", layer["af_y_args"])):
        af_type = act_h if af_name == "act_h_args" else act_y
        _validate_af_args_values(args, af_type, H if af_name == "act_h_args" else O, f'{label} {af_name}')
        if af_type in ("LEAKY_RELU", "ELU") and len(args) < 1:
            raise ValueError(
                f'{label} {af_name}: {af_type} requires at least one AF arg.'
            )

    lr = layer["lr"]
    lr_base = layer["lr_base"]
    lr_decay = layer["lr_decay"]
    lr_multiplier = layer["lr_multiplier"]
    momentum = layer["momentum"]

    if not math.isfinite(lr) or lr < 0:
        raise ValueError(f'{label}: lr must be finite and >= 0.')
    if not math.isfinite(lr_base) or lr_base < 0:
        raise ValueError(f'{label}: lr_base must be finite and >= 0.')
    if not math.isfinite(lr_decay) or lr_decay <= 0 or lr_decay > 1:
        raise ValueError(f'{label}: lr_decay must be finite in (0, 1].')
    if not math.isfinite(lr_multiplier) or lr_multiplier < 0:
        raise ValueError(f'{label}: lr_multiplier must be finite and >= 0.')
    if not math.isfinite(momentum) or momentum < 0 or momentum >= 1:
        raise ValueError(f'{label}: momentum must be finite in [0, 1).')

    # Width chain check is performed in build_plan across layers.
    if is_last:
        if task == "classification" and act_y not in ("SOFTMAX", "SIGMOID"):
            warnings.append(
                f'{label}: classification usually uses SOFTMAX or SIGMOID output.'
            )
        if act_y == "SOFTMAX" and task != "classification":
            warnings.append(
                f'{label}: SOFTMAX output is usually used for classification.'
            )

    return warnings


def _validate_dense_spec(spec, index_label, expected_input, task):
    """Validate a normalized MLP head spec. Returns warnings list."""
    warnings = []
    layers = spec["layers"]
    activations = spec["activations"]
    learning_rates = spec["learning_rates"]
    momentums = spec["momentums"]
    lr_bases = spec["lr_bases"]
    af_args = spec["af_args"]

    n_pages = len(layers) - 1
    if n_pages < 1:
        raise ValueError(
            f'{index_label}: MLP head needs at least 1 page '
            f'(layers list length >= 2), got {n_pages}.'
        )
    if layers[0] != expected_input:
        raise ValueError(
            f'{index_label}: dense layers[0] must equal {expected_input} '
            f'(seq_len * last Elman out_size), got {layers[0]}.'
        )
    if len(activations) != n_pages:
        raise ValueError(
            f'{index_label}: activations count must be {n_pages}.'
        )
    if len(learning_rates) != n_pages:
        raise ValueError(
            f'{index_label}: learning_rates count must be {n_pages}.'
        )
    if len(momentums) != n_pages:
        raise ValueError(
            f'{index_label}: momentums count must be {n_pages}.'
        )
    if len(lr_bases) != n_pages:
        raise ValueError(
            f'{index_label}: lr_bases count must be {n_pages}.'
        )
    if len(af_args) != n_pages:
        raise ValueError(
            f'{index_label}: af_args count must be {n_pages}.'
        )

    for i in range(n_pages):
        act = str(activations[i]).upper()
        if act not in DENSE_ACTIVATIONS:
            raise ValueError(
                f'{index_label}: dense activation "{act}" not supported; '
                f'use one of {sorted(DENSE_ACTIVATIONS)}.'
            )
        neurons = layers[i + 1]
        args = af_args[i]
        _validate_af_args_values(args, act, neurons, f'{index_label} dense page {i}')
        if (act == "LEAKY_RELU" or act == "ELU") and len(args) < 1:
            raise ValueError(
                f'{index_label}: dense page {i} ({act}) requires at least one AF arg.'
            )
        lr = learning_rates[i]
        mom = momentums[i]
        lr_base = lr_bases[i]
        if not math.isfinite(lr) or lr < 0:
            raise ValueError(
                f'{index_label}: dense page {i} learning_rate must be finite and >= 0.'
            )
        if not math.isfinite(lr_base) or lr_base < 0:
            raise ValueError(
                f'{index_label}: dense page {i} lr_base must be finite and >= 0.'
            )
        if not math.isfinite(mom) or mom < 0 or mom >= 1:
            raise ValueError(
                f'{index_label}: dense page {i} momentum must be finite in [0, 1).'
            )

    last_act = str(activations[-1]).upper()
    if last_act == "SOFTMAX":
        pass  # normal for classification
    elif last_act == "SIGMOID" and task == "classification":
        warnings.append(
            f'{index_label}: classification usually uses SOFTMAX output with '
            f'LOSS_CROSS_ENTROPY.'
        )
    return warnings


def resolve_loss(task, loss, output_activations):
    """Resolve the actual loss macro from task, loss string, and outputs."""
    explicit = loss
    if isinstance(explicit, str) and explicit.strip().lower() == "auto":
        explicit = None
    return recommend_loss(output_activations, task, explicit)


def _default_layer_activations(task, out_size, is_last):
    """Return default (act_h, act_y) for an Elman layer."""
    if is_last:
        act_y = default_output_activation(task, out_size)
    else:
        act_y = HIDDEN_DEFAULT
    return HIDDEN_DEFAULT, act_y


def _default_layer_af_args(act_h, act_y, hidden_size, out_size):
    """Return default (af_h_args, af_y_args) for an Elman layer."""
    return (
        default_af_args(act_h, hidden_size),
        default_af_args(act_y, out_size),
    )


def layout_from_dict(data):
    """Validate decoded JSON and return normalized network parameters."""
    check_header(data, LAYOUT_FILE_TYPE, LAYOUT_FILE_VERSION)

    task = data.get("task", "classification")
    if task not in ("classification", "regression"):
        raise ValueError('"task" must be "classification" or "regression".')

    training = _read_training_keys(
        data,
        [
            (
                "momentum",
                0.0,
                lambda v: 0 <= v < 1,
                "a number from 0 up to (not including) 1",
            ),
            ("lr_decay", 1.0, lambda v: v > 0, "a number > 0"),
            ("lr_multiplier", 1.0, lambda v: v > 0, "a number > 0"),
        ],
    )

    seq_len = _coerce_positive_int(data.get("seq_len"), '"seq_len"')
    active_len = data.get("active_len")
    if active_len is None:
        active_len = seq_len
    active_len = _coerce_positive_int(active_len, '"active_len"')
    if active_len > seq_len:
        raise ValueError('"active_len" must be <= "seq_len".')

    raw_layers = data.get("layers")
    if not isinstance(raw_layers, list) or not raw_layers:
        raise ValueError('"layers" must be a non-empty list of Elman layer specs.')
    if len(raw_layers) > MAX_LAYERS:
        raise ValueError(
            f'"layers" must list at most {MAX_LAYERS} Elman layers.'
        )

    layers = []
    for i, item in enumerate(raw_layers, 1):
        if not isinstance(item, dict):
            raise TypeError(f'"layers" entry {i} must be an object.')
        label = f'"layers" entry {i}'
        in_size = _coerce_positive_int(item.get("in_size"), f'{label}.in_size')
        hidden_size = _coerce_positive_int(item.get("hidden_size"), f'{label}.hidden_size')
        out_size = _coerce_positive_int(item.get("out_size"), f'{label}.out_size')
        is_last = i == len(raw_layers)
        default_act_h, default_act_y = _default_layer_activations(task, out_size, is_last)
        act_h = str(item.get("act_h", default_act_h)).upper()
        act_y = str(item.get("act_y", default_act_y)).upper()
        default_h_args, default_y_args = _default_layer_af_args(
            act_h, act_y, hidden_size, out_size
        )
        raw_h_args = item.get("af_h_args")
        if raw_h_args is None:
            af_h_args = list(default_h_args)
        else:
            if not isinstance(raw_h_args, list) or not raw_h_args:
                raise ValueError(f'{label}.af_h_args must be a non-empty list of numbers.')
            af_h_args = []
            for value in raw_h_args:
                number = _json_float(value)
                if number is None:
                    raise ValueError(f'{label}.af_h_args must contain only finite numbers.')
                af_h_args.append(number)
        raw_y_args = item.get("af_y_args")
        if raw_y_args is None:
            af_y_args = list(default_y_args)
        else:
            if not isinstance(raw_y_args, list) or not raw_y_args:
                raise ValueError(f'{label}.af_y_args must be a non-empty list of numbers.')
            af_y_args = []
            for value in raw_y_args:
                number = _json_float(value)
                if number is None:
                    raise ValueError(f'{label}.af_y_args must contain only finite numbers.')
                af_y_args.append(number)
        lr = _json_float(item.get("lr", 0.01))
        if lr is None or lr < 0:
            raise ValueError(f'{label}.lr must be finite and >= 0.')
        raw_lr_base = item.get("lr_base")
        lr_base = _json_float(raw_lr_base if raw_lr_base is not None else lr)
        if lr_base is None or lr_base < 0:
            raise ValueError(f'{label}.lr_base must be finite and >= 0.')
        raw_lr_decay = item.get("lr_decay")
        lr_decay = _json_float(raw_lr_decay if raw_lr_decay is not None else training["lr_decay"])
        if lr_decay is None or lr_decay <= 0 or lr_decay > 1:
            raise ValueError(f'{label}.lr_decay must be finite in (0, 1].')
        raw_lr_mult = item.get("lr_multiplier")
        lr_multiplier = _json_float(raw_lr_mult if raw_lr_mult is not None else training["lr_multiplier"])
        if lr_multiplier is None or lr_multiplier < 0:
            raise ValueError(f'{label}.lr_multiplier must be finite and >= 0.')
        raw_mom = item.get("momentum")
        momentum = _json_float(raw_mom if raw_mom is not None else training["momentum"])
        if momentum is None or momentum < 0 or momentum >= 1:
            raise ValueError(f'{label}.momentum must be finite in [0, 1).')

        layers.append({
            "in_size": in_size,
            "hidden_size": hidden_size,
            "out_size": out_size,
            "act_h": act_h,
            "act_y": act_y,
            "af_h_args": af_h_args,
            "af_y_args": af_y_args,
            "lr": lr,
            "lr_base": lr_base,
            "lr_decay": lr_decay,
            "lr_multiplier": lr_multiplier,
            "momentum": momentum,
        })

    # Width chain validation
    for i in range(1, len(layers)):
        if layers[i]["in_size"] != layers[i - 1]["out_size"]:
            raise ValueError(
                f'"layers" entry {i + 1}.in_size ({layers[i]["in_size"]}) must '
                f'equal entry {i}.out_size ({layers[i - 1]["out_size"]}).'
            )

    raw_dense = data.get("dense")
    dense = None
    if raw_dense is not None:
        if not isinstance(raw_dense, dict):
            raise ValueError('"dense" must be an object or null.')
        raw_d_layers = raw_dense.get("layers")
        if not isinstance(raw_d_layers, list) or len(raw_d_layers) < 2:
            raise ValueError(
                '"dense.layers" must list at least 2 neuron counts (input, output).'
            )
        d_layers = []
        for i, item in enumerate(raw_d_layers, 1):
            n = _json_int(item)
            if n is None or n < 1:
                raise ValueError(f'"dense.layers" entry {i} must be a whole number >= 1.')
            d_layers.append(n)

        expected_input = seq_len * layers[-1]["out_size"]
        if d_layers[0] != expected_input:
            raise ValueError(
                f'"dense.layers"[0] must equal {expected_input} '
                f'(seq_len * last Elman out_size), got {d_layers[0]}.'
            )

        n_pages = len(d_layers) - 1
        task_loss = data.get("loss", "auto")
        if isinstance(task_loss, str) and task_loss.strip().lower() == "auto":
            task_loss = None
        if task_loss is not None and task_loss not in ("LOSS_MSE", "LOSS_CROSS_ENTROPY"):
            raise ValueError('"loss" must be "auto", "LOSS_MSE" or "LOSS_CROSS_ENTROPY".')

        raw_d_acts = raw_dense.get("activations")
        if raw_d_acts is None:
            d_acts = [
                DENSE_HIDDEN_DEFAULT
            ] * (n_pages - 1) + [
                default_output_activation(task, d_layers[-1])
            ]
        else:
            if not isinstance(raw_d_acts, list) or len(raw_d_acts) != n_pages:
                raise ValueError(
                    f'"dense.activations" must list {n_pages} names.'
                )
            d_acts = [str(a).strip().upper() for a in raw_d_acts]
            for name in d_acts:
                if name not in DENSE_ACTIVATIONS:
                    raise ValueError(
                        f'unknown dense activation "{name}"; use one of: '
                        + ", ".join(sorted(DENSE_ACTIVATIONS))
                    )

        d_lrs = _json_numbers(
            raw_dense, "learning_rates", n_pages, 0.01,
            lambda v: v >= 0, "a number >= 0"
        )
        d_moms = _json_numbers(
            raw_dense, "momentums", n_pages, training["momentum"],
            lambda v: 0 <= v < 1, "a number from 0 up to (not including) 1"
        )
        raw_d_lr_bases = raw_dense.get("lr_bases")
        if raw_d_lr_bases is None:
            d_lr_bases = list(d_lrs)
        else:
            d_lr_bases = _json_numbers(
                raw_dense, "lr_bases", n_pages, 0.0,
                lambda v: v >= 0, "a number >= 0"
            )
        raw_d_af_args = raw_dense.get("af_args")
        if raw_d_af_args is None:
            d_af_args = [
                default_af_args(act, d_layers[i + 1])
                for i, act in enumerate(d_acts)
            ]
        else:
            if not isinstance(raw_d_af_args, list) or len(raw_d_af_args) != n_pages:
                raise ValueError(
                    f'"dense.af_args" must list {n_pages} entries.'
                )
            d_af_args = []
            for i, item in enumerate(raw_d_af_args, 1):
                label = f'"dense.af_args" entry {i}'
                if not isinstance(item, list) or not item:
                    raise ValueError(f'{label} must be a non-empty list of numbers.')
                values = []
                for value in item:
                    number = _json_float(value)
                    if number is None:
                        raise ValueError(f'{label} must contain only finite numbers.')
                    values.append(number)
                act = d_acts[i - 1]
                neurons = d_layers[i]
                _validate_af_args_values(values, act, neurons, label)
                d_af_args.append(values)

        dense = {
            "layers": d_layers,
            "activations": d_acts,
            "learning_rates": d_lrs,
            "momentums": d_moms,
            "lr_bases": d_lr_bases,
            "af_args": d_af_args,
        }

    loss = data.get("loss", "auto")
    if isinstance(loss, str) and loss.strip().lower() == "auto":
        loss = None

    return {
        "type": LAYOUT_FILE_TYPE,
        "version": LAYOUT_FILE_VERSION,
        "task": task,
        "loss": loss,
        "seq_len": seq_len,
        "active_len": active_len,
        "momentum": training["momentum"],
        "lr_decay": training["lr_decay"],
        "lr_multiplier": training["lr_multiplier"],
        "layers": layers,
        "dense": dense,
    }


def layout_to_dict(data):
    """Network parameters as a JSON-ready dict (inverse of layout_from_dict)."""
    layers = []
    for layer in data["layers"]:
        layers.append({
            "in_size": int(layer["in_size"]),
            "hidden_size": int(layer["hidden_size"]),
            "out_size": int(layer["out_size"]),
            "act_h": str(layer["act_h"]),
            "act_y": str(layer["act_y"]),
            "af_h_args": [float(v) for v in layer["af_h_args"]],
            "af_y_args": [float(v) for v in layer["af_y_args"]],
            "lr": float(layer["lr"]),
            "lr_base": float(layer["lr_base"]),
            "lr_decay": float(layer["lr_decay"]),
            "lr_multiplier": float(layer["lr_multiplier"]),
            "momentum": float(layer["momentum"]),
        })
    dense = None
    if data["dense"] is not None:
        d = data["dense"]
        dense = {
            "layers": [int(v) for v in d["layers"]],
            "activations": [str(a) for a in d["activations"]],
            "learning_rates": [float(v) for v in d["learning_rates"]],
            "momentums": [float(v) for v in d["momentums"]],
            "lr_bases": [float(v) for v in d["lr_bases"]],
            "af_args": [[float(v) for v in row] for row in d["af_args"]],
        }
    loss = data["loss"]
    if loss is None:
        loss = "auto"
    return {
        "type": LAYOUT_FILE_TYPE,
        "version": LAYOUT_FILE_VERSION,
        "task": data["task"],
        "loss": loss,
        "seq_len": int(data["seq_len"]),
        "active_len": int(data["active_len"]),
        "momentum": float(data["momentum"]),
        "lr_decay": float(data["lr_decay"]),
        "lr_multiplier": float(data["lr_multiplier"]),
        "layers": layers,
        "dense": dense,
    }


def build_plan(data):
    """Fully resolve and validate a layout into a generation plan."""
    task = data["task"]
    loss = data["loss"]
    seq_len = data["seq_len"]
    active_len = data["active_len"]
    layers = data["layers"]
    dense = data["dense"]

    if not isinstance(seq_len, int) or seq_len < 1:
        raise ValueError('"seq_len" must be a whole number >= 1.')
    if not isinstance(active_len, int) or active_len < 1 or active_len > seq_len:
        raise ValueError('"active_len" must be a whole number in [1, seq_len].')

    n_layers = len(layers)
    if n_layers < 1:
        raise ValueError("At least one Elman layer is required.")
    for i in range(1, n_layers):
        if layers[i]["in_size"] != layers[i - 1]["out_size"]:
            raise ValueError(
                f'Elman layer {i + 1} in_size ({layers[i]["in_size"]}) must '
                f'equal layer {i} out_size ({layers[i - 1]["out_size"]}).'
            )
    last = layers[-1]
    output_size = last["out_size"]
    input_size = layers[0]["in_size"]
    input_len = seq_len * input_size

    warnings = []
    for i, layer in enumerate(layers, 1):
        is_last = i == n_layers
        warnings.extend(
            _validate_elman_layer(layer, i, seq_len, active_len, task, is_last)
        )

    has_dense = dense is not None
    n_dense_pages = 0
    dense_output_size = output_size
    dense_target_len = None

    if has_dense:
        warnings.extend(
            _validate_dense_spec(dense, '"dense"', seq_len * last["out_size"], task)
        )
        n_dense_pages = len(dense["layers"]) - 1
        dense_output_size = dense["layers"][-1]
        # Dense target length equals last page output width.
        dense_target_len = dense_output_size
        # Dense mode requires active_len == seq_len.
        if active_len != seq_len:
            raise ValueError(
                'MLP head mode requires active_len == seq_len '
                f'(got active_len={active_len}, seq_len={seq_len}).'
            )

    # Resolve loss
    if has_dense:
        output_activations = list(dense["activations"])
        loss_type = resolve_loss(task, loss, output_activations)
    else:
        output_activations = [last["act_y"]]
        loss_type = resolve_loss(task, loss, output_activations)

    if loss_type == "LOSS_CROSS_ENTROPY":
        final_act = output_activations[-1]
        if final_act != "SOFTMAX":
            raise ValueError(
                'LOSS_CROSS_ENTROPY requires the final output activation to be '
                f'SOFTMAX, got {final_act}.'
            )

    # Target length
    if has_dense:
        target_len = dense_target_len
    else:
        target_len = active_len * output_size

    # Estimated static float bytes
    total = input_len + target_len
    for k, layer in enumerate(layers):
        I = layer["in_size"]
        H = layer["hidden_size"]
        O = layer["out_size"]
        T = seq_len
        # parameters + gradients + velocities
        total += 3 * (H * I + H + H * H + O * H + O)
        # state + scratch
        total += H + H + H  # h_prev, da, dh
        # per-step
        total += 3 * T * H + 4 * T * O  # a,h,dh_da  +  o,y,dy_do,de_dy
        # af args
        total += len(layer["af_h_args"]) + len(layer["af_y_args"])
    if has_dense:
        for j in range(n_dense_pages):
            IN = dense["layers"][j]
            N = dense["layers"][j + 1]
            total += 2 * N * (IN + 1)  # w + v
            total += 4 * N  # z, y, dy_dz, de_dy
            total += len(dense["af_args"][j])
    size_bytes = total * 4

    if size_bytes > LARGE_LAYOUT_WARN_BYTES:
        warnings.append(
            f'Layout declares about {size_bytes / (1024 * 1024):.1f} MiB of '
            'static float data; confirm this fits your target.'
        )

    return {
        "task": task,
        "loss": loss,
        "loss_type": loss_type,
        "seq_len": seq_len,
        "active_len": active_len,
        "momentum": data["momentum"],
        "lr_decay": data["lr_decay"],
        "lr_multiplier": data["lr_multiplier"],
        "input_size": input_size,
        "input_len": input_len,
        "output_size": output_size,
        "output_len": target_len,
        "layers": layers,
        "has_dense": has_dense,
        "dense": dense,
        "n_dense_pages": n_dense_pages,
        "dense_output_size": dense_output_size,
        "estimated_bytes": size_bytes,
        "warnings": warnings,
    }


def estimate_layout_bytes(plan):
    """Return estimated static float storage in bytes."""
    return plan["estimated_bytes"]


def plan_warnings(plan):
    """Return plain-language warnings for a validated plan."""
    return list(plan.get("warnings", []))


def recommend_topology(task="classification", n_inputs=1, n_outputs=1, seq_len=16):
    """Return a safe default RNN topology."""
    hidden = max(4, min(64, 2 * max(n_inputs, n_outputs)))
    layers = [
        {
            "in_size": n_inputs,
            "hidden_size": hidden,
            "out_size": n_outputs,
            "act_h": HIDDEN_DEFAULT,
            "act_y": default_output_activation(task, n_outputs),
            "af_h_args": default_af_args(HIDDEN_DEFAULT, hidden),
            "af_y_args": default_af_args(default_output_activation(task, n_outputs), n_outputs),
            "lr": 0.01,
            "lr_base": 0.01,
            "lr_decay": 1.0,
            "lr_multiplier": 1.0,
            "momentum": 0.0,
        }
    ]
    return {
        "task": task,
        "loss": "auto",
        "seq_len": seq_len,
        "active_len": seq_len,
        "momentum": 0.0,
        "lr_decay": 1.0,
        "lr_multiplier": 1.0,
        "layers": layers,
        "dense": None,
    }


def recommend_elman_hidden(in_size, out_size):
    """Suggest a hidden size for one Elman layer."""
    return min(64, max(4, 2 * max(in_size, out_size)))


def load_preset(name):
    """Return a deep copy of a built-in preset."""
    import copy
    return copy.deepcopy(PRESETS[name])

# ------------------------------------------------------------------------------
# Code generation
# ------------------------------------------------------------------------------

def _c_float(v):
    """Format a float as a C float literal."""
    s = f"{float(v):.9g}"
    if "." not in s and "e" not in s and "E" not in s:
        s = s + ".0"
    return s + "f"


def _af_args_init(args):
    """Format AF args as a C initializer list."""
    return "{" + ", ".join(_c_float(v) for v in args) + "}"


def _af_args_len(args):
    return len(args)


def generate_storage(plan):
    """Generate static storage declarations for all Elman layers and dense pages."""
    lines = []
    len(plan["layers"])
    seq_len = plan["seq_len"]

    for k, layer in enumerate(plan["layers"]):
        name = f"L{k:02d}"
        I = layer["in_size"]
        H = layer["hidden_size"]
        O = layer["out_size"]
        T = seq_len

        lines.append(f"// Elman layer {k}")
        if k == 0:
            lines.append(f"static float {name}_X[{T * I}] = {{0}};")
        lines.append(f"static float {name}_W_IH[{H}][{I}] = {{0}};")
        lines.append(f"static float {name}_B_H[{H}] = {{0}};")
        lines.append(f"static float {name}_W_HH[{H}][{H}] = {{0}};")
        lines.append(f"static float {name}_W_HY[{O}][{H}] = {{0}};")
        lines.append(f"static float {name}_B_Y[{O}] = {{0}};")
        lines.append(f"static float {name}_GW_IH[{H}][{I}] = {{0}};")
        lines.append(f"static float {name}_GB_H[{H}] = {{0}};")
        lines.append(f"static float {name}_GW_HH[{H}][{H}] = {{0}};")
        lines.append(f"static float {name}_GW_HY[{O}][{H}] = {{0}};")
        lines.append(f"static float {name}_GB_Y[{O}] = {{0}};")
        lines.append(f"static float {name}_VW_IH[{H}][{I}] = {{0}};")
        lines.append(f"static float {name}_VB_H[{H}] = {{0}};")
        lines.append(f"static float {name}_VW_HH[{H}][{H}] = {{0}};")
        lines.append(f"static float {name}_VW_HY[{O}][{H}] = {{0}};")
        lines.append(f"static float {name}_VB_Y[{O}] = {{0}};")
        lines.append(f"static float {name}_H_PREV[{H}] = {{0}};")
        lines.append(f"static float {name}_DA[{H}] = {{0}};")
        lines.append(f"static float {name}_DH[{H}] = {{0}};")
        lines.append(f"static float {name}_A[{T * H}] = {{0}};")
        lines.append(f"static float {name}_H[{T * H}] = {{0}};")
        lines.append(f"static float {name}_DH_DA[{T * H}] = {{0}};")
        lines.append(f"static float {name}_O[{T * O}] = {{0}};")
        lines.append(f"static float {name}_Y[{T * O}] = {{0}};")
        lines.append(f"static float {name}_DY_DO[{T * O}] = {{0}};")
        lines.append(f"static float {name}_DE_DY[{T * O}] = {{0}};")
        ah_len = len(layer["af_h_args"])
        ay_len = len(layer["af_y_args"])
        lines.append(
            f"static float {name}_AF_H_ARGS[{ah_len}] = {_af_args_init(layer['af_h_args'])};"
        )
        lines.append(
            f"static float {name}_AF_Y_ARGS[{ay_len}] = {_af_args_init(layer['af_y_args'])};"
        )
        lines.append("")

    # Target storage
    lines.append("// Target buffer")
    lines.append(f"static float TARGET[{plan['output_len']}] = {{0}};")
    lines.append("")

    # Dense storage
    if plan["has_dense"]:
        dense = plan["dense"]
        n_pages = plan["n_dense_pages"]
        lines.append("// MLP head pages")
        for j in range(n_pages):
            name = f"D{j:02d}"
            IN = dense["layers"][j]
            N = dense["layers"][j + 1]
            lines.append(f"// MLP page {j}")
            lines.append(f"static float {name}_W[{N}][{IN + 1}] = {{0}};")
            lines.append(f"static float {name}_V[{N}][{IN + 1}] = {{0}};")
            lines.append(f"static float {name}_Z[{N}] = {{0}};")
            lines.append(f"static float {name}_Y[{N}] = {{0}};")
            lines.append(f"static float {name}_DY_DZ[{N}] = {{0}};")
            lines.append(f"static float {name}_DE_DY[{N}] = {{0}};")
            dargs_len = len(dense["af_args"][j])
            lines.append(
                f"static float {name}_AF_ARGS[{dargs_len}] = {_af_args_init(dense['af_args'][j])};"
            )
            lines.append(f"static g_neuron_t {name}_NEURONS[{N}] = {{0}};")
            lines.append("")
        lines.append("// Caller-owned dense resources (bound before Create)")
        lines.append(f"static g_page_t PAGE[{n_pages}] = {{0}};")
        lines.append(f"static g_layer_t DENSE_LAYERS[{n_pages}] = {{0}};")
        lines.append(f"static g_neurons_t DENSE_NEURONS[{n_pages}] = {{0}};")
        lines.append("")

    return "\n".join(lines)


def generate_elman_init(plan):
    """Generate per-layer field assignment and Create calls."""
    lines = []
    len(plan["layers"])
    seq_len = plan["seq_len"]
    active_len = plan["active_len"]

    for k, layer in enumerate(plan["layers"]):
        name = f"L{k:02d}"
        I = layer["in_size"]
        H = layer["hidden_size"]
        O = layer["out_size"]
        T = seq_len
        A = active_len

        lines.append("    {")
        lines.append(f"        g_elman_t *layer = &layout->layers[{k}];")
        lines.append("        g_elman_vtable(layer);")
        lines.append(f"        layer->in_size     = {I};")
        lines.append(f"        layer->hidden_size = {H};")
        lines.append(f"        layer->out_size    = {O};")
        lines.append(f"        layer->seq_len     = {T};")
        lines.append(f"        layer->active_len  = {A};")
        lines.append(f"        layer->act_h_type  = {layer['act_h']};")
        lines.append(f"        layer->act_y_type  = {layer['act_y']};")
        ah_init = _af_args_init(layer["af_h_args"])
        ay_init = _af_args_init(layer["af_y_args"])
        lines.append(
            "        layer->act_h_args  = (g_act_func_args_t){" + f"{name}_AF_H_ARGS, {len(layer['af_h_args'])}" + "};"
        )
        lines.append(f"        /* {ah_init} */")
        lines.append(
            "        layer->act_y_args  = (g_act_func_args_t){" + f"{name}_AF_Y_ARGS, {len(layer['af_y_args'])}" + "};"
        )
        lines.append(f"        /* {ay_init} */")
        lines.append(f"        layer->lr          = {_c_float(layer['lr'])};")
        lines.append(f"        layer->lr_base     = {_c_float(layer['lr_base'])};")
        lines.append(f"        layer->lr_decay    = {_c_float(layer['lr_decay'])};")
        lines.append(f"        layer->lr_multiplier = {_c_float(layer['lr_multiplier'])};")
        lines.append(f"        layer->momentum    = {_c_float(layer['momentum'])};")
        lines.append("        layer->mse         = 0.0f;")
        lines.append("        layer->samples_trained = 0;")

        lines.append("        layer->W_ih    = (f_matrix_t){(float *)" + f"{name}_W_IH, {H}, {I}" + "};")
        lines.append("        layer->b_h     = (f_vector_t){" + f"{name}_B_H, {H}" + "};")
        lines.append("        layer->W_hh    = (f_matrix_t){(float *)" + f"{name}_W_HH, {H}, {H}" + "};")
        lines.append("        layer->W_hy    = (f_matrix_t){(float *)" + f"{name}_W_HY, {O}, {H}" + "};")
        lines.append("        layer->b_y     = (f_vector_t){" + f"{name}_B_Y, {O}" + "};")

        lines.append("        layer->gW_ih   = (f_matrix_t){(float *)" + f"{name}_GW_IH, {H}, {I}" + "};")
        lines.append("        layer->gb_h    = (f_vector_t){" + f"{name}_GB_H, {H}" + "};")
        lines.append("        layer->gW_hh   = (f_matrix_t){(float *)" + f"{name}_GW_HH, {H}, {H}" + "};")
        lines.append("        layer->gW_hy   = (f_matrix_t){(float *)" + f"{name}_GW_HY, {O}, {H}" + "};")
        lines.append("        layer->gb_y    = (f_vector_t){" + f"{name}_GB_Y, {O}" + "};")

        lines.append("        layer->vW_ih   = (f_matrix_t){(float *)" + f"{name}_VW_IH, {H}, {I}" + "};")
        lines.append("        layer->vb_h    = (f_vector_t){" + f"{name}_VB_H, {H}" + "};")
        lines.append("        layer->vW_hh   = (f_matrix_t){(float *)" + f"{name}_VW_HH, {H}, {H}" + "};")
        lines.append("        layer->vW_hy   = (f_matrix_t){(float *)" + f"{name}_VW_HY, {O}, {H}" + "};")
        lines.append("        layer->vb_y    = (f_vector_t){" + f"{name}_VB_Y, {O}" + "};")

        lines.append("        layer->h_init  = (f_vector_t){" + "NULL, 0" + "};")
        lines.append("        layer->h_prev  = (f_vector_t){" + f"{name}_H_PREV, {H}" + "};")

        if k == 0:
            lines.append("        layer->x       = (f_vector_t){" + f"{name}_X, {T * I}" + "};")
            lines.append("        layer->de_dx   = (f_vector_t){" + "NULL, 0" + "};")
        else:
            # x and de_dx are set in the chain-alias pass; set placeholders here
            # that will be overwritten before Create.
            lines.append("        layer->x       = (f_vector_t){" + "NULL, 0" + "};")
            lines.append("        layer->de_dx   = (f_vector_t){" + "NULL, 0" + "};")

        lines.append("        layer->a       = (f_vector_t){" + f"{name}_A, {T * H}" + "};")
        lines.append("        layer->h       = (f_vector_t){" + f"{name}_H, {T * H}" + "};")
        lines.append("        layer->dh_da   = (f_vector_t){" + f"{name}_DH_DA, {T * H}" + "};")
        lines.append("        layer->o       = (f_vector_t){" + f"{name}_O, {T * O}" + "};")
        lines.append("        layer->y       = (f_vector_t){" + f"{name}_Y, {T * O}" + "};")
        lines.append("        layer->dy_do   = (f_vector_t){" + f"{name}_DY_DO, {T * O}" + "};")
        lines.append("        layer->de_dy   = (f_vector_t){" + f"{name}_DE_DY, {T * O}" + "};")
        lines.append("        layer->da      = (f_vector_t){" + f"{name}_DA, {H}" + "};")
        lines.append("        layer->dh      = (f_vector_t){" + f"{name}_DH, {H}" + "};")
        lines.append("    }")

    return "\n".join(lines)


def generate_chain_alias(plan):
    """Generate zero-copy chain alias assignments between Elman layers."""
    lines = []
    n_layers = len(plan["layers"])
    for k in range(1, n_layers):
        lines.append(
            f"    layout->layers[{k}].x     = layout->layers[{k - 1}].y;"
        )
        lines.append(
            f"    layout->layers[{k}].de_dx = layout->layers[{k - 1}].de_dy;"
        )
    return "\n".join(lines)


def generate_dense_init(plan):
    """Generate dense page wiring and resource binding."""
    if not plan["has_dense"]:
        return ""

    lines = []
    dense = plan["dense"]
    n_pages = plan["n_dense_pages"]
    n_layers = len(plan["layers"])
    seq_len = plan["seq_len"]
    last = plan["layers"][-1]
    last_out = last["out_size"]
    last_y_len = seq_len * last_out

    for j in range(n_pages):
        name = f"D{j:02d}"
        IN = dense["layers"][j]
        N = dense["layers"][j + 1]
        act = dense["activations"][j]
        lr = dense["learning_rates"][j]
        mom = dense["momentums"][j]
        lr_base = dense["lr_bases"][j]
        dargs = dense["af_args"][j]
        dargs_init = _af_args_init(dargs)

        lines.append("    {")
        lines.append(f"        g_page_t *page = &PAGE[{j}];")
        lines.append("        g_page_reset(page);")
        lines.append(f"        page->l_id = {j};")
        if j == 0:
            lines.append(
                "        page->x = (f_vector_t){" + f"L{n_layers - 1:02d}_Y, {last_y_len}" + "};"
            )
        else:
            lines.append(
                "        page->x = (f_vector_t){" + f"D{j - 1:02d}_Y, {dense['layers'][j]}" + "};"
            )
        lines.append("        page->w = (f_matrix_t){(float *)" + f"{name}_W, {N}, {IN + 1}" + "};")
        lines.append("        page->z = (f_vector_t){" + f"{name}_Z, {N}" + "};")
        lines.append("        page->y = (f_vector_t){" + f"{name}_Y, {N}" + "};")
        lines.append("        page->dy_dz = (f_vector_t){" + f"{name}_DY_DZ, {N}" + "};")
        lines.append("        page->de_dy = (f_vector_t){" + f"{name}_DE_DY, {N}" + "};")
        lines.append(f"        page->lr = {_c_float(lr)};")
        lines.append("        page->mse = 0.0f;")
        lines.append("        page->velocity = (f_matrix_t){(float *)" + f"{name}_V, {N}, {IN + 1}" + "};")
        lines.append(f"        page->momentum = {_c_float(mom)};")
        lines.append(f"        page->lr_base = {_c_float(lr_base)};")
        lines.append(f"        page->af_type = {act};")
        lines.append(
            "        page->af_args = (g_act_func_args_t){" + f"{name}_AF_ARGS, {len(dargs)}" + "};"
        )
        lines.append(f"        /* {dargs_init} */")
        lines.append("    }")

    # Neuron descriptors
    for j in range(n_pages):
        name = f"D{j:02d}"
        N = dense["layers"][j + 1]
        lines.append(
            f"    DENSE_NEURONS[{j}].ptr = {name}_NEURONS;"
        )
        lines.append(
            f"    DENSE_NEURONS[{j}].len = {N};"
        )

    return "\n".join(lines)


def generate_create_layers(plan):
    """Generate the Create() call loop for Elman layers."""
    n_layers = len(plan["layers"])
    lines = [
        "    bool ok = true;",
        "",
    ]
    for k in range(n_layers):
        lines.append(
            f"    ok = ok && layout->layers[{k}].Create(&layout->layers[{k}]);"
        )
    lines.extend(
        [
            "",
            "    if (!ok) {",
            "        rnn_layout_destroy(layout);",
            "        return false;",
            "    }",
            "",
        ]
    )
    return "\n".join(lines)


def generate_public_views(plan):
    """Generate input/target view assignment."""
    lines = [
        "    layout->input  = layout->layers[0].x;",
        f"    layout->target = (f_vector_t){{TARGET, {plan['output_len']}}};",
        "",
    ]
    return "\n".join(lines)


def generate_g_rnn_vtable():
    """Generate g_rnn_vtable call."""
    return "    g_rnn_vtable(&layout->rnn);\n"


def generate_composite_fields(plan):
    """Generate composite RNN field assignment before Create."""
    lines = []
    lines.append(f"    layout->rnn.active_len = {plan['active_len']};")

    if plan["has_dense"]:
        lines.append("    layout->pages = (g_pages_t){PAGE, " + str(plan["n_dense_pages"]) + "};")
        lines.append("    layout->rnn.loss_type = LOSS_MSE;  /* ignored in dense mode */")
        lines.append(
            f"    layout->rnn.dense_resources = "
            f"(g_mlp_resources_t){{DENSE_LAYERS, DENSE_NEURONS, {plan['n_dense_pages']}}};"
        )
        lines.append(
            f"    layout->rnn.dense.loss_type     = {plan['loss_type']};"
        )
        lines.append(
            f"    layout->rnn.dense.lr_decay      = {_c_float(plan['lr_decay'])};"
        )
        lines.append(
            f"    layout->rnn.dense.lr_multiplier = {_c_float(plan['lr_multiplier'])};"
        )
    else:
        lines.append("    layout->pages = (g_pages_t){NULL, 0};")
        lines.append(f"    layout->rnn.loss_type = {plan['loss_type']};")

    lines.append("")
    return "\n".join(lines)


def generate_create_rnn(plan):
    """Generate the g_rnn_t Create() call."""
    pages_arg = "&layout->pages" if plan["has_dense"] else "NULL"
    lines = [
        "    if (!layout->rnn.Create(",
        "            &layout->rnn,",
        "            layout->layers,",
        "            RNN_LAYER_COUNT,",
        f"            {pages_arg})) {{",
        "        rnn_layout_destroy(layout);",
        "        return false;",
        "    }",
        "",
    ]
    return "\n".join(lines)


def generate_apply_defaults_call():
    """Generate the apply_training_defaults call."""
    return "    rnn_layout_apply_training_defaults(layout);\n"


def generate_header_text(plan, date):
    """Generate the complete header text."""
    year = date.rsplit(" ", 1)[-1] if date else datetime.datetime.now().strftime("%Y")
    n_layers = len(plan["layers"])
    has_dense = 1 if plan["has_dense"] else 0
    n_dense_pages = plan["n_dense_pages"]
    return HEADER_H.format(
        date=date,
        year=year,
        n_layers=n_layers,
        has_dense=has_dense,
        n_dense_pages=n_dense_pages,
        seq_len=plan["seq_len"],
        active_len=plan["active_len"],
        input_size=plan["input_size"],
        input_len=plan["input_len"],
        output_size=plan["output_size"],
        output_len=plan["output_len"],
        loss_type=plan["loss_type"],
        lr_decay=plan["lr_decay"],
        lr_multiplier=plan["lr_multiplier"],
    )


def generate_source_text(plan, date):
    """Generate the complete source text."""
    year = date.rsplit(" ", 1)[-1] if date else datetime.datetime.now().strftime("%Y")
    data_arrays = generate_storage(plan)
    elman_init = generate_elman_init(plan)
    chain_alias = generate_chain_alias(plan)
    dense_init = generate_dense_init(plan)
    create_layers = generate_create_layers(plan)
    public_views = generate_public_views(plan)
    g_rnn_vtable = generate_g_rnn_vtable()
    composite_fields = generate_composite_fields(plan)
    create_rnn = generate_create_rnn(plan)
    apply_defaults = generate_apply_defaults_call()

    return HEADER_C.format(
        date=date,
        year=year,
        data_arrays=data_arrays,
        elman_init=elman_init,
        chain_alias=chain_alias,
        dense_init=dense_init,
        create_layers=create_layers,
        public_views=public_views,
        g_rnn_vtable=g_rnn_vtable,
        composite_fields=composite_fields,
        create_rnn=create_rnn,
        apply_defaults=apply_defaults,
    )


def render_files(plan, date=None):
    """Return the complete rnn_layout.h and rnn_layout.c text."""
    valid_losses = {"LOSS_MSE", "LOSS_CROSS_ENTROPY"}
    if plan["loss_type"] not in valid_losses:
        raise ValueError(
            f"loss_type must be one of {sorted(valid_losses)}; got {plan['loss_type']!r}."
        )
    date = date or datetime.datetime.now().strftime("%B, %Y")
    header = generate_header_text(plan, date)
    source = generate_source_text(plan, date)
    return header, source

# ------------------------------------------------------------------------------
# CLI helpers
# ------------------------------------------------------------------------------

def _optional_int_list(text, option, parser):
    """Parse a comma-separated int list, or return None when not given."""
    if text is None:
        return None
    parts = [p.strip() for p in str(text).split(",") if p.strip()]
    if not parts:
        return None
    values = []
    for part in parts:
        n = _json_int(part)
        if n is None or n < 1:
            parser.error(f"{option} must list whole numbers >= 1.")
        values.append(n)
    return values


def _optional_float_list(text, option, parser):
    """Parse a comma-separated float list, or return None when not given."""
    if text is None:
        return None
    parts = [p.strip() for p in str(text).split(",") if p.strip()]
    if not parts:
        return None
    values = []
    for part in parts:
        number = _json_float(part)
        if number is None:
            parser.error(f"{option} must list finite numbers.")
        values.append(number)
    return values


def _parse_rnn_af_args(text, activations, sizes, label_prefix, count_name):
    """Parse Elman AF args from JSON or ';'/',' separated layer values.

    sizes is a per-layer list of neuron counts (hidden_size or out_size).
    """
    if text is None:
        return None
    raw = text.strip()
    if raw.startswith("["):
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"--af-args is not valid JSON: {exc}") from exc
        if not isinstance(data, list) or len(data) != len(activations):
            raise ValueError(f"{label_prefix} count must match {count_name}.")
        out = []
        for i, (act, item) in enumerate(zip(activations, data), 1):
            neurons = sizes[i - 1]
            label = f"{label_prefix} {i} ({act})"
            if not isinstance(item, list) or not item:
                raise ValueError(f"{label}: AF args must be a non-empty list of numbers.")
            values = []
            for value in item:
                number = _json_float(value)
                if number is None:
                    raise ValueError(f"{label}: AF args must be finite numbers.")
                values.append(number)
            _validate_af_args_values(values, act, neurons, label)
            if act in ("LEAKY_RELU", "ELU") and len(values) < 1:
                raise ValueError(f"{label}: {act} requires at least one AF arg.")
            out.append(values)
        return out
    segments = raw.split(";")
    if len(segments) != len(activations):
        raise ValueError(
            f"{label_prefix} needs {len(activations)} layer entries separated by ';'."
        )
    values = []
    for i, (seg, act) in enumerate(zip(segments, activations), 1):
        neurons = sizes[i - 1]
        values.append(
            parse_af_args_text(seg, act, neurons, f"{label_prefix} {i} ({act})")
        )
    return values


def _apply_cli_overrides(data, args):
    """Apply CLI option overrides to a loaded/default data dict."""
    n_layers = len(data["layers"])

    if args.seq_len is not None:
        data["seq_len"] = args.seq_len
    if args.active_len is not None:
        data["active_len"] = args.active_len
    if args.task is not None:
        data["task"] = args.task
    if args.loss is not None:
        data["loss"] = args.loss
    if args.momentum is not None:
        data["momentum"] = args.momentum
    if args.lr_decay is not None:
        data["lr_decay"] = args.lr_decay
    if args.lr_multiplier is not None:
        data["lr_multiplier"] = args.lr_multiplier

    # Per-layer list overrides
    list_map = {
        "in_sizes": "in_size",
        "hidden_sizes": "hidden_size",
        "out_sizes": "out_size",
        "act_h": "act_h",
        "act_y": "act_y",
        "learning_rates": "lr",
        "momentums": "momentum",
        "lr_bases": "lr_base",
        "lr_decays": "lr_decay",
        "lr_multipliers": "lr_multiplier",
    }
    for attr, key in list_map.items():
        values = getattr(args, attr, None)
        if values is not None:
            if len(values) != n_layers:
                parser_error = (
                    f"--{attr} needs {n_layers} values (one per Elman layer), "
                    f"got {len(values)}."
                )
                raise ValueError(parser_error)
            for i, value in enumerate(values):
                data["layers"][i][key] = value

    # AF args overrides
    if args.af_h_args is not None:
        acts = [layer["act_h"] for layer in data["layers"]]
        sizes = [layer["hidden_size"] for layer in data["layers"]]
        parsed = _parse_rnn_af_args(
            args.af_h_args, acts, sizes, "Elman hidden AF args", "hidden layers"
        )
        if parsed is not None:
            for i, layer in enumerate(data["layers"]):
                layer["af_h_args"] = list(parsed[i])
    if args.af_y_args is not None:
        acts = [layer["act_y"] for layer in data["layers"]]
        sizes = [layer["out_size"] for layer in data["layers"]]
        parsed = _parse_rnn_af_args(
            args.af_y_args, acts, sizes, "Elman output AF args", "output layers"
        )
        if parsed is not None:
            for i, layer in enumerate(data["layers"]):
                layer["af_y_args"] = list(parsed[i])

    # MLP head overrides
    if args.dense_layers is not None:
        data["dense"] = data.get("dense") or {}
        data["dense"]["layers"] = args.dense_layers
    if args.dense_activations is not None:
        if data["dense"] is None:
            raise ValueError("--dense-activations requires --dense-layers.")
        data["dense"]["activations"] = args.dense_activations
    if args.dense_learning_rates is not None:
        if data["dense"] is None:
            raise ValueError("--dense-learning-rates requires --dense-layers.")
        data["dense"]["learning_rates"] = args.dense_learning_rates
    if args.dense_momentums is not None:
        if data["dense"] is None:
            raise ValueError("--dense-momentums requires --dense-layers.")
        data["dense"]["momentums"] = args.dense_momentums
    if args.dense_lr_bases is not None:
        if data["dense"] is None:
            raise ValueError("--dense-lr-bases requires --dense-layers.")
        data["dense"]["lr_bases"] = args.dense_lr_bases
    if args.dense_af_args is not None:
        if data["dense"] is None:
            raise ValueError("--dense-af-args requires --dense-layers.")
        acts = data["dense"]["activations"]
        sizes = data["dense"]["layers"]
        parsed = parse_af_args_spec(
            args.dense_af_args, acts, sizes,
            label_prefix="Dense", count_name="dense pages"
        )
        data["dense"]["af_args"] = parsed

    return data


def _run_cli_wizard(data):
    """Easy text wizard for RNN topology."""
    print("RNN layout wizard (press Enter to keep suggested value)")

    task = _ask_choice("Task", ["classification", "regression"], data["task"])
    data["task"] = task

    loss = _ask_choice("Loss", ["auto", "LOSS_MSE", "LOSS_CROSS_ENTROPY"], data["loss"] or "auto")
    data["loss"] = loss if loss != "auto" else None

    seq_len = _ask_int("Sequence length", min_value=1, default=data["seq_len"])
    data["seq_len"] = seq_len

    default_active = min(data["active_len"], seq_len)
    active_len = _ask_int("Active length (<= seq_len)", min_value=1, default=default_active)
    if active_len > seq_len:
        print(f"Clamping active_len to {seq_len}.")
        active_len = seq_len
    data["active_len"] = active_len

    data["momentum"] = _ask_float("Momentum", data["momentum"], min_value=0.0, max_exclusive=1.0)
    data["lr_decay"] = _ask_float("LR decay", data["lr_decay"], min_exclusive=0.0)
    data["lr_multiplier"] = _ask_float("LR multiplier", data["lr_multiplier"], min_value=0.0)

    n_layers = len(data["layers"])
    print(f"\nConfiguring {n_layers} Elman layer(s):")
    for i, layer in enumerate(data["layers"], 1):
        print(f"\n-- Layer {i} --")
        if i == 1:
            layer["in_size"] = _ask_int("Input size", min_value=1, default=layer["in_size"])
        else:
            layer["in_size"] = data["layers"][i - 2]["out_size"]
            print(f"  Input size (chained) = {layer['in_size']}")
        layer["hidden_size"] = _ask_int("Hidden size", min_value=1, default=layer["hidden_size"])
        layer["out_size"] = _ask_int("Output size", min_value=1, default=layer["out_size"])
        layer["act_h"] = _ask_activation("Hidden activation", layer["act_h"], ELMAN_HIDDEN_ACTIVATIONS)
        layer["act_y"] = _ask_activation("Output activation", layer["act_y"], ELMAN_OUTPUT_ACTIVATIONS)
        layer["af_h_args"] = parse_af_args_text(
            _ask_text(f"Hidden AF args ({layer['act_h']})", format_af_args(layer["af_h_args"])),
            layer["act_h"], layer["hidden_size"], f"Layer {i} af_h_args"
        )
        layer["af_y_args"] = parse_af_args_text(
            _ask_text(f"Output AF args ({layer['act_y']})", format_af_args(layer["af_y_args"])),
            layer["act_y"], layer["out_size"], f"Layer {i} af_y_args"
        )
        layer["lr"] = _ask_float("Learning rate", layer["lr"], min_value=0.0)
        layer["lr_base"] = _ask_float("LR base", layer["lr_base"], min_value=0.0)
        layer["lr_decay"] = _ask_float("LR decay", layer["lr_decay"], min_value=0.0)
        layer["lr_multiplier"] = _ask_float("LR multiplier", layer["lr_multiplier"], min_value=0.0)
        layer["momentum"] = _ask_float("Momentum", layer["momentum"], min_value=0.0, max_exclusive=1.0)

    # MLP head
    add_dense = _ask_choice("Add MLP head?", ["no", "yes"], "yes" if data["dense"] else "no")
    if add_dense == "yes":
        if data["dense"] is None:
            expected_input = seq_len * data["layers"][-1]["out_size"]
            hidden1 = max(8, expected_input // 2)
            out_n = max(2, expected_input // 4)
            act_y = default_output_activation(task, out_n)
            data["dense"] = {
                "layers": [expected_input, hidden1, out_n],
                "activations": [DENSE_HIDDEN_DEFAULT, act_y],
                "learning_rates": [0.005, 0.01],
                "momentums": [0.0, 0.0],
                "lr_bases": [0.005, 0.01],
                "af_args": [
                    default_af_args(DENSE_HIDDEN_DEFAULT, hidden1),
                    default_af_args(act_y, out_n),
                ],
            }
        d = data["dense"]
        n_pages = len(d["layers"]) - 1
        print(f"\nConfiguring {n_pages} dense page(s):")
        for j in range(n_pages):
            print(f"\n-- MLP page {j} --")
            d["activations"][j] = _ask_activation("Activation", d["activations"][j], DENSE_ACTIVATIONS)
            d["learning_rates"][j] = _ask_float("Learning rate", d["learning_rates"][j], min_value=0.0)
            d["momentums"][j] = _ask_float("Momentum", d["momentums"][j], min_value=0.0, max_exclusive=1.0)
            d["lr_bases"][j] = _ask_float("LR base", d["lr_bases"][j], min_value=0.0)
            d["af_args"][j] = parse_af_args_text(
                _ask_text(f"AF args ({d['activations'][j]})", format_af_args(d["af_args"][j])),
                d["activations"][j], d["layers"][j + 1], f"MLP page {j} af_args"
            )
    else:
        data["dense"] = None

    return data


def _ask_text(prompt, default):
    """Read a line of text from stdin, returning default on empty input."""
    try:
        line = input(f"{prompt} [{default}]: ").strip()
    except EOFError:
        return default
    return line if line else default


def _run_manual_wizard(data):
    """Detailed interactive prompts for every field (alias of CLI wizard)."""
    return _run_cli_wizard(data)


def _parse_int(text, label, min_value=None, max_value=None):
    try:
        value = int(str(text).strip())
    except Exception as exc:
        raise ValueError(f"{label} must be an integer.") from exc
    if min_value is not None and value < min_value:
        raise ValueError(f"{label} must be >= {min_value}.")
    if max_value is not None and value > max_value:
        raise ValueError(f"{label} must be <= {max_value}.")
    return value


def _parse_float(text, label, min_value=None, max_value=None, max_exclusive=None):
    try:
        value = float(str(text).strip())
    except Exception as exc:
        raise ValueError(f"{label} must be a number.") from exc
    if min_value is not None and value < min_value:
        raise ValueError(f"{label} must be >= {min_value}.")
    if max_value is not None and value > max_value:
        raise ValueError(f"{label} must be <= {max_value}.")
    if max_exclusive is not None and value >= max_exclusive:
        raise ValueError(f"{label} must be < {max_exclusive}.")
    return value



# ------------------------------------------------------------------------------
# Flet UI
# ------------------------------------------------------------------------------

def render_rnn_network_flet(data):
    """Build a vertical RNN topology view as tiles (CNN-style blocks)."""
    layers = data.get("layers", [])
    dense = data.get("dense")
    seq_len = data.get("seq_len", 0)
    active_len = data.get("active_len", 0)

    def block(title, shape, details, color):
        return ft.Container(
            content=ft.Column(
                [
                    ft.Row(
                        [
                            ft.Text(title, color=color, weight=ft.FontWeight.BOLD, font_family=MONO, size=12),
                            ft.Text(f"  {shape}", color=ft.Colors.WHITE, weight=ft.FontWeight.BOLD, font_family=MONO, size=12),
                        ],
                        spacing=4,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                    *[ft.Text(line, color=ft.Colors.GREY_400, font_family=MONO, size=11) for line in details],
                ],
                spacing=2,
                tight=True,
            ),
            width=360,
            padding=10,
            border=ft.Border.all(1, ft.Colors.GREY_700),
            border_radius=6,
        )

    blocks = []
    if layers:
        in0 = int(layers[0]["in_size"])
        blocks.append(block("INPUT", f"seq {seq_len} x {in0}", [f"active_len: {active_len}", f"input vector: {in0}"], ft.Colors.GREEN_400))
    for i, layer in enumerate(layers):
        in_n = int(layer["in_size"])
        h_n = int(layer["hidden_size"])
        out_n = int(layer["out_size"])
        act_h = str(layer["act_h"]).upper()
        act_y = str(layer["act_y"]).upper()
        details = [
            f"in -> hidden -> out: {in_n} -> {h_n} -> {out_n}",
            f"act_h: {act_h}, act_y: {act_y}",
            f"af_h_args: {format_af_args(layer.get('af_h_args', [0.0]))}",
            f"af_y_args: {format_af_args(layer.get('af_y_args', [0.0]))}",
            f"lr: {layer.get('lr', 0.0)}, momentum: {layer.get('momentum', 0.0)}",
            f"lr_base: {layer.get('lr_base', layer.get('lr', 0.0))}, lr_decay: {layer.get('lr_decay', 1.0)}, lr_mult: {layer.get('lr_multiplier', 1.0)}",
        ]
        blocks.append(block(f"ELMAN {i + 1}", f"h={h_n}, out={out_n}", details, ft.Colors.CYAN_400))

    if dense is not None:
        d_layers = dense.get("layers", [])
        acts = dense.get("activations", [])
        lrs = dense.get("learning_rates", [])
        moms = dense.get("momentums", [])
        lr_bases = dense.get("lr_bases", [])
        af_args = dense.get("af_args", [])
        for j in range(len(d_layers) - 1):
            in_n = int(d_layers[j]); out_n = int(d_layers[j + 1])
            act = str(acts[j]).upper() if j < len(acts) else "LINEAR"
            details = [
                f"in -> out: {in_n} -> {out_n}",
                f"act: {act}, lr: {lrs[j] if j < len(lrs) else 0.0}, momentum: {moms[j] if j < len(moms) else 0.0}",
                f"lr_base: {lr_bases[j] if j < len(lr_bases) else 0.0}",
                f"af_args: {format_af_args(af_args[j]) if j < len(af_args) else format_af_args([0.0])}",
            ]
            label = "OUTPUT" if j == len(d_layers) - 2 else f"HIDDEN {j + 1}"
            blocks.append(block(label, f"{out_n} neurons", details, ft.Colors.GREEN_400))

    if not blocks:
        return ft.Text("No layers defined.", color=ft.Colors.GREY_400)

    controls = []
    for index, item in enumerate(blocks):
        controls.append(item)
        if index < len(blocks) - 1:
            controls.append(ft.Container(content=ft.Text("↓", color=ft.Colors.GREY_500, size=20), width=360, alignment=ft.Alignment.CENTER))
    return ft.Column(controls, spacing=4, scroll=ft.ScrollMode.AUTO, horizontal_alignment=ft.CrossAxisAlignment.START)


if FLET_AVAILABLE:
    class RnnLayoutFletApp:
        """Edit an RNN layout, preview generated C code and write files (CNN-style UI)."""

        def __init__(self, page: ft.Page, data=None, output_dir="."):
            self.page = page
            preset = load_preset("simple")
            src = data or preset
            self.task_name = src.get("task", "classification")
            loss = src.get("loss")
            self.loss_choice = "auto" if loss in (None, "auto") else loss
            self.seq_len_text = str(src.get("seq_len", 16))
            self.active_len_text = str(src.get("active_len", 16))
            self.momentum_text = str(src.get("momentum", 0.0))
            self.lr_decay_text = str(src.get("lr_decay", 1.0))
            self.lr_mult_text = str(src.get("lr_multiplier", 1.0))
            self.layers = [self._layer_row_from_spec(l) for l in src.get("layers", preset["layers"])]
            self.dense_rows = self._dense_rows_from_spec(src.get("dense"), src.get("task", "classification"), self.layers)
            self.expanded_layer_indices = set()
            self.expanded_dense_indices = set()
            self.active_section = "layers"
            self.outdir_text = output_dir or "."
            self.layout_path = None

            # control refs
            self.layer_rows_column = None
            self.dense_rows_column = None
            self.sections = {}
            self.status_text = None
            self.network_view = None
            self.h_view = None
            self.c_view = None
            self.file_picker = None
            self.task_dd = None
            self.loss_dd = None
            self.seq_len_field = None
            self.active_len_field = None
            self.momentum_field = None
            self.lr_decay_field = None
            self.lr_mult_field = None
            self.output_dir_field = None
            self.left_panel = None
            self.left_panel_width = 760
            self._field_controls = {}
            self._preview_revision = 0

        @staticmethod
        def _layer_row_from_spec(layer):
            return {
                "in_size": str(layer.get("in_size", 1)),
                "hidden_size": str(layer.get("hidden_size", 8)),
                "out_size": str(layer.get("out_size", 1)),
                "act_h": str(layer.get("act_h", "TANH")).upper(),
                "act_y": str(layer.get("act_y", "LINEAR")).upper(),
                "af_h_args": format_af_args(layer.get("af_h_args", [0.0])),
                "af_y_args": format_af_args(layer.get("af_y_args", [0.0])),
                "lr": str(layer.get("lr", 0.01)),
                "lr_base": str(layer.get("lr_base", layer.get("lr", 0.01))),
                "momentum": str(layer.get("momentum", 0.0)),
                "lr_decay": str(layer.get("lr_decay", 1.0)),
                "lr_multiplier": str(layer.get("lr_multiplier", 1.0)),
            }

        @staticmethod
        def _dense_rows_from_spec(dense, task, layers):
            if dense is None:
                return []
            rows = []
            sizes = dense.get("layers", [])
            acts = dense.get("activations", [])
            lrs = dense.get("learning_rates", [])
            moms = dense.get("momentums", [])
            bases = dense.get("lr_bases", lrs)
            args = dense.get("af_args", [])
            for j in range(len(sizes) - 1):
                rows.append({
                    "out_size": str(sizes[j + 1]),
                    "act": str(acts[j]).upper() if j < len(acts) else default_output_activation(task, sizes[j + 1]),
                    "lr": str(lrs[j] if j < len(lrs) else 0.01),
                    "momentum": str(moms[j] if j < len(moms) else 0.0),
                    "lr_base": str(bases[j] if j < len(bases) else (lrs[j] if j < len(lrs) else 0.01)),
                    "af_args": format_af_args(args[j] if j < len(args) else [0.0]),
                })
            return rows

        def _apply_theme(self):
            theme = ft.Theme(color_scheme_seed=ft.Colors.INDIGO)
            self.page.theme = theme
            self.page.dark_theme = theme

        def _toggle_theme_mode(self, _e=None):
            self.page.theme_mode = ft.ThemeMode.LIGHT if self.page.theme_mode == ft.ThemeMode.DARK else ft.ThemeMode.DARK
            self._safe_update()

        def build(self):
            self.page.title = "RNN layout generator"
            self.page.theme_mode = ft.ThemeMode.DARK
            self.page.padding = 10
            try:
                self.page.window.width = 1440
                self.page.window.height = 900
                self.page.window.update()
            except AttributeError:
                self.page.window_width = 1440
                self.page.window_height = 900
            self._apply_theme()
            self.file_picker = ft.FilePicker()
            self.page.services.append(self.file_picker)

            header = ft.Row(
                [
                    ft.Column([
                        ft.Text("RNN layout generator", size=20, weight=ft.FontWeight.BOLD),
                        ft.Text("writes rnn_layout.h and rnn_layout.c", size=12, color=ft.Colors.GREY_500),
                    ], spacing=0, expand=True),
                    ft.IconButton(icon=ft.Icons.DARK_MODE, tooltip="Toggle theme", on_click=self._toggle_theme_mode, style=BUTTON_CURSOR),
                    ft.Button("Open", icon=ft.Icons.FOLDER_OPEN, on_click=self._on_open_layout, style=BUTTON_CURSOR),
                    ft.Button("Save", icon=ft.Icons.SAVE, on_click=self._on_save_layout, style=BUTTON_CURSOR),
                    ft.FilledButton("Generate", icon=ft.Icons.BUILD, on_click=self._on_generate, style=BUTTON_CURSOR),
                ],
                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            )

            rnn_color = ft.Colors.CYAN_300
            common_color = "#FF8C42"
            dense_color = ft.Colors.GREEN_300

            self.task_dd = make_dropdown(
                label="Task", value=self.task_name, width=170,
                options=[ft.dropdown.Option("classification", "Classification"), ft.dropdown.Option("regression", "Regression")],
                on_select=self._on_task_change,
                label_style=ft.TextStyle(color=common_color), border=ft.OutlineInputBorder(side=ft.BorderSide(color=common_color)),
            )
            self.loss_dd = make_dropdown(
                label="Loss", value=self.loss_choice, width=190,
                options=[ft.dropdown.Option("auto", "Auto"), ft.dropdown.Option("LOSS_MSE", "MSE"), ft.dropdown.Option("LOSS_CROSS_ENTROPY", "Cross-entropy")],
                on_select=self._on_loss_change,
                label_style=ft.TextStyle(color=common_color), border=ft.OutlineInputBorder(side=ft.BorderSide(color=common_color)),
            )
            self.seq_len_field = make_text_field(label="Seq len", value=self.seq_len_text, width=90, on_change=self._on_simple_change,
                label_style=ft.TextStyle(color=rnn_color), border=ft.OutlineInputBorder(side=ft.BorderSide(color=rnn_color)))
            self.active_len_field = make_text_field(label="Active len", value=self.active_len_text, width=100, on_change=self._on_simple_change,
                label_style=ft.TextStyle(color=rnn_color), border=ft.OutlineInputBorder(side=ft.BorderSide(color=rnn_color)))
            self.momentum_field = make_text_field(label="Momentum", value=self.momentum_text, width=110, on_change=self._on_simple_change,
                label_style=ft.TextStyle(color=common_color), border=ft.OutlineInputBorder(side=ft.BorderSide(color=common_color)))
            self.lr_decay_field = make_text_field(label="LR decay", value=self.lr_decay_text, width=110, on_change=self._on_simple_change,
                label_style=ft.TextStyle(color=common_color), border=ft.OutlineInputBorder(side=ft.BorderSide(color=common_color)))
            self.lr_mult_field = make_text_field(label="LR multiplier", value=self.lr_mult_text, width=110, on_change=self._on_simple_change,
                label_style=ft.TextStyle(color=common_color), border=ft.OutlineInputBorder(side=ft.BorderSide(color=common_color)))

            for key, ctrl in [("seq_len", self.seq_len_field), ("active_len", self.active_len_field), ("momentum", self.momentum_field), ("lr_decay", self.lr_decay_field), ("lr_multiplier", self.lr_mult_field)]:
                self._register_field(("global", key), ctrl)

            top_row = ft.Row([self.task_dd, self.loss_dd, self.seq_len_field, self.active_len_field, self.momentum_field, self.lr_decay_field, self.lr_mult_field], spacing=10, wrap=True)
            legend = ft.Row([
                ft.Text("Legend:", size=11, color=ft.Colors.GREY_400),
                ft.Text("Orange: common", size=11, color=common_color),
                ft.Text("Cyan: RNN/Elman", size=11, color=rnn_color),
                ft.Text("Green: MLP head", size=11, color=dense_color),
            ], spacing=12)

            self.layer_rows_column = ft.Column(spacing=4, scroll=ft.ScrollMode.AUTO, expand=True)
            self.dense_rows_column = ft.Column(spacing=4, scroll=ft.ScrollMode.AUTO, expand=True)
            self.status_text = ft.Text("", size=13, font_family=MONO)
            hint = "Click a layer to expand or collapse its properties."
            self.add_dense_button = ft.Button("+ Output", on_click=self._add_dense, style=BUTTON_CURSOR)
            self.sections = {
                "layers": self._make_section("layers", "Elman layers", hint, self.layer_rows_column,
                    [ft.Button("+ Elman", on_click=self._add_layer, style=BUTTON_CURSOR)], title_color=rnn_color),
                "dense": self._make_section("dense", "MLP head", hint, self.dense_rows_column,
                    [self.add_dense_button], title_color=dense_color),
            }

            left_content = ft.Column([
                legend,
                self.sections["layers"]["view"],
                self.sections["dense"]["view"],
                ft.Container(self.status_text, padding=6, border=ft.Border.only(top=ft.BorderSide(1, ft.Colors.GREY_800))),
            ], spacing=6, expand=True)
            self.left_panel = ft.Container(content=ft.Row([left_content], scroll=ft.ScrollMode.AUTO, expand=True), border=ft.Border.all(1, ft.Colors.GREY_700), border_radius=8, padding=10, width=self.left_panel_width)
            self._apply_section_state()

            self.network_view = ft.Container(expand=True)
            self.h_view = ft.Text("", selectable=True, font_family=MONO, size=SRC_SIZE, no_wrap=True, color="#F6F3E8")
            self.c_view = ft.Text("", selectable=True, font_family=MONO, size=SRC_SIZE, no_wrap=True, color="#F6F3E8")

            def scroll_tab(content, bgcolor=None):
                return ft.Container(
                    content=ft.Column([
                        ft.Row([ft.Container(content=content, padding=ft.Padding.only(bottom=24))], scroll=ft.ScrollMode.ALWAYS, vertical_alignment=ft.CrossAxisAlignment.START)
                    ], scroll=ft.ScrollMode.AUTO, expand=True),
                    expand=True, bgcolor=bgcolor, padding=8, alignment=ft.Alignment.TOP_LEFT,
                )

            right_tabs = ft.Tabs(
                length=3, selected_index=0, animation_duration=0, expand=True,
                content=ft.Column(expand=True, controls=[
                    ft.TabBar(tabs=[ft.Tab(label="Network"), ft.Tab(label="rnn_layout.h"), ft.Tab(label="rnn_layout.c")]),
                    ft.TabBarView(expand=True, controls=[
                        scroll_tab(self.network_view),
                        scroll_tab(self.h_view, bgcolor=ft.Colors.BLACK),
                        scroll_tab(self.c_view, bgcolor=ft.Colors.BLACK),
                    ]),
                ]),
            )
            right_panel = ft.Container(content=right_tabs, expand=True, border=ft.Border.all(1, ft.Colors.GREY_700), border_radius=8, padding=4)
            splitter = ft.GestureDetector(
                mouse_cursor=ft.MouseCursor.RESIZE_LEFT_RIGHT, drag_interval=30, on_pan_update=self._on_splitter_drag,
                content=ft.Container(width=14, alignment=ft.Alignment.CENTER, content=ft.Container(width=4, height=56, border_radius=2, bgcolor=ft.Colors.GREY_600)),
            )
            main_row = ft.Row([self.left_panel, splitter, right_panel], spacing=0, expand=True, vertical_alignment=ft.CrossAxisAlignment.STRETCH)
            self.output_dir_field = make_text_field(label="Output directory", value=self.outdir_text, expand=True, on_change=lambda e: setattr(self, "outdir_text", e.control.value))
            bottom_row = ft.Row([self.output_dir_field, ft.Button("Browse", icon=ft.Icons.FOLDER_OPEN, on_click=self._on_browse, style=BUTTON_CURSOR)], spacing=8, vertical_alignment=ft.CrossAxisAlignment.CENTER)
            self.page.add(ft.Column([header, top_row, main_row, bottom_row], spacing=10, expand=True))
            self.page.update()
            self._rebuild_layer_nodes()
            self._rebuild_dense_nodes()
            self._schedule_preview()
        # ---- accordion sections (CNN-style) ----
        def _make_section(self, key, title, hint, rows_column, buttons, title_color=None):
            arrow = ft.Text("▾", size=12, width=16, color=ft.Colors.GREY_400)
            count = ft.Text("", size=11, color=ft.Colors.GREY_500)
            header = ft.Container(
                content=ft.Row([arrow, ft.Text(title, size=14, weight=ft.FontWeight.BOLD, color=title_color), count], spacing=8, vertical_alignment=ft.CrossAxisAlignment.CENTER),
                padding=ft.Padding.symmetric(horizontal=8, vertical=6), border_radius=4, bgcolor=ft.Colors.SURFACE_CONTAINER_HIGHEST,
                on_click=lambda e: self._activate_section(key),
            )
            body = ft.Column([ft.Text(hint, size=11, color=ft.Colors.GREY_500), ft.Container(rows_column, expand=True), ft.Row(buttons, spacing=8)], spacing=6, expand=True)
            view = ft.Column([header, body], spacing=6)
            return {"view": view, "body": body, "arrow": arrow, "count": count}

        def _apply_section_state(self):
            for key, sec in self.sections.items():
                active = key == self.active_section
                sec["view"].expand = active
                sec["body"].visible = active
                sec["arrow"].value = "▾" if active else "▸"
            self._update_section_counts()
            self._safe_update()

        def _activate_section(self, key):
            if key != self.active_section:
                self.active_section = key
                self._apply_section_state()

        def _update_section_counts(self):
            if not self.sections:
                return
            self.sections["layers"]["count"].value = f"{len(self.layers)} layers"
            self.sections["dense"]["count"].value = f"{len(self.dense_rows)} pages" if self.dense_rows else "disabled"

        # ---- tree helpers ----
        def _rebuild_layer_nodes(self, reset=False):
            if reset:
                self.expanded_layer_indices = set()
            self._field_controls = {k: v for k, v in self._field_controls.items() if not (isinstance(k, tuple) and k and k[0] == "layer")}
            self.layer_rows_column.controls = [self._make_layer_node(i) for i in range(len(self.layers))]
            self._update_section_counts()
            self._safe_update()

        def _rebuild_dense_nodes(self, reset=False):
            if reset:
                self.expanded_dense_indices = set()
            self._field_controls = {k: v for k, v in self._field_controls.items() if not (isinstance(k, tuple) and k and k[0] == "dense")}
            # Flip the button text BEFORE building nodes so it always updates,
            # even if a dense node fails to render.
            if hasattr(self, "add_dense_button") and self.add_dense_button is not None:
                self.add_dense_button.content = "+ Output" if not self.dense_rows else "+ Hidden"
                with contextlib.suppress(Exception):
                    self.add_dense_button.update()
            nodes = []
            for i in range(len(self.dense_rows)):
                try:
                    nodes.append(self._make_dense_node(i))
                except Exception as exc:  # noqa: BLE001
                    nodes.append(ft.Text(
                        f"✖ Dense node {i + 1}: {exc}",
                        size=11, color=ft.Colors.RED_400, italic=True,
                    ))
            self.dense_rows_column.controls = nodes
            if not self.dense_rows:
                self.dense_rows_column.controls = [ft.Text("MLP head disabled (RNN-only output).", size=11, color=ft.Colors.GREY_500, italic=True)]
            self._update_section_counts()
            self._safe_update()

        def _toggle_layer(self, i):
            if i in self.expanded_layer_indices:
                self.expanded_layer_indices.remove(i)
            else:
                self.expanded_layer_indices.add(i)
            self._rebuild_layer_nodes()

        def _toggle_dense(self, i):
            if i in self.expanded_dense_indices:
                self.expanded_dense_indices.remove(i)
            else:
                self.expanded_dense_indices.add(i)
            self._rebuild_dense_nodes()

        def _tree_child(self, control):
            return ft.Row([ft.Container(width=1, bgcolor=ft.Colors.GREY_700, height=FIELD_BOX_H), ft.Container(content=control, height=FIELD_BOX_H)], spacing=8, vertical_alignment=ft.CrossAxisAlignment.CENTER)

        def _tree_note(self, text):
            return ft.Row([ft.Container(width=1, bgcolor=ft.Colors.GREY_700, height=18), ft.Text(text, size=11, color=ft.Colors.GREY_500)], spacing=8, vertical_alignment=ft.CrossAxisAlignment.CENTER)

        def _tree_major(self, name, kind, color, index, expanded, on_toggle, on_remove):
            title = ft.Row([
                ft.Text("▾" if expanded else "▸", size=12, width=16, color=ft.Colors.GREY_400),
                ft.Text(name, size=13, weight=ft.FontWeight.BOLD, color=color),
                ft.Text(kind, size=10, color=ft.Colors.GREY_500),
            ], spacing=8, vertical_alignment=ft.CrossAxisAlignment.CENTER)
            return ft.Row([
                ft.Container(content=title, expand=True, on_click=lambda e, idx=index: on_toggle(idx), padding=ft.Padding.symmetric(horizontal=6, vertical=4), border_radius=4, bgcolor=ft.Colors.SURFACE_CONTAINER_HIGHEST),
                ft.IconButton(style=BUTTON_CURSOR, icon=ft.Icons.DELETE, icon_size=16, width=32, on_click=lambda e, idx=index: on_remove(idx)),
            ], spacing=0, vertical_alignment=ft.CrossAxisAlignment.CENTER)

        def _make_layer_node(self, i):
            row = self.layers[i]
            rnn_color = ft.Colors.CYAN_300
            name = f"Elman {i + 1}"
            in_field = make_text_field(label="Input size", value=row["in_size"], width=170, label_style=ft.TextStyle(color=rnn_color), border=ft.OutlineInputBorder(side=ft.BorderSide(color=rnn_color)), content_padding=8, text_size=12, read_only=(i > 0), on_change=lambda e, idx=i: self._set_layer(idx, "in_size", e.control.value))
            hidden_field = make_text_field(label="Hidden size", value=row["hidden_size"], width=170, label_style=ft.TextStyle(color=rnn_color), border=ft.OutlineInputBorder(side=ft.BorderSide(color=rnn_color)), content_padding=8, text_size=12, on_change=lambda e, idx=i: self._set_layer(idx, "hidden_size", e.control.value))
            out_field = make_text_field(label="Output size", value=row["out_size"], width=170, label_style=ft.TextStyle(color=rnn_color), border=ft.OutlineInputBorder(side=ft.BorderSide(color=rnn_color)), content_padding=8, text_size=12, on_change=lambda e, idx=i: self._set_layer(idx, "out_size", e.control.value))
            act_h_dd = make_dropdown(label="act_h", value=row["act_h"], width=170, label_style=ft.TextStyle(color=rnn_color), border=ft.OutlineInputBorder(side=ft.BorderSide(color=rnn_color)), text_size=12, content_padding=8, options=[ft.dropdown.Option(a) for a in sorted(ELMAN_HIDDEN_ACTIVATIONS)], on_select=lambda e, idx=i: self._set_layer(idx, "act_h", e.control.value))
            act_y_dd = make_dropdown(label="act_y", value=row["act_y"], width=170, label_style=ft.TextStyle(color=rnn_color), border=ft.OutlineInputBorder(side=ft.BorderSide(color=rnn_color)), text_size=12, content_padding=8, options=[ft.dropdown.Option(a) for a in sorted(ELMAN_OUTPUT_ACTIVATIONS)], on_select=lambda e, idx=i: self._set_layer(idx, "act_y", e.control.value))
            af_h_field = make_text_field(label="AF h args", value=row.get("af_h_args", ""), width=170, label_style=ft.TextStyle(color=rnn_color), border=ft.OutlineInputBorder(side=ft.BorderSide(color=rnn_color)), content_padding=8, text_size=12, hint_text="default", on_change=lambda e, idx=i: self._set_layer(idx, "af_h_args", e.control.value))
            af_y_field = make_text_field(label="AF y args", value=row.get("af_y_args", ""), width=170, label_style=ft.TextStyle(color=rnn_color), border=ft.OutlineInputBorder(side=ft.BorderSide(color=rnn_color)), content_padding=8, text_size=12, hint_text="default", on_change=lambda e, idx=i: self._set_layer(idx, "af_y_args", e.control.value))
            lr_field = make_text_field(label="LR", value=row["lr"], width=170, label_style=ft.TextStyle(color=rnn_color), border=ft.OutlineInputBorder(side=ft.BorderSide(color=rnn_color)), content_padding=8, text_size=12, on_change=lambda e, idx=i: self._set_layer(idx, "lr", e.control.value))
            lr_base_field = make_text_field(label="LR base", value=row.get("lr_base", ""), width=170, label_style=ft.TextStyle(color=rnn_color), border=ft.OutlineInputBorder(side=ft.BorderSide(color=rnn_color)), content_padding=8, text_size=12, hint_text="same as LR", on_change=lambda e, idx=i: self._set_layer(idx, "lr_base", e.control.value))
            mom_field = make_text_field(label="Momentum", value=row.get("momentum", ""), width=170, label_style=ft.TextStyle(color=rnn_color), border=ft.OutlineInputBorder(side=ft.BorderSide(color=rnn_color)), content_padding=8, text_size=12, hint_text="global", on_change=lambda e, idx=i: self._set_layer(idx, "momentum", e.control.value))
            decay_field = make_text_field(label="LR decay", value=row.get("lr_decay", ""), width=170, label_style=ft.TextStyle(color=rnn_color), border=ft.OutlineInputBorder(side=ft.BorderSide(color=rnn_color)), content_padding=8, text_size=12, hint_text="global", on_change=lambda e, idx=i: self._set_layer(idx, "lr_decay", e.control.value))
            mult_field = make_text_field(label="LR multiplier", value=row.get("lr_multiplier", ""), width=170, label_style=ft.TextStyle(color=rnn_color), border=ft.OutlineInputBorder(side=ft.BorderSide(color=rnn_color)), content_padding=8, text_size=12, hint_text="1", on_change=lambda e, idx=i: self._set_layer(idx, "lr_multiplier", e.control.value))
            for kf, ctrl in [("in_size", in_field),("hidden_size", hidden_field),("out_size", out_field),("act_h", act_h_dd),("act_y", act_y_dd),("af_h_args", af_h_field),("af_y_args", af_y_field),("lr", lr_field),("lr_base", lr_base_field),("momentum", mom_field),("lr_decay", decay_field),("lr_multiplier", mult_field)]:
                self._register_field(("layer", i, kf), ctrl)
            expanded = i in self.expanded_layer_indices
            children = []
            if expanded:
                for ctrl in [in_field, hidden_field, out_field, act_h_dd, act_y_dd, af_h_field, af_y_field, lr_field, lr_base_field, mom_field, decay_field, mult_field]:
                    children.append(self._tree_child(ctrl))
            children.append(self._tree_note("Input size is chained from previous layer output (layer 0 is free). Leave AF args blank for defaults."))
            major = self._tree_major(name, "elman", ft.Colors.CYAN_400, i, expanded, self._toggle_layer, self._remove_layer)
            return ft.Column([major, *children], spacing=8)

        def _make_dense_node(self, i):
            row = self.dense_rows[i]
            dense_color = ft.Colors.GREEN_300
            last = len(self.dense_rows) - 1
            name = "Output" if i == last else f"Hidden {i + 1}"
            out_field = make_text_field(label="Neurons", value=row["out_size"], width=170, label_style=ft.TextStyle(color=dense_color), border=ft.OutlineInputBorder(side=ft.BorderSide(color=dense_color)), content_padding=8, text_size=12, on_change=lambda e, idx=i: self._set_dense(idx, "out_size", e.control.value))
            act_dd = make_dropdown(label="Activation", value=row["act"], width=170, label_style=ft.TextStyle(color=dense_color), border=ft.OutlineInputBorder(side=ft.BorderSide(color=dense_color)), text_size=12, content_padding=8, options=[ft.dropdown.Option(a) for a in sorted(DENSE_ACTIVATIONS)], on_select=lambda e, idx=i: self._set_dense(idx, "act", e.control.value))
            af_field = make_text_field(label="AF args", value=row.get("af_args", ""), width=170, label_style=ft.TextStyle(color=dense_color), border=ft.OutlineInputBorder(side=ft.BorderSide(color=dense_color)), content_padding=8, text_size=12, hint_text="default", on_change=lambda e, idx=i: self._set_dense(idx, "af_args", e.control.value))
            lr_field = make_text_field(label="LR", value=row["lr"], width=170, label_style=ft.TextStyle(color=dense_color), border=ft.OutlineInputBorder(side=ft.BorderSide(color=dense_color)), content_padding=8, text_size=12, on_change=lambda e, idx=i: self._set_dense(idx, "lr", e.control.value))
            mom_field = make_text_field(label="Momentum", value=row.get("momentum", ""), width=170, label_style=ft.TextStyle(color=dense_color), border=ft.OutlineInputBorder(side=ft.BorderSide(color=dense_color)), content_padding=8, text_size=12, hint_text="global", on_change=lambda e, idx=i: self._set_dense(idx, "momentum", e.control.value))
            base_field = make_text_field(label="LR base", value=row.get("lr_base", ""), width=170, label_style=ft.TextStyle(color=dense_color), border=ft.OutlineInputBorder(side=ft.BorderSide(color=dense_color)), content_padding=8, text_size=12, hint_text="same as LR", on_change=lambda e, idx=i: self._set_dense(idx, "lr_base", e.control.value))
            for kf, ctrl in [("out_size", out_field),("act", act_dd),("af_args", af_field),("lr", lr_field),("momentum", mom_field),("lr_base", base_field)]:
                self._register_field(("dense", i, kf), ctrl)
            expanded = i in self.expanded_dense_indices
            children = []
            if expanded:
                for ctrl in [out_field, act_dd, af_field, lr_field, mom_field, base_field]:
                    children.append(self._tree_child(ctrl))
            children.append(self._tree_note("Dense input is chained from last Elman output (seq_len * out)."))
            major = self._tree_major(name, "dense", ft.Colors.GREEN_400, i, expanded, self._toggle_dense, self._remove_dense)
            return ft.Column([major, *children], spacing=8)
        # ---- state updates ----
        def _register_field(self, key, control):
            self._field_controls[key] = control

        def _clear_field_errors(self):
            for control in self._field_controls.values():
                if hasattr(control, "error_text"):
                    control.error_text = None
                if hasattr(control, "error"):
                    control.error = None

        def _set_field_error(self, key, message):
            control = self._field_controls.get(key)
            if control is None:
                return
            if hasattr(control, "error_text"):
                control.error_text = message
            if hasattr(control, "error"):
                control.error = message

        def _set_and_preview(self, name, value):
            setattr(self, name, value)
            self._schedule_preview()

        def _on_task_change(self, e):
            self.task_name = e.control.value
            self._schedule_preview()

        def _on_loss_change(self, e):
            self.loss_choice = e.control.value
            self._schedule_preview()

        def _on_simple_change(self, e):
            self.seq_len_text = self.seq_len_field.value
            self.active_len_text = self.active_len_field.value
            self.momentum_text = self.momentum_field.value
            self.lr_decay_text = self.lr_decay_field.value
            self.lr_mult_text = self.lr_mult_field.value
            self._schedule_preview()

        def _set_layer(self, i, key, value):
            if i < len(self.layers) and isinstance(value, str):
                self.layers[i][key] = value
                # keep chain visible
                if key == "out_size" and i + 1 < len(self.layers):
                    self.layers[i + 1]["in_size"] = value
                    ctrl = self._field_controls.get(("layer", i + 1, "in_size"))
                    if ctrl is not None:
                        ctrl.value = value
                        with contextlib.suppress(Exception):
                            ctrl.update()
            self._schedule_preview()

        def _set_dense(self, i, key, value):
            if i < len(self.dense_rows) and isinstance(value, str):
                self.dense_rows[i][key] = value
            self._schedule_preview()

        def _add_layer(self, e=None):
            if len(self.layers) >= MAX_LAYERS:
                self._show_message("Limit reached", f"At most {MAX_LAYERS} Elman layers are supported.")
                return
            prev_out = int(_to_int(self.layers[-1]["out_size"]) or 1) if self.layers else 1
            hidden = recommend_elman_hidden(prev_out, prev_out)
            act_y = default_output_activation(self.task_name, prev_out)
            self.layers.append(self._layer_row_from_spec({
                "in_size": prev_out, "hidden_size": hidden, "out_size": prev_out,
                "act_h": HIDDEN_DEFAULT, "act_y": act_y,
                "af_h_args": default_af_args(HIDDEN_DEFAULT, hidden),
                "af_y_args": default_af_args(act_y, prev_out),
                "lr": 0.01, "lr_base": 0.01, "lr_decay": self.lr_decay_text, "lr_multiplier": self.lr_mult_text, "momentum": self.momentum_text,
            }))
            self._rebuild_layer_nodes()
            self._schedule_preview()

        def _remove_layer(self, i):
            if i < 0 or i >= len(self.layers):
                return
            if len(self.layers) <= 1:
                self._show_message("Cannot remove", "Keep at least one Elman layer.")
                return
            del self.layers[i]
            # re-chain
            for j in range(1, len(self.layers)):
                self.layers[j]["in_size"] = self.layers[j - 1]["out_size"]
            self._rebuild_layer_nodes(reset=True)
            self._schedule_preview()

        def _add_dense(self, e=None):
            try:
                if len(self.dense_rows) >= MAX_DENSE:
                    self._show_message("Limit reached", f"At most {MAX_DENSE} dense pages are supported.")
                    return
                if not self.dense_rows:
                    # First page = output page (creates MLP head).
                    seq_len = _to_int(self.seq_len_field.value) if self.seq_len_field else _to_int(self.seq_len_text)
                    active_len = _to_int(self.active_len_field.value) if self.active_len_field else _to_int(self.active_len_text)
                    if seq_len is not None and active_len is not None and active_len != seq_len:
                        self.active_len_text = str(seq_len)
                        if self.active_len_field is not None:
                            self.active_len_field.value = str(seq_len)
                            with contextlib.suppress(Exception):
                                self.active_len_field.update()
                    last_out = int(_to_int(self.layers[-1]["out_size"]) or 1) if self.layers else 1
                    act = default_output_activation(self.task_name, last_out)
                    self.dense_rows.append({
                        "out_size": str(last_out), "act": act, "lr": "0.01", "momentum": "0.0", "lr_base": "0.01",
                        "af_args": format_af_args(default_af_args(act, last_out)),
                    })
                else:
                    # Add a hidden page before output.
                    hidden_n = 16
                    act = DENSE_HIDDEN_DEFAULT
                    self.dense_rows.insert(len(self.dense_rows) - 1, {
                        "out_size": str(hidden_n), "act": act, "lr": "0.01", "momentum": "0.0", "lr_base": "0.01",
                        "af_args": format_af_args(default_af_args(act, hidden_n)),
                    })
                # Flip the button immediately so the user sees feedback even if
                # node rendering below fails.
                if hasattr(self, "add_dense_button") and self.add_dense_button is not None:
                    self.add_dense_button.content = "+ Output" if not self.dense_rows else "+ Hidden"
                    with contextlib.suppress(Exception):
                        self.add_dense_button.update()
                self._safe_update()
                self._rebuild_dense_nodes()
                self._safe_update()
                self._schedule_preview()
            except Exception as exc:  # noqa: BLE001
                msg = f"Could not add MLP head page: {exc}"
                if self.status_text is not None:
                    self.status_text.value = f"✖ {msg}"
                    self.status_text.color = ft.Colors.RED_400
                self._show_message("Add MLP head failed", msg)
                self._safe_update()

        def _remove_dense(self, i):
            if i < 0 or i >= len(self.dense_rows):
                return
            del self.dense_rows[i]
            self._rebuild_dense_nodes(reset=True)
            self._schedule_preview()

        # ---- collect / validate ----
        def collect(self):
            self._clear_field_errors()
            errors = []
            def add_error(key, message):
                errors.append(message)
                if key is not None:
                    self._set_field_error(key, message)

            task = self.task_dd.value if self.task_dd else self.task_name
            if task not in ("classification", "regression"):
                task = "classification"
            loss_choice = self.loss_dd.value if self.loss_dd else self.loss_choice
            seq_len = _to_int(self.seq_len_field.value)
            active_len = _to_int(self.active_len_field.value)
            momentum = _to_float(self.momentum_field.value)
            lr_decay = _to_float(self.lr_decay_field.value)
            lr_mult = _to_float(self.lr_mult_field.value)
            if seq_len is None or seq_len < 1:
                add_error(("global", "seq_len"), "Seq len must be a whole number >= 1."); seq_len = seq_len or 1
            if active_len is None or active_len < 1 or (seq_len is not None and active_len > seq_len):
                add_error(("global", "active_len"), "Active len must be a whole number in [1, seq_len]."); active_len = min(active_len or 1, seq_len or 1)
            if momentum is None or not 0 <= momentum < 1:
                add_error(("global", "momentum"), "Momentum must be in [0, 1)."); momentum = 0.0
            if lr_decay is None or lr_decay <= 0:
                add_error(("global", "lr_decay"), "LR decay must be > 0."); lr_decay = 1.0
            if lr_mult is None or lr_mult < 0:
                add_error(("global", "lr_multiplier"), "LR multiplier must be >= 0."); lr_mult = 1.0

            layers = []
            for i, row in enumerate(self.layers):
                in_size = _to_int(row.get("in_size"))
                hidden = _to_int(row.get("hidden_size"))
                out_size = _to_int(row.get("out_size"))
                if in_size is None or in_size < 1: add_error(("layer", i, "in_size"), f"Layer {i+1}: in_size must be >= 1."); in_size = 1
                if hidden is None or hidden < 1: add_error(("layer", i, "hidden_size"), f"Layer {i+1}: hidden_size must be >= 1."); hidden = 1
                if out_size is None or out_size < 1: add_error(("layer", i, "out_size"), f"Layer {i+1}: out_size must be >= 1."); out_size = 1
                if i > 0:
                    prev_out = layers[i-1]["out_size"]
                    if in_size != prev_out:
                        # enforce chain silently
                        in_size = prev_out
                        row["in_size"] = str(prev_out)
                        ctrl = self._field_controls.get(("layer", i, "in_size"))
                        if ctrl is not None: ctrl.value = str(prev_out)
                act_h = str(row.get("act_h", "TANH")).upper()
                act_y = str(row.get("act_y", "LINEAR")).upper()
                if act_h not in ELMAN_HIDDEN_ACTIVATIONS: add_error(("layer", i, "act_h"), f"Layer {i+1}: bad act_h."); act_h = "TANH"
                if act_y not in ELMAN_OUTPUT_ACTIVATIONS: add_error(("layer", i, "act_y"), f"Layer {i+1}: bad act_y."); act_y = "LINEAR"
                lr = _to_float(row.get("lr"))
                lr_base = _to_float(row.get("lr_base")) if str(row.get("lr_base", "")).strip() else lr
                mom = _to_float(row.get("momentum")) if str(row.get("momentum", "")).strip() else momentum
                decay = _to_float(row.get("lr_decay")) if str(row.get("lr_decay", "")).strip() else lr_decay
                mult = _to_float(row.get("lr_multiplier")) if str(row.get("lr_multiplier", "")).strip() else lr_mult
                if lr is None or lr < 0: add_error(("layer", i, "lr"), f"Layer {i+1}: lr must be >= 0."); lr = 0.0
                if lr_base is None or lr_base < 0: add_error(("layer", i, "lr_base"), f"Layer {i+1}: lr_base must be >= 0."); lr_base = lr
                if mom is None or not 0 <= mom < 1: add_error(("layer", i, "momentum"), f"Layer {i+1}: momentum must be in [0,1)."); mom = momentum
                if decay is None or decay <= 0: add_error(("layer", i, "lr_decay"), f"Layer {i+1}: lr_decay must be > 0."); decay = lr_decay
                if mult is None or mult < 0: add_error(("layer", i, "lr_multiplier"), f"Layer {i+1}: lr_multiplier must be >= 0."); mult = lr_mult
                try:
                    af_h_args = parse_af_args_text(row.get("af_h_args", ""), act_h, hidden, f"Layer {i+1} af_h_args")
                except Exception as exc:  # noqa: BLE001
                    add_error(("layer", i, "af_h_args"), str(exc)); af_h_args = default_af_args(act_h, hidden)
                try:
                    af_y_args = parse_af_args_text(row.get("af_y_args", ""), act_y, out_size, f"Layer {i+1} af_y_args")
                except Exception as exc:  # noqa: BLE001
                    add_error(("layer", i, "af_y_args"), str(exc)); af_y_args = default_af_args(act_y, out_size)
                layers.append({
                    "in_size": in_size, "hidden_size": hidden, "out_size": out_size,
                    "act_h": act_h, "act_y": act_y, "af_h_args": af_h_args, "af_y_args": af_y_args,
                    "lr": lr, "lr_base": lr_base, "lr_decay": decay, "lr_multiplier": mult, "momentum": mom,
                })

            dense = None
            if self.dense_rows:
                dense_in = (seq_len or 1) * (layers[-1]["out_size"] if layers else 1)
                sizes = [dense_in]
                activations = []; lrs = []; moms = []; bases = []; af_args = []
                for j, row in enumerate(self.dense_rows):
                    out_n = _to_int(row.get("out_size"))
                    if out_n is None or out_n < 1: add_error(("dense", j, "out_size"), f"Dense {j+1}: neurons must be >= 1."); out_n = 1
                    sizes.append(out_n)
                    act = str(row.get("act", "LINEAR")).upper()
                    if act not in DENSE_ACTIVATIONS: add_error(("dense", j, "act"), f"Dense {j+1}: bad activation."); act = "LINEAR"
                    activations.append(act)
                    lr = _to_float(row.get("lr"))
                    mom = _to_float(row.get("momentum")) if str(row.get("momentum", "")).strip() else 0.0
                    base = _to_float(row.get("lr_base")) if str(row.get("lr_base", "")).strip() else lr
                    if lr is None or lr < 0: add_error(("dense", j, "lr"), f"Dense {j+1}: lr must be >= 0."); lr = 0.0
                    if mom is None or not 0 <= mom < 1: add_error(("dense", j, "momentum"), f"Dense {j+1}: momentum must be in [0,1)."); mom = 0.0
                    if base is None or base < 0: add_error(("dense", j, "lr_base"), f"Dense {j+1}: lr_base must be >= 0."); base = lr
                    lrs.append(lr); moms.append(mom); bases.append(base)
                    try:
                        af_args.append(parse_af_args_text(row.get("af_args", ""), act, out_n, f"Dense {j+1} af_args"))
                    except Exception as exc:  # noqa: BLE001
                        add_error(("dense", j, "af_args"), str(exc)); af_args.append(default_af_args(act, out_n))
                dense = {"layers": sizes, "activations": activations, "learning_rates": lrs, "momentums": moms, "lr_bases": bases, "af_args": af_args}

            if not layers:
                add_error(None, "Add at least one Elman layer.")
            if errors:
                return None, errors

            data = {
                "type": LAYOUT_FILE_TYPE, "version": LAYOUT_FILE_VERSION,
                "task": task, "loss": None if loss_choice == "auto" else loss_choice,
                "seq_len": seq_len, "active_len": active_len,
                "momentum": momentum, "lr_decay": lr_decay, "lr_multiplier": lr_mult,
                "layers": layers, "dense": dense,
            }
            try:
                plan = build_plan(data)
            except ValueError as exc:
                return None, [str(exc)]
            data["loss_resolved"] = plan["loss_type"]
            data["plan"] = plan
            return data, []
        # ---- preview ----
        def _schedule_preview(self):
            try:
                import asyncio as _asyncio
                if hasattr(self, "_preview_task") and self._preview_task and not self._preview_task.done():
                    self._preview_task.cancel()
                self._preview_task = _asyncio.create_task(self._delayed_preview())
            except RuntimeError:
                # fallback sync
                self._update_preview_sync()

        async def _delayed_preview(self):
            import asyncio as _asyncio
            try:
                await _asyncio.sleep(0.15)
                await self._update_preview()
            except Exception:  # noqa: BLE001,S110
                pass

        async def _update_preview(self):
            import asyncio as _asyncio
            if self.status_text is None:
                return
            self._preview_revision += 1
            revision = self._preview_revision
            params, errors = self.collect()
            if errors:
                lines = [f"✖ {msg}" for msg in errors[:6]]
                if len(errors) > 6:
                    lines.append(f"... and {len(errors) - 6} more problems")
                self.status_text.value = "\n".join(lines)
                self.status_text.color = ft.Colors.RED_400
                hint = ft.Text("Fix the highlighted fields to see the preview.", italic=True, color=ft.Colors.GREY_500)
                self.network_view.content = hint
                msg = "Fix the highlighted fields to see the preview."
                self.h_view.spans = []; self.h_view.value = msg
                self.c_view.spans = []; self.c_view.value = msg
                self._safe_update()
                return
            plan = params["plan"]
            header, source = render_files(plan)
            # format and highlight in thread like CNN
            def _hl():
                h_text = clang_format_text(header, RNN_HEADER_NAME)
                c_text = clang_format_text(source, RNN_SOURCE_NAME)
                return (
                    highlight_c_code(h_text, RNN_HEADER_NAME),
                    highlight_c_code(c_text, RNN_SOURCE_NAME),
                )
            try:
                h_spans, c_spans = await _asyncio.to_thread(_hl)
            except Exception:  # noqa: BLE001
                h_text = clang_format_text(header, RNN_HEADER_NAME)
                c_text = clang_format_text(source, RNN_SOURCE_NAME)
                h_spans, c_spans = (
                    highlight_c_code(h_text, RNN_HEADER_NAME),
                    highlight_c_code(c_text, RNN_SOURCE_NAME),
                )
            if revision != self._preview_revision:
                return
            n_layers = len(plan["layers"])
            n_dense = plan["n_dense_pages"]
            mode = f"{n_dense} dense pages" if plan["has_dense"] else "RNN-only"
            lines = [
                "✔ Ready: use Generate, Open, or Save buttons below.",
                f"Task: {plan['task']} · Loss: {plan['loss_type']} ({'chosen by you' if self.loss_choice != 'auto' else 'recommended'})",
                f"seq_len {plan['seq_len']} · active_len {plan['active_len']} · {n_layers} Elman layers · {mode}",
                f"input {plan['input_size']} · output {plan['output_size']} · about {plan['estimated_bytes'] / 1024:,.1f} KiB static float data",
            ]
            for warning in plan_warnings(plan):
                lines.append(f"⚠ {warning}")
            self.status_text.value = "\n".join(lines)
            self.status_text.color = ft.Colors.GREEN_400
            self.network_view.content = render_rnn_network_flet(params)
            self.h_view.value = None; self.h_view.spans = h_spans
            self.c_view.value = None; self.c_view.spans = c_spans
            self._safe_update()

        def _update_preview_sync(self):
            # minimal sync fallback
            params, errors = self.collect()
            if errors:
                self.status_text.value = "\n".join(f"✖ {m}" for m in errors[:5])
                self.status_text.color = ft.Colors.RED_400
                self._safe_update(); return
            plan = params["plan"]
            header, source = render_files(plan)
            h_text = clang_format_text(header, RNN_HEADER_NAME)
            c_text = clang_format_text(source, RNN_SOURCE_NAME)
            self.network_view.content = render_rnn_network_flet(params)
            self.h_view.spans = highlight_c_code(h_text, RNN_HEADER_NAME); self.h_view.value = None
            self.c_view.spans = highlight_c_code(c_text, RNN_SOURCE_NAME); self.c_view.value = None
            self.status_text.value = "✔ Ready."; self.status_text.color = ft.Colors.GREEN_400
            self._safe_update()

        # ---- dialogs / misc ----
        def _on_splitter_drag(self, e):
            delta = getattr(e, "delta_x", None)
            if delta is None:
                local_delta = getattr(e, "local_delta", None)
                delta = getattr(local_delta, "x", 0) if local_delta else 0
            new_width = self.left_panel_width + (delta or 0)
            new_width = max(360, min(1200, new_width))
            if new_width == self.left_panel_width or self.left_panel is None:
                return
            self.left_panel_width = new_width
            self.left_panel.width = new_width
            self._safe_update()

        def _safe_update(self):
            try:
                self.page.update()
            except Exception:  # noqa: BLE001,S110
                pass

        def _close_dialog(self, _e=None):
            try:
                self.page.pop_dialog()
            except Exception:  # noqa: BLE001,S110
                pass

        def _show_message(self, title, message):
            dialog = ft.AlertDialog(modal=True, title=ft.Text(title), content=ft.Text(message, selectable=True), actions=[ft.TextButton("OK", on_click=self._close_dialog)])
            self.page.show_dialog(dialog)

        def _show_result_dialog(self, lines):
            content = ft.Column([ft.Text(line, selectable=True, size=13, font_family=MONO) for line in lines], scroll=ft.ScrollMode.AUTO, height=420, spacing=2)
            dialog = ft.AlertDialog(modal=True, title=ft.Text("Files generated"), content=ft.Container(content=content, width=760), actions=[ft.TextButton("OK", on_click=self._close_dialog)])
            self.page.show_dialog(dialog)

        def _confirm_overwrite(self, existing, callback):
            def on_overwrite(_e):
                self._close_dialog(); callback(True)
            def on_cancel(_e):
                self._close_dialog(); callback(False)
            dialog = ft.AlertDialog(modal=True, title=ft.Text("Overwrite existing files?"), content=ft.Text(f"{', '.join(existing)} already exist in the output directory."),
                actions=[ft.TextButton("Cancel", on_click=on_cancel), ft.FilledButton("Overwrite", on_click=on_overwrite, style=BUTTON_CURSOR)])
            self.page.show_dialog(dialog)

        # ---- file actions ----
        def _picker_start_dir(self):
            if self.layout_path:
                return os.path.dirname(self.layout_path)
            raw = self.output_dir_field.value.strip() if self.output_dir_field else "."
            outdir = os.path.abspath(os.path.expanduser(raw or "."))
            return outdir if os.path.isdir(outdir) else os.getcwd()

        def _suggest_save_name(self):
            return os.path.basename(self.layout_path) if self.layout_path else DEFAULT_LAYOUT_FILE

        async def _on_browse(self, e):
            path = await self.file_picker.get_directory_path(dialog_title="Choose output directory", initial_directory=self._picker_start_dir())
            if path:
                self.output_dir_field.value = path
                self.outdir_text = path
                self._safe_update()

        async def _on_open_layout(self, e):
            files = await self.file_picker.pick_files(dialog_title="Open layout (JSON file)", initial_directory=self._picker_start_dir(), file_type=ft.FilePickerFileType.CUSTOM, allowed_extensions=["json"], allow_multiple=False)
            if not files:
                return
            await self._load_chosen(files[0].path)

        async def _load_chosen(self, path):
            try:
                data = load_layout_file(path, layout_from_dict)
            except ValueError as exc:
                self._show_message("Could not open layout", str(exc))
                return
            self.load_layout(data)
            self.layout_path = path
            self._safe_update()

        def load_layout(self, data):
            self.task_name = data.get("task", "classification")
            loss = data.get("loss")
            self.loss_choice = "auto" if loss in (None, "auto") else loss
            self.seq_len_text = str(data.get("seq_len", 16))
            self.active_len_text = str(data.get("active_len", 16))
            self.momentum_text = str(data.get("momentum", 0.0))
            self.lr_decay_text = str(data.get("lr_decay", 1.0))
            self.lr_mult_text = str(data.get("lr_multiplier", 1.0))
            self.layers = [self._layer_row_from_spec(l) for l in data.get("layers", [])]
            self.dense_rows = self._dense_rows_from_spec(data.get("dense"), self.task_name, self.layers)
            self.task_dd.value = self.task_name
            self.loss_dd.value = self.loss_choice
            self.seq_len_field.value = self.seq_len_text
            self.active_len_field.value = self.active_len_text
            self.momentum_field.value = self.momentum_text
            self.lr_decay_field.value = self.lr_decay_text
            self.lr_mult_field.value = self.lr_mult_text
            self._rebuild_layer_nodes(reset=True)
            self._rebuild_dense_nodes(reset=True)
            self._schedule_preview()

        async def _on_save_layout(self, e):
            params, errors = self.collect()
            if errors:
                self._show_message("Cannot save", "\n".join(errors[:10]))
                return
            path = await self.file_picker.save_file(dialog_title="Save layout (JSON file)", file_name=self._suggest_save_name(), initial_directory=self._picker_start_dir(), file_type=ft.FilePickerFileType.CUSTOM, allowed_extensions=["json"])
            if not path:
                return
            if not path.lower().endswith(".json"):
                path += ".json"
            if os.path.exists(path) and path != self.layout_path:
                self._confirm_overwrite([os.path.basename(path)], lambda ok: ok and self._write_layout(params, path))
            else:
                self._write_layout(params, path)

        def _write_layout(self, params, path):
            save_params = dict(params)
            save_params.pop("plan", None); save_params.pop("loss_resolved", None)
            try:
                os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
                save_layout_file(path, layout_to_dict(save_params))
            except OSError as exc:
                self._show_message("Could not save layout", str(exc))
                return
            self.layout_path = path
            self._show_message("Layout saved", f"Saved to:\n{path}")

        def _on_generate(self, e):
            params, errors = self.collect()
            if errors:
                self._show_message("Fix the highlighted fields", "\n".join(errors[:10]))
                return
            outdir = (self.output_dir_field.value.strip() if self.output_dir_field else ".") or "."
            existing = [name for name in (RNN_HEADER_NAME, RNN_SOURCE_NAME) if os.path.exists(os.path.join(outdir, name))]
            if existing:
                self._confirm_overwrite(existing, lambda ok: (ok and self._finish_generate(params, outdir, overwrite=True)))
            else:
                self._finish_generate(params, outdir, overwrite=False)

        def _finish_generate(self, params, outdir, overwrite=False):
            try:
                os.makedirs(outdir, exist_ok=True)
                header, source = render_files(params["plan"])
                messages = write_outputs(outdir, header, source, RNN_HEADER_NAME, RNN_SOURCE_NAME, overwrite=overwrite)
            except OSError as exc:
                self._show_message("Could not write files", str(exc))
                return
            absdir = os.path.abspath(outdir)
            report = [f"Written to {absdir}", ""] + messages
            self._show_result_dialog(report)


    def run_flet_ui(page, data=None, output_dir="."):
        app = RnnLayoutFletApp(page, data=data, output_dir=output_dir)
        app.build()
else:
    def run_flet_ui(page, data=None, output_dir="."):
        raise RuntimeError("Flet is not available")


# ------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------

def main():
    """Parse CLI arguments and generate or launch the layout tool."""
    parser = argparse.ArgumentParser(
        description=(
            "Generate rnn_layout.h/.c (beginner-friendly). Without a mode flag, opens "
            "an interactive Flet UI (needs Flet) or falls back to the simple preset."
        )
    )
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS.keys()),
        default=None,
        help="Non-interactive built-in topology (fallback when not interactive: simple).",
    )
    parser.add_argument(
        "--cli",
        "--wizard",
        dest="cli",
        action="store_true",
        help="Use the easy text setup wizard instead of the Flet UI.",
    )
    parser.add_argument(
        "--manual",
        action="store_true",
        help="Use detailed interactive text prompts for every setting.",
    )
    parser.add_argument(
        "--output-dir",
        default=".",
        help="Directory for rnn_layout.h/.c (default: current directory).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing rnn_layout.h/.c files (default: refuse).",
    )
    parser.add_argument(
        "--seq-len",
        type=_to_int,
        default=None,
        help="Sequence length T (positive integer).",
    )
    parser.add_argument(
        "--active-len",
        type=_to_int,
        default=None,
        help="Active length A in [1, seq_len].",
    )
    parser.add_argument(
        "--task",
        choices=["classification", "regression"],
        default=None,
        help="Task hint for defaults/loss recommendation.",
    )
    parser.add_argument(
        "--loss",
        choices=["auto", "LOSS_MSE", "LOSS_CROSS_ENTROPY"],
        default=None,
        help="Loss; 'auto' infers it (default: auto).",
    )
    parser.add_argument(
        "--momentum",
        type=_to_float,
        default=None,
        help="Momentum in [0, 1).",
    )
    parser.add_argument(
        "--lr-decay",
        type=_to_float,
        default=None,
        help="LR decay in (0, 1].",
    )
    parser.add_argument(
        "--lr-multiplier",
        type=_to_float,
        default=None,
        help="LR multiplier >= 0.",
    )
    parser.add_argument(
        "--in-sizes",
        metavar="LIST",
        default=None,
        help="Comma-separated Elman input sizes, in order.",
    )
    parser.add_argument(
        "--hidden-sizes",
        metavar="LIST",
        default=None,
        help="Comma-separated Elman hidden sizes, in order.",
    )
    parser.add_argument(
        "--out-sizes",
        metavar="LIST",
        default=None,
        help="Comma-separated Elman output sizes, in order.",
    )
    parser.add_argument(
        "--act-h",
        metavar="LIST",
        default=None,
        help="Comma-separated Elman hidden activations, in order.",
    )
    parser.add_argument(
        "--act-y",
        metavar="LIST",
        default=None,
        help="Comma-separated Elman output activations, in order.",
    )
    parser.add_argument(
        "--learning-rates",
        metavar="LIST",
        default=None,
        help="Comma-separated Elman learning rates, in order.",
    )
    parser.add_argument(
        "--momentums",
        metavar="LIST",
        default=None,
        help="Comma-separated Elman momentums, in order.",
    )
    parser.add_argument(
        "--lr-bases",
        metavar="LIST",
        default=None,
        help="Comma-separated Elman LR bases, in order.",
    )
    parser.add_argument(
        "--lr-decays",
        metavar="LIST",
        default=None,
        help="Comma-separated Elman LR decays, in order.",
    )
    parser.add_argument(
        "--lr-multipliers",
        metavar="LIST",
        default=None,
        help="Comma-separated Elman LR multipliers, in order.",
    )
    parser.add_argument(
        "--af-h-args",
        metavar="SPEC",
        default=None,
        help=(
            "Elman hidden AF args: JSON list of lists "
            "(e.g. '[[0.0],[0.01]]') or ';'-separated layers with ',' values "
            "(e.g. 'default;0.01'). Applies to Elman layers in order."
        ),
    )
    parser.add_argument(
        "--af-y-args",
        metavar="SPEC",
        default=None,
        help=(
            "Elman output AF args: JSON list of lists "
            "(e.g. '[[0.0],[0.0,0.0]]') or ';'-separated layers with ',' values "
            "(e.g. 'default;0.0,0.0'). Applies to Elman layers in order."
        ),
    )
    parser.add_argument(
        "--dense-layers",
        metavar="LIST",
        default=None,
        help="Comma-separated dense page neuron counts (input first, output last).",
    )
    parser.add_argument(
        "--dense-activations",
        metavar="LIST",
        default=None,
        help="Comma-separated dense activations (hidden pages, then output).",
    )
    parser.add_argument(
        "--dense-learning-rates",
        metavar="LIST",
        default=None,
        help="Comma-separated dense learning rates, in order.",
    )
    parser.add_argument(
        "--dense-momentums",
        metavar="LIST",
        default=None,
        help="Comma-separated dense momentums, in order.",
    )
    parser.add_argument(
        "--dense-lr-bases",
        metavar="LIST",
        default=None,
        help="Comma-separated dense LR bases, in order.",
    )
    parser.add_argument(
        "--dense-af-args",
        metavar="SPEC",
        default=None,
        help=(
            "MLP head AF args: JSON list of lists "
            "(e.g. '[[0.0],[0.0,0.0]]') or ';'-separated pages with ',' values. "
            "Applies to dense pages in order."
        ),
    )
    parser.add_argument(
        "--load",
        metavar="FILE",
        help="Read network parameters from a JSON file (see --save).",
    )
    parser.add_argument(
        "--save",
        metavar="FILE",
        help="Write network parameters to a JSON file when generating from the command line.",
    )
    parser.add_argument(
        "--suggest",
        action="store_true",
        help="Replace hidden sizes with suggested values.",
    )
    args = parser.parse_args()

    # Load or build initial data
    if args.load is not None:
        data = load_layout_file(args.load, layout_from_dict)
    elif args.preset is not None:
        data = load_preset(args.preset)
    else:
        data = {
            "task": "classification",
            "loss": "auto",
            "seq_len": 16,
            "active_len": 16,
            "momentum": 0.0,
            "lr_decay": 1.0,
            "lr_multiplier": 1.0,
            "layers": [
                {
                    "in_size": 1,
                    "hidden_size": 8,
                    "out_size": 1,
                    "act_h": "TANH",
                    "act_y": "LINEAR",
                    "af_h_args": [0.0],
                    "af_y_args": [0.0],
                    "lr": 0.01,
                    "lr_base": 0.01,
                    "lr_decay": 1.0,
                    "lr_multiplier": 1.0,
                    "momentum": 0.0,
                }
            ],
            "dense": None,
        }

    # Apply CLI overrides (after load/preset)
    try:
        data = _apply_cli_overrides(data, args)
    except ValueError as exc:
        parser.error(str(exc))

    # Suggest
    if args.suggest:
        len(data["layers"])
        for layer in data["layers"]:
            layer["hidden_size"] = recommend_elman_hidden(layer["in_size"], layer["out_size"])
        if data["dense"] is not None:
            d = data["dense"]
            n_in = d["layers"][0]
            n_out = d["layers"][-1]
            n_hidden = len(d["layers"]) - 2
            hidden = []
            for i in range(n_hidden):
                if i == 0:
                    h = (
                        max(4, min(32, n_in * 2))
                        if n_hidden == 1
                        else max(8, min(64, n_in * 2))
                    )
                else:
                    prev = hidden[-1]
                    h = max(4, min(32, (prev + n_out) // 2))
                hidden.append(h)
            d["layers"] = [n_in] + hidden + [n_out]
            d["activations"] = [DENSE_HIDDEN_DEFAULT] * (len(d["layers"]) - 2) + [
                default_output_activation(data["task"], n_out)
            ]
            d["af_args"] = [
                default_af_args(act, d["layers"][i + 1])
                for i, act in enumerate(d["activations"])
            ]

    # Validate + build plan
    try:
        plan = build_plan(data)
    except ValueError as exc:
        parser.error(str(exc))

    for warning in plan_warnings(plan):
        print(f"warning: {warning}")

    # Determine mode
    use_cli = args.cli or args.manual
    use_ui = not use_cli

    if args.cli or args.manual:
        if args.manual:
            data = _run_manual_wizard(data)
        else:
            data = _run_cli_wizard(data)
        try:
            plan = build_plan(data)
        except ValueError as exc:
            parser.error(str(exc))

    if args.save is not None:
        save_layout_file(args.save, layout_to_dict(data))

    if use_ui and flet_available():
        ui_data = data
        ui_out = args.output_dir or "."

        def _main(page: ft.Page):
            run_flet_ui(page, data=ui_data, output_dir=ui_out)

        ft.run(_main)
    elif use_ui:
        # Flet unavailable: fall back to preset or simple generation
        if args.preset is None and args.load is None:
            # No explicit topology: fall back to simple preset
            data = load_preset("simple")
            try:
                plan = build_plan(data)
            except ValueError as exc:
                parser.error(str(exc))
        header, source = render_files(plan)
        messages = write_outputs(
            args.output_dir, header, source,
            RNN_HEADER_NAME, RNN_SOURCE_NAME, overwrite=args.overwrite
        )
        for message in messages:
            print(message)
    else:
        header, source = render_files(plan)
        messages = write_outputs(
            args.output_dir, header, source,
            RNN_HEADER_NAME, RNN_SOURCE_NAME, overwrite=args.overwrite
        )
        for message in messages:
            print(message)


if __name__ == "__main__":
    main()

# -----------------------------------------------------------------------------
# End of File