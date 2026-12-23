# @file ui_common.py
#
# @brief Shared UI/CLI helpers for layout generator scripts.
#
# @date December, 2026
# @author Gino Francesco Bogo
# @copyright Copyright (c) 2026 Gino Francesco Bogo. MIT License.
# @version 1.0.0

"""Shared UI/CLI helpers for layout generator scripts."""

from __future__ import annotations

import argparse
import math

try:
    import flet as ft

    FLET_AVAILABLE = True
except ImportError:
    ft = None  # type: ignore[assignment]
    FLET_AVAILABLE = False

MONO = "DejaVu Sans Mono"
SRC_SIZE = 14
FIELD_H = 40
# A Dropdown's `height` also covers the 8 px the floating label takes, so its
# outline is `height - 8`. Both controls use this box height so their outlines
# line up when they sit side by side.
FIELD_BOX_H = FIELD_H + 8

BUTTON_CURSOR = (
    ft.ButtonStyle(mouse_cursor=ft.MouseCursor.CLICK) if FLET_AVAILABLE else None
)


def _coerce_float(value):
    """Coerce a value to a finite float, or return None."""
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _to_int(text):
    """Parse text as an integer, or return None."""
    try:
        return int(str(text).strip())
    except ValueError:
        return None


def _to_float(text):
    """Parse text as a finite float, or return None."""
    return _coerce_float(text)


def _ask_int(prompt, min_value=1, default=None):
    """Prompt for an integer value with optional minimum/default."""
    while True:
        suffix = f" [{default}]" if default is not None else ""
        raw = input(f"{prompt}{suffix}: ").strip()
        if not raw and default is not None:
            return default
        try:
            value = int(raw)
        except ValueError:
            print("Please enter a whole number.")
            continue
        if value < min_value:
            print(f"Please enter a value >= {min_value}.")
            continue
        return value


def _ask_float(prompt, default, min_value=None, max_exclusive=None, min_exclusive=None):
    """Prompt for a float value with optional bounds/default."""
    while True:
        raw = input(f"{prompt} [{default}]: ").strip()
        if not raw:
            value = float(default)
        else:
            try:
                value = float(raw)
            except ValueError:
                print("Please enter a number.")
                continue
        if not math.isfinite(value):
            print("Please enter a finite number.")
            continue
        if min_exclusive is not None and value <= min_exclusive:
            print(f"Please enter a value > {min_exclusive}.")
            continue
        if min_value is not None and value < min_value:
            print(f"Please enter a value >= {min_value}.")
            continue
        if max_exclusive is not None and value >= max_exclusive:
            print(f"Please enter a value < {max_exclusive}.")
            continue
        return value


def _ask_choice(prompt, choices, default):
    """Prompt until the user selects one of the allowed choices."""
    choices_str = "/".join(choices)
    while True:
        raw = input(f"{prompt} ({choices_str}) [{default}]: ").strip().lower()
        if not raw:
            return default
        if raw in choices:
            return raw
        print(f"Please choose one of: {choices_str}.")


def _ask_activation(prompt, default, choices, show_available=True, sort_choices=True):
    """Prompt for a valid activation function name."""
    choice_list = sorted(choices) if sort_choices else list(choices)
    default = default.upper()
    if show_available:
        print(f"  available: {', '.join(choice_list)}")
    while True:
        raw = input(f"{prompt} [{default}]: ").strip().upper()
        if not raw:
            return default
        if raw in choices:
            return raw
        print(f"Please choose one of: {', '.join(choice_list)}")


def highlight_c_code(code, extra_types=()):
    """Return Flet TextSpans for simple C syntax highlighting."""
    import re

    colors = {
        "keyword": "#96CBFE",
        "type": "#FFFFB6",
        "number": "#FF73FD",
        "string": "#A8FF60",
        "comment": "#7C7C7C",
        "preproc": "#C6C5FE",
        "func": "#FFD2A7",
        "text": "#F6F3E8",
    }
    keywords = {
        "if",
        "else",
        "for",
        "while",
        "do",
        "return",
        "switch",
        "case",
        "break",
        "continue",
        "default",
        "goto",
        "sizeof",
        "typedef",
        "struct",
        "enum",
        "union",
        "const",
        "static",
        "extern",
        "void",
        "unsigned",
        "signed",
    }
    types = {
        "int",
        "float",
        "double",
        "char",
        "long",
        "short",
        "size_t",
        "bool",
        "g_mlp_t",
        "g_pages_t",
        "g_page_t",
        "g_layer_t",
        "g_neurons_t",
        "g_neuron_t",
        "g_act_func_type_t",
        "g_cnn_t",
        "g_conv_t",
        "g_pool_t",
        "g_cnn_stage_t",
        "f_vector_t",
        "f_tensor_t",
        "cnn_layout_t",
    }
    types.update(extra_types)
    token_re = re.compile(
        r"(?P<comment>//[^\n]*|/\*.*?\*/)"
        r"|(?P<preproc>^\s*#\s*\w+)"
        r'|(?P<string>"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')'
        r"|(?P<number>\b\d+(?:\.\d+)?(?:f|u)?\b)"
        r"|(?P<ident>\b[A-Za-z_]\w*\b)"
        r"|(?P<space>\s+)"
        r"|(?P<other>.)",
        re.MULTILINE | re.DOTALL,
    )
    spans = []
    for m in token_re.finditer(code):
        kind = m.lastgroup
        text = m.group()
        color = colors["text"]
        if kind == "comment":
            color = colors["comment"]
        elif kind == "preproc":
            color = colors["preproc"]
        elif kind == "string":
            color = colors["string"]
        elif kind == "number":
            color = colors["number"]
        elif kind == "ident":
            if text in keywords:
                color = colors["keyword"]
            elif text in types:
                color = colors["type"]
            elif re.match(r"^[A-Z_][A-Z0-9_]{2,}$", text):
                color = colors["preproc"]
            else:
                # function call heuristic
                rest = code[m.end() : m.end() + 1]
                if rest == "(":
                    color = colors["func"]
        spans.append(
            ft.TextSpan(
                text,
                style=ft.TextStyle(color=color, font_family=MONO, size=SRC_SIZE),
            )
        )
    return spans


def make_text_field(**kwargs):
    """TextField whose outline is FIELD_H high, like make_dropdown()."""
    return ft.TextField(
        dense=True,
        height=FIELD_BOX_H,
        suffix_icon=ft.Container(width=0, height=0),
        suffix_icon_size_constraints=ft.BoxConstraints(min_width=0, min_height=FIELD_H),
        **kwargs,
    )


def make_dropdown(**kwargs):
    """Dropdown whose outline is FIELD_H high (box FIELD_BOX_H)."""
    return ft.Dropdown(dense=True, height=FIELD_BOX_H, **kwargs)


def flet_available(fallback="the text wizard"):
    """Report Flet availability and print a fallback hint."""
    if not FLET_AVAILABLE:
        print(f"Tip: 'pip install flet' enables the Flet UI. Using {fallback}.\n")
        return False
    return True


def _positive_float(text):
    """Parse a positive finite float for argparse."""
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number") from exc
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be a finite value > 0")
    return value

# -----------------------------------------------------------------------------
# End of File
