# @file codefmt.py
#
# @brief C formatting/output helpers shared by layout generators.
#
# @date December, 2026
# @author Gino Francesco Bogo
# @copyright Copyright (c) 2026 Gino Francesco Bogo. MIT License.
# @version 1.0.0

"""C formatting/output helpers shared by layout generators."""

from __future__ import annotations

import os
import shutil
import subprocess

_clang_format_available = None


def clang_format_available():
    """Return True when clang-format is available on PATH."""
    global _clang_format_available
    if _clang_format_available is None:
        _clang_format_available = shutil.which("clang-format") is not None
    return _clang_format_available


def clang_format(path):
    """Format a file in place with clang-format when available."""
    if not clang_format_available():
        return False
    try:
        subprocess.run(["clang-format", "-i", path], check=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def clang_format_text(text, filename):
    """Format C source text with clang-format, or return it unchanged."""
    if not clang_format_available():
        return text
    try:
        result = subprocess.run(
            ["clang-format", f"--assume-filename={filename}"],
            input=text,
            capture_output=True,
            text=True,
            check=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return text
    return result.stdout or text


def write_outputs(output_dir, header, source, header_name, source_name, overwrite=False):
    """Write generated header/source files and return status messages."""
    messages = []
    os.makedirs(output_dir, exist_ok=True)
    for filename, text, kind in (
        (header_name, header, "Header"),
        (source_name, source, "Source"),
    ):
        path = os.path.join(output_dir, filename)
        if os.path.exists(path) and not overwrite:
            messages.append(
                f"{kind} file '{filename}' already exists; skipped "
                "(use --overwrite to replace)."
            )
            continue
        with open(path, "w") as f:
            f.write(text)
        messages.append(f"{kind} file '{filename}' generated successfully.")
        if clang_format(path):
            messages.append(f"  Formatted '{filename}' with clang-format.")
        else:
            messages.append(
                f"  clang-format not available; skipping formatting of '{filename}'."
            )
    return messages

# -----------------------------------------------------------------------------
# End of File
