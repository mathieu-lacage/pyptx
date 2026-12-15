"""Line info from the traced Python source.

Turning line info on makes every traced module carry a module-level .file
table and a .loc before each instruction whose source line changed, so
ncu's source view and compute-sanitizer reports point at the line of task
Python code that emitted each instruction.

Three ways in — the explicit argument wins:

    @kernel(lineinfo=True)            # or @device_function(..., lineinfo=True)
    PYPTX_LINEINFO=1                  # whole process
    pyptx.lineinfo.enable()           # in code

At each emit, the hook walks the Python stack outward and takes the first
frame whose file is not inside pyptx, the standard library, or the skip
list; that frame's file and line describe the instruction. The stdlib is
skipped because pyptx's own @contextmanager helpers (ptx.if_, ptx.scope,
...) resume inside contextlib frames, which would otherwise take the
blame for the branches they emit. Projects with a helper layer above the
raw DSL skip it so the blame lands on the task line that called the
helper:

    pyptx.lineinfo.skip_modules(["emk.ptx"])
"""

from __future__ import annotations

import contextlib
import os
import sys
from contextlib import contextmanager
from typing import Sequence

# The installed pyptx package directory: frames from files inside it never
# take the blame. Derived from this module's own location, which keeps the
# module importable while the package is still initializing.
_PKG_DIR = os.path.dirname(os.path.abspath(__file__)) + os.sep
# Likewise the standard library directory (see the module docstring).
_STDLIB_DIR = os.path.dirname(os.path.abspath(contextlib.__file__)) + os.sep

_ENABLED = False  # pyptx.lineinfo.enable()
_SKIP_PREFIXES: tuple[str, ...] = ()
_PINNED: tuple[str, int] | None = None  # pinned_source() inside the block


def enable() -> None:
    """Turn line info on for every trace in this process."""
    global _ENABLED
    _ENABLED = True


def disable() -> None:
    """Turn the process-wide switch back off."""
    global _ENABLED
    _ENABLED = False


def enabled() -> bool:
    """Whether the process-wide switch (enable()) is on."""
    return _ENABLED


def skip_modules(prefixes: Sequence[str]) -> None:
    """Skip the given module name prefixes when attributing lines.

    Frames from these modules never take the blame; the .loc names the
    line in the caller instead. pyptx itself and the stdlib are always
    skipped.
    """
    global _SKIP_PREFIXES
    _SKIP_PREFIXES = tuple(prefixes)


def resolved(explicit: bool | None) -> bool:
    """Resolve the effective switch: explicit argument, then env, then
    the process-wide enable() flag."""
    if explicit is not None:
        return explicit
    if os.environ.get("PYPTX_LINEINFO") == "1":
        return True
    return _ENABLED


def _skip_file(filename: str, module_name: str) -> bool:
    if filename.startswith(_PKG_DIR) or filename.startswith(_STDLIB_DIR):
        return True
    for prefix in _SKIP_PREFIXES:
        if module_name == prefix or module_name.startswith(prefix + "."):
            return True
    return False


@contextmanager
def pinned_source(src: tuple[str, int] | None):
    """Attribute every emit inside the block to ``src`` (path, line),
    whatever the stack says.

    pyptx's own generated instructions — a device function's ``ld.param``
    prologue and ``st.param``/``ret`` epilogue — have no author line in
    the task code. Left to the walk they would take the blame of
    whichever line happened to call ``.ptx()``; pinned to the decorated
    function's ``def`` line they profile the way nvcc attributes a
    function's prologue.
    """
    global _PINNED
    old = _PINNED
    _PINNED = src
    try:
        yield
    finally:
        _PINNED = old


def current_source() -> tuple[str, int] | None:
    """Walk the stack outward; return (absolute path, line) of the first
    frame outside pyptx and the skip list, or None if there is none.

    A pinned_source() block wins over the walk."""
    if _PINNED is not None:
        return _PINNED
    frame = sys._getframe(1)
    while frame is not None:
        code = frame.f_code
        if not _skip_file(code.co_filename, frame.f_globals.get("__name__", "")):
            return os.path.abspath(code.co_filename), frame.f_lineno
        frame = frame.f_back
    return None
