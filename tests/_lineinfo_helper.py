"""A helper layer for line-info attribution tests.

Deliberately OUTSIDE pyptx: without a skip filter, its frames take the
blame for the instructions it emits; with
``pyptx.lineinfo.skip_modules(["tests._lineinfo_helper"])`` the blame
moves to the caller's line.
"""

from pyptx import ptx, reg
from pyptx.types import b32


def emit_mov(val: int) -> None:
    r = reg.scalar(b32)
    ptx.mov(b32, r, val)


def emit_two(val: int) -> None:
    r = reg.scalar(b32)
    ptx.mov(b32, r, val)
    ptx.mov(b32, r, val + 1)
