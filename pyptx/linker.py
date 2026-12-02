"""JIT linking of pyptx modules and cubins (CUDA driver ``cuLink`` API).

Kernels that call device functions reference them as external symbols: the
caller module declares ``.extern .func`` and the definitions live in their
own modules. Such a module cannot be loaded directly (the driver rejects
unresolved symbols), so link the caller with its definition inputs first:

```python
from pyptx import device_function, kernel
from pyptx.linker import link

cubin = link([
    emit(k.module()),            # caller: references only
    add_one.ptx(arch="sm_120"),  # definition: another pyptx module
])
```

Inputs are PTX sources (``str``) or raw device images (``bytes`` — cubin,
fatbin, or relocatable object as produced by ``nvcc``). The result is a
cubin image ready for ``cuModuleLoadData``.

The same flow accepts definitions compiled from CUDA C++ — write the
definition using the generated ``extern "C"`` header, compile with
``nvcc --device-c -cubin`` and pass the ``.cubin`` bytes.

Linking requires a CUDA context (for the target architecture); one is
created implicitly on device 0 if none is current. GPU-only: importing and
calling this module on a machine without a CUDA driver raises ``OSError``.
"""

from __future__ import annotations

import ctypes
from typing import Sequence

# CUjit_input_type (values verified against CUDA 13 headers: cubin is 0,
# ptx is 1 — the opposite of the pre-12.0 ordering often quoted online).
_CU_JIT_INPUT_CUBIN = 0
_CU_JIT_INPUT_PTX = 1

# CUjit_option values used below.
_CU_JIT_INFO_LOG_BUFFER = 3
_CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES = 4
_CU_JIT_ERROR_LOG_BUFFER = 5
_CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES = 6
_CU_JIT_TARGET_FROM_CUCONTEXT = 8

_LOG_SIZE = 8192


def _ensure_context(lib: ctypes.CDLL) -> None:
    """Make a CUDA context current: keep the caller's, else retain device
    0's primary context (the target arch for JIT comes from the context)."""
    ctx = ctypes.c_void_p()
    if lib.cuCtxGetCurrent(ctypes.byref(ctx)) == 0 and ctx.value:
        return
    dev = ctypes.c_int()
    if lib.cuDeviceGet(ctypes.byref(dev), 0) != 0:
        raise RuntimeError("pyptx.linker: no CUDA device visible")
    if lib.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev) != 0:
        raise RuntimeError("pyptx.linker: could not retain a CUDA context")
    if lib.cuCtxSetCurrent(ctx) != 0:
        raise RuntimeError("pyptx.linker: could not activate a CUDA context")


def link(inputs: Sequence[str | bytes]) -> bytes:
    """JIT-link PTX sources and/or device images into one cubin image.

    Args:
        inputs: PTX sources (``str``) and/or raw images (``bytes``, e.g.
            ``.cubin`` / ``.o`` files produced by ``nvcc``). At least one
            input must define every symbol referenced by the others.

    Returns:
        The linked cubin as bytes — pass it to ``cuModuleLoadData``.

    Raises:
        RuntimeError: on any driver error; the message carries the JIT
            error/info logs, e.g. ``Undefined reference to 'f'``.
    """
    if not inputs:
        raise ValueError("pyptx.linker.link: needs at least one input")

    lib = ctypes.CDLL("libcuda.so.1")
    if lib.cuInit(0) != 0:
        raise RuntimeError("pyptx.linker: cuInit failed")
    _ensure_context(lib)

    err_buf = ctypes.create_string_buffer(_LOG_SIZE)
    info_buf = ctypes.create_string_buffer(_LOG_SIZE)
    options = (ctypes.c_uint * 5)(
        _CU_JIT_TARGET_FROM_CUCONTEXT,
        _CU_JIT_ERROR_LOG_BUFFER,
        _CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
        _CU_JIT_INFO_LOG_BUFFER,
        _CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
    )
    values = (ctypes.c_void_p * 5)(
        None,
        ctypes.cast(err_buf, ctypes.c_void_p),
        ctypes.c_void_p(_LOG_SIZE),
        ctypes.cast(info_buf, ctypes.c_void_p),
        ctypes.c_void_p(_LOG_SIZE),
    )

    state = ctypes.c_void_p()
    r = lib.cuLinkCreate(5, options, values, ctypes.byref(state))
    if r != 0:
        raise RuntimeError(f"pyptx.linker: cuLinkCreate failed ({r})")
    try:
        for i, inp in enumerate(inputs):
            if isinstance(inp, str):
                data: bytes = inp.encode()
                kind = _CU_JIT_INPUT_PTX
            else:
                data = bytes(inp)
                kind = _CU_JIT_INPUT_CUBIN
            # Terminate the copy: cuLink's PTX parser treats the input as a
            # C string and reads past a size-exact copy (verified: exact-size
            # buffers fail with spurious "non-ASCII character" ptxas errors,
            # NUL-terminated copies always parse). The size passed below
            # stays the authoritative byte count, so the extra NUL is inert
            # for cubin inputs too.
            buf = ctypes.create_string_buffer(data + b"\x00")
            r = lib.cuLinkAddData(
                state,
                kind,
                buf,
                ctypes.c_size_t(len(data)),
                f"input{i}".encode(),
                0,
                None,
                None,
            )
            if r != 0:
                logs = err_buf.value.decode(errors="replace").strip()
                raise RuntimeError(
                    f"pyptx.linker: cuLinkAddData(input {i}) failed ({r})"
                    + (f": {logs}" if logs else "")
                )
        cubin = ctypes.c_void_p()
        size = ctypes.c_size_t()
        r = lib.cuLinkComplete(state, ctypes.byref(cubin), ctypes.byref(size))
        if r != 0:
            raise RuntimeError(
                f"pyptx.linker: cuLinkComplete failed ({r})\n"
                f"error log: {err_buf.value.decode(errors='replace').strip()}\n"
                f"info log: {info_buf.value.decode(errors='replace').strip()}"
            )
        return ctypes.string_at(cubin, size.value)
    finally:
        lib.cuLinkDestroy(state)
