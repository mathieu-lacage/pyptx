# `pyptx.linker`

> This page is generated from source docstrings and public symbols.

JIT linking of pyptx modules and cubins (CUDA driver ``cuLink`` API).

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

## Public API

- [`link`](#link)

<a id="link"></a>

## `link`

- Kind: `function`

```python
link(inputs: 'Sequence[str | bytes]') -> 'bytes'
```

JIT-link PTX sources and/or device images into one cubin image.

Args:
    inputs: PTX sources (``str``) and/or raw images (``bytes``, e.g.
        ``.cubin`` / ``.o`` files produced by ``nvcc``). At least one
        input must define every symbol referenced by the others.

Returns:
    The linked cubin as bytes — pass it to ``cuModuleLoadData``.

Raises:
    RuntimeError: on any driver error; the message carries the JIT
        error/info logs, e.g. ``Undefined reference to 'f'``.
