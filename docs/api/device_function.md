# `pyptx.device_function`

> This page is generated from source docstrings and public symbols.

Device functions: Python-defined PTX ``.func`` definitions.

Define a PTX function once in Python and call it from a pyptx kernel or
from CUDA C++.

```python
from pyptx import device_function, reg, ptx
from pyptx.types import u32


@device_function(args=(u32,), return_type=u32)
def add_one(x):
    r = reg.scalar(u32)
    ptx.add(u32, r, x, 1)
    return r
```

A :func:`device_function`-decorated Python function is traced once into an
``ir.nodes.Function`` with ``is_entry=False`` — a ``.visible .func`` in PTX.
The traced object is used in two ways:

- **Internal — called from pyptx kernels.** Call the object
  inside a ``@kernel`` body. The call emits an ABI-conformant PTX call site
  (``call.uni`` inside a callseq block) and the device function's definition
  is appended to the kernel's module, so a single ``.ptx`` contains the
  ``.entry`` and every ``.func`` it calls. No toolchain is required: the
  existing driver-JIT runtime path (``cuModuleLoadData``) works unchanged.

- **External — called from CUDA C++.** Export the function
  as a standalone PTX module plus an ``extern "C"`` declaration header, then
  compile with ``nvcc --device-c`` and device-link with the caller's
  ``.cu`` translation unit.

The emitted PTX conventions match what NVCC produces:

- Device-function parameters are declared as untyped ``.param .bN`` slots
  (32- and 64-bit scalars only); the access width in ``ld.param`` /
  ``st.param`` carries the interpretation.
- The return value goes through a leading ``(.param .bN <fn>_retval0)``
  group, written with ``st.param`` before ``ret``; void functions carry no
  return group.
- A call site is a ``{ ... }`` block of local ``.param`` declarations with
  ``st.param`` marshalling, ``call.uni (retval0), name, (param0, ...);`` and
  ``ld.param`` for the result. Block-local names may repeat across callseq
  blocks (NVCC does the same).

All of the above was verified against NVCC 13.3 on ``sm_120``.

## Public API

- [`DeviceFunction`](#devicefunction)
- [`device_function`](#device-function)

<a id="devicefunction"></a>

## `DeviceFunction`

- Kind: `class`

```python
class DeviceFunction(fn: 'Callable', args: 'tuple[PtxType, ...]', return_type: 'PtxType | None', arch: 'str | None' = None, version: 'tuple[int, int] | None' = None) -> 'None'
```

A traced PTX device function. Create with :func:`device_function`.

### Members

#### `function() -> 'Function'`

- Kind: `method`

Trace (once) and return the ``ir.nodes.Function``.

The node has ``is_entry=False`` and external (``.visible``) linkage.
The frozen result is cached and safe to share across modules.

#### `module(*, arch: 'str | None' = None, version: 'tuple[int, int] | None' = None) -> 'Module'`

- Kind: `method`

Build a standalone PTX module containing this device function.

Any device functions this one calls are included, each defined
before its caller; the exported ``extern "C"`` header still only
declares this function.

#### `ptx(*, arch: 'str | None' = None, version: 'tuple[int, int] | None' = None) -> 'str'`

- Kind: `method`

Emit the device function as standalone PTX text.

#### `cuda_declaration() -> 'str'`

- Kind: `method`

Generate the ``extern "C" __device__`` declaration for this function.

The declaration binds to the *unmangled* symbol (verified: NVCC keeps
``extern "C" __device__`` functions unmangled in SASS while kernels
are C++-mangled), so it must stay ``extern "C"``.

#### `export(*, path: 'str | None' = None, header: 'str | None' = None, arch: 'str | None' = None, version: 'tuple[int, int] | None' = None) -> 'None'`

- Kind: `method`

Export the device function as a PTX file and/or a CUDA header.

Args:
    path: destination for the standalone ``.ptx`` module.
    header: destination for the ``extern "C"`` ``.cuh`` declaration.
    arch: target arch, e.g. ``"sm_120"`` (falls back to the
        decorator's ``arch=``).
    version: PTX ISA version override for external-use export.

<a id="device-function"></a>

## `device_function`

- Kind: `function`

```python
device_function(args: 'tuple[PtxType, ...]', return_type: 'PtxType | None' = None, *, arch: 'str | None' = None, version: 'tuple[int, int] | None' = None) -> 'Callable[[Callable], DeviceFunction]'
```

Decorate a Python function as a reusable PTX device function.

The body is written with the same explicit PTX DSL as kernels
(``ptx.*``, ``reg.*``). Parameters bind to registers loaded from the
declared scalar ``.param`` slots; the body returns the ``Reg`` holding
the result (or nothing for ``return_type=None``).

Args:
    args: one 32/64-bit scalar PtxType per positional parameter, in
        order (8/16-bit widths and pred are rejected).
    return_type: scalar PtxType of the return value, or None for void.
    arch: optional default target for external-use export (e.g. "sm_120").
    version: optional PTX ISA version override for external-use export.

Example:

    @device_function(args=(u32,), return_type=u32)
    def add_one(x):
        r = reg.scalar(u32)
        ptx.add(u32, r, x, 1)
        return r
