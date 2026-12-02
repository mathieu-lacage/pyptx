# Device Functions

A `@device_function` is a reusable PTX function you define once in Python
and call from two places:

- **from other pyptx kernels** — an *internal* call: the `call.uni` lives
  in the same `.ptx` module. No toolchain required: the driver JITs the
  module exactly like a plain kernel. This is the primary path.
- **from CUDA C++** — an *external* call: export the function as a PTX
  module plus an `extern "C"` declaration header, and device-link it with
  NVCC.

A device function is not a kernel. It never launches; it is *called*.

## Defining One

```python
from pyptx import device_function, reg, ptx
from pyptx.types import u32


@device_function(args=(u32,), return_type=u32)
def add_one(x):
    r = reg.scalar(u32)
    ptx.add(u32, r, x, 1)
    return r
```

The body is ordinary pyptx DSL. Each parameter binds to a register loaded
from the function's declared `.param` slot, and the value the body returns
becomes the function's return value: pyptx emits the `st.param` + `ret`
sequence for you. A `return_type=None` function is a void function and
returns nothing.

Arguments and return types are signature types: scalar PTX types
(`u32`, `s64`, `f32`, `f64`, ...), `pred`, `Ptr(T)`, `Struct`, or a tuple
of types for multiple return values (see below). Device functions are
traced exactly once — there are no template parameters to specialize on.

## Signature Types

Beyond plain scalars, four more parameter/return kinds are supported,
each with an ABI verified against NVCC 13.3 on `sm_120`:

**Predicates.** `pred` binds to a predicate register in the body and to a
`bool` in the generated C++ header. It crosses `.param` as a 0/1
`.b32` slot:

```python
from pyptx.types import pred, u32

@device_function(args=(pred, u32), return_type=pred)
def flag_and_nonzero(flag, x):
    p = reg.scalar(pred)
    ptx.inst.setp.ge.u32(p, x, 1)
    q = reg.scalar(pred)
    ptx.and_(pred, q, flag, p)     # and.pred
    return q
```

**Pointers.** `Ptr(u32)` is `unsigned int*` in the header. In PTX the
value is a plain 64-bit generic address — NVCC passes device-function
pointer parameters as `.param .b64` slots with no `.ptr` qualifier:

```python
from pyptx.types import Ptr

@device_function(args=(Ptr(u32), u32))
def poke(p, v):
    ptx.inst.st.global_.u32(ptx.addr(p), v)
```

**Structs.** A `Struct` passes by value through a single
`.param .align A .b8 name[size]` slot. In the body it binds to a tuple of
registers, one per field; at a call site you pass a tuple of registers;
field access is piecewise at C-layout offsets. The generated header
emits the matching `struct` definition:

```python
from pyptx.types import Struct

upair = Struct("upair", (("lo", u32), ("hi", u32)))

@device_function(args=(upair,), return_type=upair)
def swap_pair(pr):
    a, b = pr                    # pr is a tuple of registers
    return (b, a)                # tuple of registers, in field order
```

**Multiple return values.** Give a tuple as `return_type`; it becomes an
anonymous `struct <fn>_ret` in the header and a tuple of registers in
the body:

```python
@device_function(args=(u32, u32), return_type=(u32, u32))
def minmax(a, b):
    lo = reg.scalar(u32)
    ptx.inst.min.u32(lo, a, b)
    hi = reg.scalar(u32)
    ptx.inst.max.u32(hi, a, b)
    return (lo, hi)

lo, hi = minmax(x, y)            # at a call site
```

## Internal Calls: From a Kernel

Calling a device function inside a `@kernel` body emits an ABI-conformant
PTX call and ships the function definition in the same module:

```python
from pyptx import kernel, reg, ptx
from pyptx.types import u32, u64


@kernel(raw_params=(("u64.ptr.global.palign1", "out"),), block=(256, 1, 1), arch="sm_90")
def call_add_one(out):
    rd = reg.scalar(u64)
    ptx.inst.ld.param.u64(rd, ptx.addr("out"))
    g = reg.scalar(u64)
    ptx.inst.cvta.to.global_.u64(g, rd)
    tid = reg.from_(ptx.special.tid.x(), u32)
    y = add_one(tid)                      # the call — that's the whole story
    off = reg.scalar(u64)
    ptx.inst.mul.wide.u32(off, tid, 4)
    addr = reg.scalar(u64)
    ptx.add(u64, addr, g, off)
    ptx.inst.st.global_.u32(ptx.addr(addr), y)
    ptx.ret()
```

(The `ld.param` / `cvta` / address arithmetic is ordinary kernel plumbing —
the new part is the `y = add_one(tid)` line.)

Inspect it:

```python
print(call_add_one.ptx())
```

The module now carries both the function and its caller:

```ptx
.visible .func (.param .b32 add_one_retval0) add_one(
	.param .b32 add_one_param_0
)
{
	.reg .u32 %r0;
	.reg .u32 %r1;
	ld.param.u32 %r0, [add_one_param_0];
	add.u32 %r1, %r0, 1;
	st.param.u32 [add_one_retval0], %r1;
	ret;
}

.visible .entry call_add_one(
	.param .u64 .ptr .global .align 1 out
)
{
	// ... register declarations and address arithmetic elided ...
	mov.u32 %r0, %tid.x;
	{
		.param .b32 param0;
		st.param.u32 [param0], %r0;
		.param .b32 retval0;
		call.uni (retval0), add_one, (param0);
		ld.param.u32 %r1, [retval0];
	}
	// ... store to out ...
}
```

What to notice:

- Each call is a `{ ... }` callseq block: values are marshalled through
  block-local `.param` declarations with `st.param`, the call is
  `call.uni (retval0), name, (param0, ...);` — return parameters come
  *before* the function name — and the result is `ld.param`-ed back.
- Block-local names like `param0` may repeat across callseq blocks; that is
  how NVCC emits calls too.
- Nothing changes at runtime. The module is a normal `.ptx` and goes
  through the existing driver-JIT path (`cuModuleLoadData`) — no NVCC, no
  extra build steps, no host code changes.

### From Another Device Function

Device functions compose: a body can call other device functions. The
call is the same callseq block, and every transitive callee is appended
to the module automatically — callees are defined before callers.

```python
@device_function(args=(u32,), return_type=u32)
def add_two(x):
    y = add_one(x)      # same machinery, one level deeper
    r = reg.scalar(u32)
    ptx.add(u32, r, y, 1)
    return r
```

When `add_two` is exported, `add_one` ships inside the module too — but
the `extern "C"` header only declares what you export, so helpers stay
internal to the module unless you export them as well.

## External Calls: From CUDA C++

Export the function as a standalone PTX module plus a matching C++
declaration:

```python
add_one.export(
    path="build/add_one.ptx",
    header="build/add_one.cuh",
    arch="sm_120",
)
```

`add_one.ptx`:

```ptx
.version 8.7
.target sm_120
.address_size 64

.visible .func (.param .b32 add_one_retval0) add_one(
	.param .b32 add_one_param_0
)
{
	.reg .u32 %r0;
	.reg .u32 %r1;
	ld.param.u32 %r0, [add_one_param_0];
	add.u32 %r1, %r0, 1;
	st.param.u32 [add_one_retval0], %r1;
	ret;
}
```

`add_one.cuh`:

```cpp
// Generated by pyptx from device function 'add_one'.
// Do not edit: must match the PTX ABI of add_one.ptx.
#pragma once

extern "C" __device__
unsigned int add_one(unsigned int x);
```

Functions with `Struct` parameters or returns get the matching `struct`
definition emitted above the declaration (and tuple returns an anonymous
`struct <fn>_ret`), so the header is self-contained:

```cpp
struct upair {
    unsigned int lo;
    unsigned int hi;
};

extern "C" __device__
struct upair swap_pair(struct upair pr);
```

Any CUDA C++ translation unit can now call it. The caller only needs the
declaration — put it in its own `.cu` (see the inlining note below):

```cpp
#include "add_one.cuh"

__global__ void test_kernel(unsigned int* out, int n)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        out[tid] = add_one((unsigned)tid);
    }
}
```

Build with separate compilation and device linking:

```bash
# Python-generated PTX into a relocatable device object
nvcc -arch=sm_120 --device-c add_one.ptx -o add_one.o

# CUDA C++ caller as relocatable device code
nvcc -arch=sm_120 -dc caller.cu -o caller.o

# Device-link and host-link
nvcc -arch=sm_120 caller.o add_one.o -o app
```

If your host GCC is newer than the toolkit supports, NVCC will tell you to
add `-allow-unsupported-compiler`.

The declaration is `extern "C"` because device-function symbols are
**unmangled** — kernels get C++-mangled names (`_Z11test_kernelPji`), while
`extern "C" __device__` functions keep their plain name in the SASS.

## ABI Conventions

The generated PTX matches what NVCC itself emits (verified against CUDA
13.3 on `sm_120`):

| Convention | Value |
|---|---|
| Parameter slots | untyped `.param .bN` — the `ld.param`/`st.param` access width carries the type |
| `pred` | rides a `.b32` slot: `ld.param.s8` + `setp` inbound, `selp.b32` + `st.param.b32` outbound |
| Pointers | plain `.param .b64` generic addresses — no `.ptr` qualifier |
| Structs / multi-return | single `.param .align A .b8 name[size]` slot, accessed piecewise at field offsets |
| Return value | leading `(.param .bN <fn>_retval0)` group, written with `st.param` before `ret`; void functions carry none |
| Call site | `call.uni (ret), name, (args);` inside a `{ // callseq }` block (no `(ret)` group for void) |
| Symbol naming | `extern "C"` device functions are unmangled |

You rarely need to think about these — they are listed because generated
PTX is meant to be read.

## Toolchain Notes (External Calls)

Three NVCC behaviors surprise people; none of them affect internal calls.

- **Unreferenced functions are stripped.** `nvcc -ptx` on a `.cu` file drops
  a device function that no kernel in that file calls, unless you compile
  with `-rdc=true`. The PTX *pyptx exports* always keeps the `.func` — you
  compile it directly with `nvcc --device-c`.
- **Same-TU calls are inlined.** If you define the function in the same
  `.cu` file that calls it, NVVM inlines it even under `-rdc=true` and no
  ABI call remains. That is not a failure — it is how NVCC treats
  `extern "C"` device functions. The real ABI call only exists when caller
  and callee are in *different* translation units, which is exactly the
  exported-PTX setup above.
- **Runtime and toolkit versions must match.** Device linking a CUDA 13.3
  `nvlink` against a 13.5 pip-installed runtime fails with
  `newer than toolkit`. Pin the pip runtime wheel to the toolkit's minor
  version (e.g. `nvidia-cuda-runtime==13.3.*`), or pass `-cudadevrt=none`
  at device-link time when your device code does not use CUDA Dynamic
  Parallelism.

## Limitations

The verified ABI covers scalars of all supported widths, `pred`,
pointers, structs of scalar/pointer fields, and multiple return values.
Not supported:

- **128-bit scalar parameters or returns** (`b128`) — no verified ABI
  slot convention for them yet.
- **Nested structs, or `pred` struct fields** — struct fields must be
  scalars or pointers; `pred` cannot ride a byte-array slot.
- **Returning from Python control flow** — a device-function body has a
  single exit: return once at the end. Write explicit control flow with
  `ptx` primitives (labels and `bra`) inside the body instead.

## Reference

- [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/)
- [PTX Writers Guide to Interoperability](https://docs.nvidia.com/cuda/ptx-writers-guide-to-interoperability/)
- [NVCC separate compilation](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/)
