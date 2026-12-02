# pyptx Device Functions: Python-Generated PTX Device Functions

## Goal

Extend `pyptx` so that Python can define reusable GPU device functions using an
explicit PTX DSL, and so that those functions can be called from two places:

- **Internal (primary, first):** called from other pyptx `@kernel` kernels, via an
  intra-module PTX `call` in the same `.ptx` module. Requires **no external
  toolchain** — everything runs through pyptx's existing driver-JIT runtime
  path (cuda-python / `cuModuleLoadData`).
- **External (fast-follow):** called from ordinary CUDA C++ (`.cu`) kernels, via PTX
  export + `extern "C"` header generation + NVCC separate compilation and
  device linking.

The guiding design principle is:

> Build a Python-to-PTX device-function exporter with a small call-site
> emitter, not a general-purpose PTX function compiler.

The extension reuses pyptx's existing tracing, instruction representation, IR,
parser, and PTX emitter wherever possible. **Both modes have been validated
end-to-end on a real GPU** (see §3); the plan below reflects those results.

---

## 1. Why B before A

The original plan ordered CUDA C++ interop (A) first because the ABI was
deemed the highest risk. The ABI experiments have now been run and passed
(§3), which changes the cost picture:

| | Internal: intra-module calls | External: nvcc device-link interop |
|---|---|---|
| Caller writes | pyptx `@kernel` | CUDA C++ (`.cu`) |
| Toolchain needed | **none** (existing driver-JIT runtime) | full nvcc + version-matched runtime |
| New machinery | decorator + return plumbing + **call-site emitter** | decorator + return plumbing + ABI/naming + header gen + build helper |
| Fits pyptx's JAX/PyTorch audience | directly | requires leaving Python |
| Proven | ✅ RTX 5090, driver-API only | ✅ RTX 5090, full nvcc chain |

The internal path is *strictly less machinery* than the external one: the `call.uni` call-site is the
only new emitter piece, the runtime path already JITs PTX modules today, and
there is no ABI module, header generator, or build integration. The external path remains
the destination for "call it from my existing CUDA C++" and is now de-risked,
but it is the heavier integration. The decorator and return plumbing
(§7–§8) are shared and land first either way.

---

## 2. Target architecture

```text
Python / pyptx DSL
    @device_function
          |
          v
Trace (existing machinery)
    scalar .param binding + instruction IR + return capture
          |
          v
ir.nodes.Function        (is_entry=False, return_params, linking)
          |
    +-----+----------------------+
    |                            |
    v (internal)                 v (external)
appended into the kernel's    standalone PTX module export
Module (same .ptx)            + extern "C" .cuh header
    |                            |
    v                            v
existing driver-JIT path      nvcc --device-c / -dc / device link
(cuModuleLoadData, launch)        |
    |                             v
    v                        CUDA executable
kernel calls .func via
call.uni inside one module
```

- Internally, the device function is *not* launched and *not* exported; it is
  a `Function` node appended to the same `ir.Module` as the calling kernel.
  The kernel's `.ptx()` output simply contains both.
- Externally, the device function is exported as a standalone PTX artifact
  plus a matching C++ declaration; the `.cu` translation unit owns the kernel.

---

## 3. Validated ABI conventions (P0 experiment — DONE)

The original P0 was executed on an RTX 5090 (sm_120, driver 615.71.10) with
CUDA 13.3. Both modes pass. The ground-truth conventions below were captured
from nvcc 13.3 itself (`reference3.ptx`, `caller_only.ptx`) and must be
treated as the normative reference for this feature.

### 3.1 Function definition (callee)

```ptx
.visible .func (.param .b32 func_retval0) add_one(
	.param .b32 add_one_param_0
)
{
	.reg .b32 	%r<3>;

	ld.param.b32 	%r1, [add_one_param_0];
	add.u32 	%r2, %r1, 1;
	st.param.b32 	[func_retval0], %r2;
	ret;
}
```

Verified facts:

- Parameters are **untyped `.param .b32`** (not `.u32`); width is carried by
  the `ld.param`/`st.param` access, not the declaration.
- The return parameter is a leading `(.param .b32 func_retval0)` group; the
  name is irrelevant (the caller binds its own local param), only position
  and width matter.
- For `extern "C" __device__` functions the symbol is **unmangled** (SASS:
  `Function : add_one`), while kernels are C++-mangled
  (`_Z11test_kernelPji`). Any generated header must therefore use
  `extern "C"` to bind to the unmangled symbol.

### 3.2 Call site (caller)

```ptx
	{ // callseq 0, 0
		.param .b32 param0;
		.param .b32 retval0;
		st.param.b32 	[param0], %r1;
		call.uni (retval0), add_one, (param0);
		ld.param.b32 	%r6, [retval0];
	} // callseq 0
```

Verified facts:

- **Return params precede the function name**: `call.uni (ret), f, (args);`.
- The call is wrapped in a `{ ... }` scope annotated with `// callseq`.
- `st.param`/`ld.param` marshal values through local `.param` declarations.

### 3.3 Toolchain behavior (documented gotchas)

1. `nvcc -ptx` **strips unreferenced device functions** unless the
   compilation uses relocatable device code (`-rdc=true` / `-dc`). An
   unreferenced `extern "C" __device__` function does not survive to PTX.
2. NVVM **inlines same-TU `extern "C"` calls even with `-rdc=true`**. A real
   ABI call only survives when caller and callee are in *different*
   translation units. External-use tests and docs must use a declaration-only
   caller.
3. `nvcc --device-c generated.ptx -o generated.o` works: nvcc accepts `.ptx`
   input and produces a relocatable device object via ptxas.
4. pyptx's default PTX version for sm_12x (`.version 8.7`) assembles fine
   with the CUDA 13.3 toolchain (nvcc 13.3 itself emits `.version 9.3`).
5. The pip CUDA runtime wheel must match the toolkit minor version: linking
   RDC objects with a 13.5 wheel against nvlink 13.3 fails with
   `newer than toolkit`. Pin `nvidia-cuda-runtime==13.3.*`, or pass
   `-cudadevrt=none` at device-link time when the device code does not use
   CUDA Dynamic Parallelism.

### 3.4 Experiment results

| Test | Result |
|---|---|
| `extern "C" __device__ add_one` → PTX (ABI reference) | ✅ captured |
| Hand-written `add_one.ptx` → `nvcc --device-c` → device object | ✅ |
| Declaration-only `caller.cu` → `-dc` RDC object | ✅ |
| Device-link + host-link → run on GPU | ✅ PASS, 256/256 lanes |
| SASS of linked app | ✅ real `CALL.ABS.NOINC` into `add_one` |
| Internal: single module (`.entry` + `.func` + `call.uni`), driver-API only (ctypes, no nvcc) | ✅ PASS, 256/256 lanes |

Artifacts: `/tmp/p0abi/` on the GPU server (`add_one.ptx`, `caller.cu`,
`combined.ptx`, `reference3.ptx`, `caller_only.ptx`, `run_internal.py`);
local copies in `/tmp/opencode/p0abi/`. These should be promoted into
`tests/` as GPU-gated regression fixtures (§13).

---

## 4. Scope: what is included and excluded

### Included

- A Python `@device_function` decorator with typed parameters and return type.
- Reuse of pyptx's existing explicit PTX instruction DSL and trace machinery.
- **Internal:** intra-module call emission (`call.uni` + callseq block) and
  automatic inclusion of called device functions in the kernel's `Module`.
- End-to-end GPU execution of kernels calling device functions through the
  existing driver-JIT runtime.
- **External:** PTX export of a standalone module, `extern "C"` header
  generation, NVCC build helper, device-linking tests.

### Explicitly excluded from the initial scope

- Device functions calling other device functions (falls out of the internal-call
  call-site machinery naturally; deferred to keep the first iteration free of
  call-graph concerns).
- Automatic or explicit inlining, cross-function optimization, inter-function
  register allocation, function specialization.
- A new general-purpose compiler IR, a replacement CUDA runtime, or a
  kernel-launch framework.

---

## 5. Proposed Python DSL

All instruction calls below use pyptx's **actual** API
(`ptx.add(u32, dst, a, b)`, `ptx.ret()`, `reg.scalar(...)`,
`pyptx.types.u32`), not invented forms.

```python
from pyptx import device_function, reg, ptx
from pyptx.types import u32


@device_function(args=(u32,), return_type=u32)
def add_one(x):
    r = reg.scalar(u32)
    ptx.add(u32, r, x, 1)
    return r
```

Semantics of the decorator:

1. Trace the Python function in a dedicated trace scope. Parameter names bind
   to registers produced by `ld.param` from the declared scalar `.param`s.
2. After the body returns, if `return_type` is not `None`, emit
   `st.param.<t> [retval], <returned Reg>;` followed by `ret;`. A `None`
   return type emits only `ret;`. This is the one semantically new piece of
   trace machinery: Python's `return` cannot be intercepted mid-body, so the
   decorator emits the return sequence *after* the body returns a `Reg`.
3. Build an `ir.nodes.Function(is_entry=False, ...)` and cache it.

Usage, internal — call from a pyptx kernel:

```python
@kernel(in_specs=..., out_specs=..., arch="sm_120")
def my_kernel(A, B, C):
    ...
    y = add_one(x)          # emits the callseq block; returns a Reg
    ...
```

Usage, external — export for CUDA C++:

```python
add_one.ptx()       # standalone PTX module containing the .func
add_one.export(
    path="build/add_one.ptx",
    header="build/add_one.cuh",   # extern "C" declaration, unmangled
)
```

The generated header conceptually contains:

```cpp
#pragma once

extern "C" __device__
unsigned int add_one(unsigned int x);
```

There is deliberately **no `abi=` and no `linkage=` parameter**: there is
exactly one CUDA device ABI, `extern "C"` is the only interop name form, and
`Function.linking` already covers visibility. Parameters can be added when a
second case actually exists.

---

## 6. Function representation: reuse `ir.nodes.Function`

Do **not** introduce a `DeviceFunction` dataclass. `ir.nodes.Function`
(`pyptx/ir/nodes.py:324`) already carries everything needed:

- `is_entry: bool` — `False` for device functions.
- `params` — reuse `_parse_raw_param_decl`-style scalar `.param` construction
  (the kernel path's `raw_params` already builds scalar `.param .u32`-style
  entries; device functions use the same node shape with widths from
  `args`).
- `return_params` — a single `Param` when `return_type` is not `None`.
- `linking: LinkingDirective` — `VISIBLE` for external functions.

What is genuinely new is a thin builder (roughly
`pyptx/device_function.py`) that owns: the trace scope, scalar parameter
binding, the post-body return sequence, caching, and (for external use) module
wrapping with `Version`/`Target`/`AddressSize` headers.

Register allocation stays explicit, consistent with pyptx's model.

---

## 7. PTX emission: what exists vs. what is new

**Already implemented** (no work needed):

- `.visible .func (ret) name(params)` header emission —
  `pyptx/emitter/emitter.py:124–136` handles `return_params`, `is_entry`, and
  `linking`.
- Multiple `Function` nodes per `Module` — `emit()` iterates
  `module.directives`; `Kernel._trace` already assembles
  `module_directives` lists.
- `.func` parsing — `pyptx/parser/parser.py:398` parses `.entry` vs `.func`.

**New for internal calls:**

- A call-site emitter (new `ptx.call(...)` helper or `DeviceFunction.__call__`
  during traces): emit the `{ // callseq }` scope, local `.param` decls,
  `st.param` marshalling from source registers, `call.uni (ret), name,
  (args);`, and `ld.param` into destination registers. This is the core new
  instruction-level work.
- Automatic dependency capture: when a kernel trace calls a device function,
  record it on the `TraceContext`; `Kernel._trace` appends the (deduplicated)
  `Function` nodes to the module before the entry.

**New for external use:**

- Standalone module export: wrap the `Function` in a `Module` with
  `Version`/`Target`/`AddressSize` and emit.
- `extern "C"` header generation from the signature (scalar types only at
  first: `u32`, `s32`, `u64`, `s64`, `f32`, `f64` — mapped to
  `unsigned int`, `int`, `unsigned long long`, `long long`, `float`,
  `double`).
- No instruction-syntax duplication anywhere.

---

## 8. Return-value plumbing (the one novel trace mechanism)

For a non-`void` device function the decorator must produce, after the body:

```ptx
	st.param.b32 [retval], %rN;   // %rN is the Reg the body returned
	ret;
```

Design notes:

- The body's Python `return r` hands the decorator a `Reg`; the decorator
  emits the `st.param` + `ret` pair. `return_type=None` emits only `ret;`.
- The `retval` param name is local to the definition and does not bind to the
  caller's names (verified in §3.1); generate it deterministically
  (e.g. `<fn>_retval0`) for readable output.
- Multiple returns from Python control flow: the first returned `Reg` wins;
  reject a second `return` with a clear error in v1 (the explicit-PTX
  philosophy makes control-flow returns the user's job via `ptx` primitives).

---

## 9. Internal calls: intra-module call workflow

No external toolchain. Everything below uses pyptx's existing runtime.

```python
@kernel(in_specs=..., out_specs=..., arch="sm_120")
def my_kernel(out):
    ...
    y = add_one(tid)
    ...
```

1. During the kernel trace, `add_one(tid)` emits the callseq block and
   registers `add_one`'s `Function` node on the trace context.
2. `Kernel._trace` appends the device function's `Function` node to
   `module_directives` (before the `.entry`), deduplicated by name.
3. `.ptx()` output contains `.func add_one` + `.entry my_kernel` in one
   module.
4. The existing cubin/JIT path (`compile_ptx_to_cubin` → `cuModuleLoadData`)
   works unchanged — validated in §3.4 with a ctypes harness; pyptx's
   cuda-python path is equivalent.

Acceptance criterion: a `@kernel` calling a `@device_function` produces a
single-module PTX, JITs through the existing runtime, and returns correct
results on a real GPU.

---

## 10. External calls: CUDA C++ interop workflow

Verified command sequence (CUDA 13.3, sm_120):

```bash
# 1. Python-generated PTX into a relocatable device object.
nvcc -arch=sm_120 --device-c add_one.ptx -o add_one.o

# 2. CUDA C++ caller as relocatable device code (declaration-only caller;
#    a same-TU definition would be inlined by NVVM — see §3.3.2).
nvcc -arch=sm_120 -dc -allow-unsupported-compiler -I"$CUDA_INC" \
     -L"$CUDA_LIB" caller.cu -o caller.o

# 3. Device-link and host-link in one step.
nvcc -arch=sm_120 -allow-unsupported-compiler -I"$CUDA_INC" \
     -L"$CUDA_LIB" caller.o add_one.o -o app
```

`build.py` / `nvcc_support.py` responsibilities (following the
`jax_support.py`/`torch_support.py` discovery convention — see
`jax_support._find_ptxas`):

- Locate nvcc/ptxas; report missing toolkit with actionable messages.
- Detect host-gcc incompatibility and surface `-allow-unsupported-compiler`
  guidance (gcc 16 vs CUDA 13.3 was encountered in §3).
- Check pip-runtime vs toolkit version match (§3.3.5); suggest
  `nvidia-cuda-runtime==<toolkit minor>.*` or `-cudadevrt=none`.
- Generate the `.cuh` from the signature; fail loudly on unsupported types.
- Validate the exported PTX with `ptxas -arch=<target>` before handoff.

---

## 11. Proposed package changes (actual layout)

The repository is flat at top level; there is no `dsl/`, `compiler/`, or
`cuda/` directory. Adapt to the real structure:

```text
pyptx/
├── device_function.py     # NEW: decorator, trace scope, return plumbing,
│                          #   call-site emission, external-use export
├── kernel.py              # Existing: append referenced device functions
│                          #   to module_directives (small change in _trace)
├── ptx.py                 # Existing: add call/callseq helper (or keep the
│                          #   helper in device_function.py if cleaner)
├── ir/nodes.py            # Existing: Function already sufficient
├── emitter/emitter.py     # Existing: .func emission already sufficient
├── parser/parser.py       # Existing: .func parsing already sufficient
└── nvcc_support.py        # NEW: nvcc discovery, build helper, header gen
                            #   (external use only)
```

`tests/` additions: `test_device_function.py` (CPU: trace/emit golden tests),
and GPU-gated cases in the existing `test_gpu_execution.py` style.

---

## 12. Implementation roadmap

> **Status:** P0–P3 are implemented on the `device-functions` branch and
> validated end-to-end on the RTX 5090 (23 tests in
> `tests/test_device_function.py`, including driver-JIT execution and the
> full nvcc device-link path). P4 remains open.

### P0 — ABI experiments ✅ **DONE**

Both modes validated on RTX 5090 (results and artifacts in §3.4).
Acceptance criterion met: hand-written PTX `.func` is callable from CUDA C++
via device linking, and from a driver-API-loaded single module.

### P1 — Device-function DSL (shared by both modes)

1. Implement `@device_function` (trace scope, scalar param binding, caching).
2. Implement return plumbing (`st.param` + `ret` emission).
3. Build the `ir.nodes.Function` from the trace.

**Acceptance criterion:** `add_one.ptx()` (external-use form) emits PTX matching the
§3.1 conventions; golden round-trip via the existing parser.

### P2 — Internal calls end-to-end

1. Implement call-site emission (`callseq` block + `call.uni`).
2. Auto-append called device functions to the kernel's `Module`.
3. Run through the existing driver-JIT path.

**Acceptance criterion:** a `@kernel` calling `add_one` on a real GPU returns
correct results; PTX inspection shows the `call.uni`.

### P3 — External: export and CUDA integration

1. Standalone PTX export; `extern "C"` header generation.
2. `nvcc_support.py` build helper with the §10 checks.
3. Device-link test with a declaration-only caller; runtime validation.

**Acceptance criterion:** a Python-defined function is called from a `.cu`
kernel and returns the correct result on a GPU; SASS shows `CALL.ABS.NOINC`.

### P4 — Broader type and instruction coverage

- Wider scalars (`u64`, `s64`, `f64`), then `f32` variants, `pred`.
- Pointers (`.param .u64 .ptr .global`), alignment, aggregates — after the
  scalar path is proven in **both** modes.
- Multi-parameter calls and multiple device functions per kernel.

**Acceptance criterion:** each newly supported type has compile-time,
link-time (external), and runtime tests on GPU.

---

## 13. Testing strategy

Correctness tests precede performance tests.

| Test | Expected result |
|---|---|
| Scalar function trace → PTX | Matches §3.1 conventions (golden) |
| Parser round-trip | Parse emitted `.func` → re-emit → byte-identical |
| Multiple parameters | Correct `.param` order and marshalling |
| Integer / float returns | Correct return convention per §3.1 |
| Internal kernel call | `call.uni` present; correct GPU result via driver JIT |
| External device link | Symbol resolves; `CALL.ABS.NOINC` in SASS |
| External runtime | Correct GPU result from `.cu` caller |
| Same-TU caller (negative) | Documented NVVM inlining (§3.3.2) — not a failure |
| Unsupported ABI type | Clear diagnostic from decorator/export |
| Arch mismatch | Clear diagnostic from `nvcc_support` |
| Runtime/toolkit mismatch (external) | Clear diagnostic with the §3.3.5 fix |

Use: `ptxas` for PTX validation, `cuobjdump --dump-sass` for the call-site
assertion (note: the GPU server's partial toolkit lacks `nvdisasm`; use the
Triton-bundled one via `NVDISASM_PATH`), and real GPU execution for
end-to-end correctness.

---

## 14. Design principles

Preserve pyptx's explicit PTX programming philosophy:

- No implicit register allocation unless requested.
- No hidden instruction substitution.
- No mandatory SSA conversion, tensor abstraction, or automatic inlining.
- Generated PTX must remain inspectable — in both modes the device function
  is plain `.visible .func` text.

For internal calls, pyptx owns the whole module (calls included) and the driver JITs
it. For external calls, pyptx authors and exports the function while CUDA/NVCC handles
kernel orchestration, device compilation, linking, and the host executable.
pyptx does not become a CUDA runtime or kernel-launch framework in either.

---

## 15. Environment notes (GPU server `transformer-3.gpt`)

- RTX 5090 (sm_120), driver 615.71.10.
- CUDA 13.3 at `/usr/local/cuda-13.3` — **compiler-only install**: nvcc,
  ptxas, nvlink, cuobjdump present; **no** `cuda_runtime.h`, `libcudart`,
  or `nvdisasm`.
- Headers/libs from a venv: `uv venv /tmp/cudaenv &&
  VIRTUAL_ENV=/tmp/cudaenv uv pip install nvidia-cuda-runtime==13.3.*`
  (provides `include/cuda_runtime.h` and `lib/libcudart*`).
- Host gcc is 16.2.1 → all nvcc invocations need
  `-allow-unsupported-compiler`.
- For SASS dumps use the Triton-bundled
  `~/.cache/uv/archive-v0/.../triton/backends/nvidia/bin/{cuobjdump,nvdisasm}`
  (set `NVDISASM_PATH`), since the toolkit lacks nvdisasm.
- `cuCtxCreate_v4` returned `CUDA_ERROR_INVALID_DEVICE` via ctypes on this
  driver; `cuDevicePrimaryCtxRetain` + `cuCtxSetCurrent` works (and matches
  pyptx's runtime behavior).
- Python 3.14: `ctypes.c_void_p(other_c_void_p)` raises
  `TypeError: cannot be converted to pointer` — use `.value`.

---

## 16. Reference documentation

- pyptx repository: https://github.com/patrick-toulme/pyptx
- pyptx documentation: https://pyptx.dev/
- NVIDIA PTX ISA: https://docs.nvidia.com/cuda/parallel-thread-execution/
- NVIDIA PTX Writers Guide to Interoperability: https://docs.nvidia.com/cuda/ptx-writers-guide-to-interoperability/
- NVIDIA NVCC documentation: https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/

Before implementation, re-verify the §3 conventions against the installed
toolkit; the experiments above used CUDA 13.3 / PTX 8.7–9.3 on sm_120.
