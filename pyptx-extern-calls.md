# pyptx: calls to functions defined at link time (plan, 2026-12-02)

Status: draft for review. Nothing is changed in the fork yet.

Target: `mathieu-lacage/pyptx`, branch `device-functions`, head `bef4c96` ("Restrict device-function types to 32/64-bit
scalars"). The emk side is `rebuild.md` section 3.

## 1. Goal

A pyptx caller (a `@kernel` or a `@device_function`) can call a function whose definition is not in its module. The
linker supplies the definition. That definition comes from one of two places:

- another pyptx device function, compiled to its own relocatable cubin;
- a CUDA C++ `extern "C" __device__` function, compiled with `nvcc -dc`.

emk needs this for one thing: the megakernel scheduler and each task compile to separate cubins, and nvJitLink links
them at run time.

Out of scope here, each with its own plan later: `specialize(**kw)` for shape variants, and the block-scaled FP4
`mma.sync` wrapper and types.

## 2. What the fork does today (read from the code)

- `DeviceFunction.__call__` (`pyptx/device_function.py`) emits a `call.uni` callseq and records the callee. A kernel
  records it in `ctx.device_functions`. A device function records it in its own `_deps`.
- `Kernel` module assembly (`pyptx/kernel.py`, ~line 790) and `DeviceFunction.module()` both call
  `_ordered_with_deps`. It walks the transitive callees and appends every definition to the module, callees first.
- Every definition is `.visible` (`function()` sets `LinkingDirective.VISIBLE`), including the copies of callees.
- The IR cannot express a declaration. `Function.body` is a tuple, and `_emit_function` (`pyptx/emitter/emitter.py:113`)
  always prints `{ ... }`. The parser reads `.extern .func f(...);` as `body=()`, so a round trip prints an empty
  definition `{ }` instead.
- Calls are real calls. ptxas 13.3 keeps `CALL.REL` for a one-instruction callee in the same module (probe on
  transformer-3, 2026-12-02).

Probes on transformer-3 (CUDA 13.5, `sm_120a`), by hand-written PTX:

- `ptxas -c` on a caller that only declares `.extern .func add_one(...)`, `ptxas -c` on the callee, then `nvlink`:
  the image links, and the caller runs `CALL.ABS`.
- The same caller with `nvcc -arch=sm_120a -dc` on `extern "C" __device__ unsigned int add_one(unsigned int)`: it
  links too. Parameter names do not need to match: nvcc names its return slot `func_retval0`, pyptx `add_one_retval0`.

## 3. Design

### 3.1 Linkage is a property of the callee

A function is defined in exactly one place, as in C. So the callee carries its linkage, not the caller:

```python
@device_function(args=(u64, u32, u32), link="extern")
def task_rmsnorm(desc, smem, tile):
    ...
```

- `link="embed"` (the default) keeps today's behaviour. Each call copies the definition into the caller's module.
- `link="extern"` makes each call emit a declaration, `.extern .func (...) task_rmsnorm(...);`. The definition lives
  only in `task_rmsnorm.module()`, which the user compiles alone (`ptxas -c`).

A caller may mix both kinds. A task can embed small helpers and call other extern functions.

The default stays `embed`. With `extern` as the default, a `@kernel` that calls a device function could no longer load
by itself through `cuModuleLoadData`. The torch and JAX launch paths and the existing tests would all need a link step.
emk sets `link="extern"` on its tasks, and plain Python generators replace small device-function helpers in inner loops
(a call that can never be inlined costs CALL/RET and the saves of the calling convention).

### 3.2 Declaration-only functions for code that is not pyptx

```python
add_one = pyptx.extern_function("add_one", args=(u32,), return_type=u32)
```

It returns a `DeviceFunction`-like object with a name and a signature, and no body. It is always `extern`. Calling it
in a trace emits the callseq and the declaration. `module()`, `ptx()` and `export(path=...)` raise, because there is
nothing to define. `cuda_declaration()` still works. It gives the C++ author the matching prototype, so the signature
has one source.

### 3.3 Copies are private to their module

Today a copied callee stays `.visible`. Two modules that copy the same helper then both define its symbol, and the
link fails with a multiple definition. A copy gets no linkage directive instead, which makes it local to its module.
Only a module's root stays `.visible`: the `.entry` of a kernel, or the function that `module()` was called on.

This changes today's output for kernels that call device functions: their copies lose `.visible`. Nothing outside the
module could reference them, so no working use breaks. The golden tests change.

### 3.4 The IR gets declarations

`Function` gains `is_declaration: bool = False`.

- The emitter prints the header followed by `;` and no body.
- The parser sets it when no `{` follows the header, and consumes the `;`.
- The passes that walk bodies (`ir/analysis.py`, `ir/optimize.py`, the register allocator) skip declarations.

A separate flag is safer than `body=None`, because every consumer already treats `body` as a tuple.

### 3.5 Module assembly

`_ordered_with_deps` becomes `_collect_callees(roots)`. It returns two lists:

- the definitions to embed, in dependency order, callees first;
- the declarations to emit, deduplicated by name.

The walk descends into embedded callees only. An extern callee contributes its declaration and stops the walk: its own
callees belong to its own module. An embedded callee that calls an extern function contributes that declaration too.

Both `Kernel` assembly and `DeviceFunction.module()` use it. Declarations go first in the module, then the embedded
definitions, then the root.

Two different `DeviceFunction` objects with the same name and different signatures raise at assembly. Today that case
fails later, in ptxas.

### 3.6 Loading and launching

A `@kernel` whose module declares extern functions cannot load through the driver-JIT path alone.

- `Kernel.__call__` and the torch and JAX paths raise a clear error that names the unresolved functions, instead of a
  driver error.
- A small `pyptx.link(inputs, arch=...)` returns a linked cubin. The inputs are PTX text, cubins or `nvcc -dc` objects.
  It uses `cuda.bindings.nvjitlink`, which pyptx's GPU extras already pull in through cuda-python. The pyptx tests need
  it to launch a linked kernel. emk may use it or keep its own linker in `runtime/`.
- Launching a linked cubin through `Kernel.__call__` (a `link=[...]` argument) is optional. emk launches the megakernel
  itself, so this plan leaves it out.

## 4. Steps

Each step is one commit with its tests. The tests marked "ptxas", "nvcc" or "GPU" skip when the tool or the device is
missing, as `TestPtxas` does today.

1. **Declarations in the IR** (3.4). Tests: emit and parse a declaration; a corpus file with `.extern .func` round-trips
   byte-identical; the optimizer and the register allocator leave a module with declarations unchanged.
2. **Private copies** (3.3). Tests: the goldens updated; a copy has no linkage directive and the root keeps `.visible`.
   ptxas: two modules that both copy the same helper compile with `ptxas -c` and link with `nvlink`. Before the change,
   this link fails with a multiple definition, so the test pins the fix.
3. **`link="extern"`** (3.1, 3.5). Tests: the callseq is unchanged; the caller's module holds the declaration and no
   definition; the callee's module holds its definition and declarations of its own extern callees; mixed embedded and
   extern callees; an embedded helper that calls an extern function; duplicate names with different signatures raise.
   ptxas: the caller and the callee compile separately with `-c` and link with `nvlink`; plain `ptxas` (without `-c`)
   on the caller fails on the unresolved function, which shows that nothing was embedded.
4. **`extern_function`** (3.2). Tests: the call emits a declaration; `module()` raises; `cuda_declaration()` matches the
   one a `@device_function` with the same signature gives. nvcc: an `extern "C"` C++ definition compiled with `-dc`
   links against a pyptx caller.
5. **Loading** (3.6). Tests: launching a kernel with unresolved externs raises the named error. GPU: `pyptx.link` on a
   kernel, a pyptx extern callee and a C++ callee, then a launch, gives the expected values. It runs on transformer-3
   (`sm_120a`) and on whatever GPU the fork's CI has (the tests use `sm_90`).
6. **Docs.** `docs/guides/device-functions.md` gains a "Separate compilation" section: `link="extern"`, `extern_function`,
   `ptxas -c`, the link, the rule against static `.shared` in separately compiled functions. The limitations section
   names what is still missing. `examples/device_functions/` gains a two-module example.

## 5. Gate

- The fork's whole test suite passes, with the toolchain tests run on transformer-3 (CUDA 13.5).
- emk's P0 toy graph (`rebuild.md` section 9) builds the scheduler and two tasks as three separate cubins from pyptx,
  links them at run time and runs. One of the two tasks may be C++ through `extern_function`.
- The register count, spills and stack per function from `ptxas -v` appear in the P0 log, next to the same task
  embedded in one module.

## 6. Open decisions (Mathieu)

1. **The default linkage.** The plan keeps `embed` as the default and adds `link="extern"` (3.1). The alternative
   makes `extern` the default and moves every launch path to a link step.
2. **The spelling.** `link="extern"` / `"embed"`, or a boolean `extern=True`.
3. **`pyptx.link`.** In pyptx, as the tests need it, or only in emk's `runtime/`.
4. **Where the work lands.** On `device-functions`, or on a new branch that `device-functions` later merges.
