# pyptx: `DeviceFunction.specialize(**kw)` — kernel-style template parameters (plan, 2026-12-02)

Status: implemented on `device-functions` (commits `9eb4ea9`, `f673672`,
`7992dd2`, `e8f4c39`, plus the GPU-expectation fix). Verified on
transformer-3 (RTX 5090, CUDA 13.5, GCC 16.2.1): full suite 1686 passed /
1 failed — the sole failure is the pre-existing
`test_link_with_relocatable_object_input` (`nvcc -dc` host-stub compile
breaks against GCC 16; predates this work, the `-cubin` path compiles
fine and `TestLink` runs GPU-less anywhere libnvJitLink exists).

Target: `mathieu-lacage/pyptx`, branch `device-functions`, head `faea463` ("GPU-less linking via
nvJitLink; friendly missing/duplicate errors"). This delivers the item deferred in
`pyptx-extern-calls.md` §1: "`specialize(**kw)` for shape variants".

## 1. Goal

A device function with constant parameters — tile sizes, scale factors, stage counts — traced
into several PTX variants, one symbol each, called from kernels and from other device functions:

```python
@device_function(args=(u32,), return_type=u32)
def scale_add(x, *, SCALE=2):            # keyword-only = template parameter, like @kernel
    r = reg.scalar(u32)
    ptx.mul(u32, r, x, SCALE)            # plain Python value at trace time
    ptx.add(u32, r, r, 1)
    return r

fast = scale_add.specialize(SCALE=4)     # one bind = one PTX symbol: scale_add_SCALE4

@kernel(raw_params=(("u64.ptr.global.palign1", "out"),), ...)
def k(out):
    y = fast(tid)                        # callseq to scale_add_SCALE4
```

Each variant exports its own definition module (`fast.ptx()`, `fast.export(...)`,
`fast.cuda_declaration()`); the caller's module carries the `.extern .func` declaration and the
definition is supplied through the existing `pyptx.linker` flow.

The essential constraint: unlike `@kernel`, which can specialize lazily per `ptx(**kw)` call
because each call produces a whole module, a device function's **name is baked into every
callseq** (`LabelOperand(self._name)`, `device_function.py:270`) and PTX has no symbol
overloading. Two constant-variants of one body must therefore be two distinct
`DeviceFunction` objects with distinct `_name`s, bound *before* the call site is traced.

## 2. What the fork does today (read from the code)

- `DeviceFunction.__init__` (`pyptx/device_function.py:163-171`) **rejects** keyword-only
  parameters ("device functions are traced once and do not specialize"); pinned by
  `test_keyword_only_params_rejected` (`tests/test_device_function.py:585`).
- `function()` (`:301-382`) traces exactly once into a single `_cached` slot (`:173`); the body
  is invoked as `self._fn(*bound)` (`:335`), parameters bound to registers loaded from
  `.param` slots.
- `__call__` (`:187-297`) records the callee **by object identity** (`if self not in ...`,
  `:220` and `:227`): kernels collect into `ctx.device_functions`, device-function bodies into
  `caller._extern_refs`.
- Kernel module assembly (`pyptx/kernel.py:777-782`) collects the referenced functions and runs
  `_assert_distinct_signatures`; the module emits `.extern .func` declarations and never embeds
  definitions (`kernel.py:812-813`).
- `_assert_distinct_signatures` (`device_function.py:527-548`) compares
  `(args, return_type)` keyed by `_name`; same-name same-signature duplicates are legal PTX
  and allowed.
- `extern_declaration()`, `module()`, `ptx()`, `export()` and `cuda_declaration()` all derive
  from `self._name` — a variant with a different name flows through all of them unchanged.
- `@kernel` template machinery for the symmetry reference: keyword-only params collected into
  `_template_defaults`/`_template_names` (`kernel.py:400-405`), resolved with signature
  defaults (`kernel.py:644-645`), cached per `(arch, version, kwargs, shape_env)` with a repr
  fallback for unhashable values (`kernel.py:566-577`, `653-663`).
- Link-time binding landed on this branch: `pyptx.linker.link(inputs, arch=...)`
  (`pyptx/linker.py`), friendly unresolved/duplicate-symbol errors, driver-launch tests
  (`TestLink`, `TestDriverExecution` in `tests/test_device_function.py`).

## 3. Design

### 3.1 One variant = one symbol; `specialize()` returns a new object

`specialize(**template)` returns a *new* `DeviceFunction` sharing the Python body, `args`,
`return_type`, `arch`, `version` — but with its own `_name`, its own `_cached` trace slot and
its own `_extern_refs`. It does not mutate the base. The base stays callable and keeps its
current behaviour, so all existing device functions (and every test) are untouched.

### 3.2 Keyword-only parameters become template parameters

The rejection at `device_function.py:163-171` flips into collection, mirroring
`kernel.py:400-405`:

```python
self._template_values: dict[str, Any] = {}          # set by specialize() on clones
self._template_names: frozenset[str] = frozenset(
    p.name for p in self._signature.parameters.values()
    if p.kind is inspect.Parameter.KEYWORD_ONLY
)
```

and the single body-call site at `:335` becomes:

```python
result = self._fn(*bound, **self._template_values)
```

The base passes an empty dict, so signature defaults apply — the exact contract of
`Kernel._trace`. Template values are **trace-time Python values** (ints for `reg.array`
sizing, immediates, `if`-elision), never registers: the `.param` ABI stays fixed by
`args=`/`return_type` and is shared by every variant. Positional parameters keep meaning
registers; this is the same rule as `@kernel` (keyword-only = baked in, positional = runtime).

### 3.3 Naming and name collisions

Default symbol name: root name plus the sorted template values, e.g. `scale_add_SCALE4`.
Specializing a specialization re-mangles from the *root* name with the merged values
(`fast.specialize(SCALE=8)` → `scale_add_SCALE8`, not `..._SCALE4_SCALE8`), so the clone keeps
a `_base_name`. The suffix must stay a valid PTX identifier (no `=`, no brackets); an explicit
`name=` escape hatch overrides the mangling.

Collisions are rejected at bind time, not at link time: the base memoizes its variants (3.4)
and `specialize(name=...)` raises `ValueError` if the resolved name is already taken by a
variant of the same base with *different* values. Two variants with equal names and equal
values cannot occur (same memo entry). Two *different bases* colliding on one symbol name is
today's pre-existing same-name rule and is out of scope here.

### 3.4 Variants are memoized per base

`specialize(SCALE=4) is specialize(SCALE=4)` — the base keeps
`self._variants: dict[key, DeviceFunction]` keyed by the merged template values (hashable
tuple, repr fallback exactly like `Kernel._cache_key`, `kernel.py:566-577`). This matters
because `__call__` dedups references by identity: two clones of one variant would emit
duplicate `.extern` declarations (legal but noisy) and double-trace the body.

### 3.5 What does not change

- `args=`/`return_type` validation, `_untyped_param_type`, the callseq emission and the
  call-site ABI — byte-identical for a given variant name.
- `_assert_distinct_signatures`: variants have distinct names, so no new conflicts; the
  equal-signature-duplicate rule is untouched.
- The link model: a kernel referencing two variants declares both `.extern`; each variant
  exports its own module; `pyptx.linker.link([caller, v1.ptx(...), v2.ptx(...)])` binds them.
  The friendly duplicate-definition error from `faea463` stays as the backstop.
- `cuda_declaration()` and `export()` — correct per variant automatically, since they read
  `self._name`.
- The module docstring ("traced once") and the class docstring gain one paragraph: each
  *variant object* is traced once.

## 4. Steps

Each step is one commit with its tests. Toolchain tests skip when `ptxas`/`nvcc`/GPU are
missing, as the existing `TestPtxas`/`TestLink`/`TestDriverExecution` classes do.

1. **Accept template parameters, pass through at trace.** Flip
   `device_function.py:163-171` to collection (3.2), add `_template_values = {}`, change the
   body call to `self._fn(*bound, **self._template_values)`. Invert
   `test_keyword_only_params_rejected` into "keyword-only params accepted; base traces with
   signature defaults". Tests: a device function with a template param still traces
   identically to today when unspecialized; full suite green with no other diff.
2. **`specialize()`: clone, mangle, memoize, validate.** Implementation per 3.1/3.3/3.4
   (clone via `__new__` + `__dict__.update`, then reset `_cached`/`_extern_refs` and set
   `_name`/`_template_values`/`_base_name`; `functools.update_wrapper` for the wrapper
   metadata). Tests in the style of `test_kernel_templates.py`:
   - golden: `scale_add.specialize(SCALE=4).ptx(arch="sm_90")` defines
     `.visible .func ... scale_add_SCALE4` and folds `SCALE` into the immediate; a second
     variant with `SCALE=8` differs and defines its own symbol;
   - memo identity, unknown-kwarg `TypeError`, explicit `name=`, variant-of-variant renaming,
     repr, name-collision `ValueError`, module/PTX roundtrip of a mangled symbol;
   - the base object is unaffected after specializing (same `_cached` node, same name).
3. **Integration: call sites, extern decls, linking, execution.** Tests in
   `tests/test_device_function.py` following the existing layering:
   - a kernel calling two variants → module carries two `.extern .func` declarations, no
     definitions, callseqs reference both mangled names;
   - a device function calling a specialized inner function (device→device, transitive);
   - `cuda_declaration()`/`export()` carry the mangled name;
   - ptxas/nvcc: caller + both variant definition modules reloc-compile and JIT-link via
     `pyptx.linker.link`;
   - GPU (`TestDriverExecution` pattern): both variants launched, `out[i] == SCALE*i + 1`
     per variant.
4. **Docs and example.** `docs/guides/device-functions.md` gains a "Template parameters"
   section (usage, the one-symbol-per-variant rule, what may and may not be specialized, the
   linker flow); regenerate `docs/api/device_function.md` with
   `docs/scripts/generate_docs.py`; add `examples/device_functions/scale_add.py` mirroring
   `add_one.py`.

## 5. Gate

- The fork's whole test suite passes (toolchain-gated tests skip cleanly where the CUDA
  toolchain/device is absent).
- `nvcc --device-c` on a caller referencing `scale_add_SCALE2` and `scale_add_SCALE4`, plus
  both variant definition modules, links via `pyptx.linker.link` and runs on the GPU with the
  expected per-variant results.
- Golden check: the caller's PTX contains `call.uni (retval0), scale_add_SCALE4, (param0);`
  with a matching `.extern .func` declaration, and parses back byte-identically.

## 6. Open decisions (Mathieu)

1. **Base contract.** §3.2 keeps today's behaviour: an unspecialized base with template
   params traces with signature defaults (full `@kernel` symmetry). The stricter alternative
   — base `function()`/`__call__` raise "specialize first" when template params exist —
   preserves the current "explicit variants only" auditability but breaks symmetry.
2. **Mangled spelling.** `scale_add_SCALE4` (recommended) vs `scale_add__SCALE_4` vs requiring
   explicit `name=` whenever more than one template parameter is declared.
3. **Unspecialized template params without defaults.** `@kernel` passes `None` and the body
   fails on use; a device function could instead raise a clear "template parameter N must be
   specialized or have a default" at trace time. Recommend the clear error here — device
   functions fail at decoration time today, not deep inside a kernel trace.
4. **Where the work lands.** On `device-functions` (recommended — it builds directly on the
   landed linker) or on a fresh branch merged later.
