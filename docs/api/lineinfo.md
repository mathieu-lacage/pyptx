# `pyptx.lineinfo`

> This page is generated from source docstrings and public symbols.

Line info from the traced Python source.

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

## Public API

- [`enable`](#enable)
- [`disable`](#disable)
- [`enabled`](#enabled)
- [`skip_modules`](#skip-modules)
- [`resolved`](#resolved)
- [`current_source`](#current-source)

<a id="enable"></a>

## `enable`

- Kind: `function`

```python
enable() -> 'None'
```

Turn line info on for every trace in this process.

<a id="disable"></a>

## `disable`

- Kind: `function`

```python
disable() -> 'None'
```

Turn the process-wide switch back off.

<a id="enabled"></a>

## `enabled`

- Kind: `function`

```python
enabled() -> 'bool'
```

Whether the process-wide switch (enable()) is on.

<a id="skip-modules"></a>

## `skip_modules`

- Kind: `function`

```python
skip_modules(prefixes: 'Sequence[str]') -> 'None'
```

Skip the given module name prefixes when attributing lines.

Frames from these modules never take the blame; the .loc names the
line in the caller instead. pyptx itself and the stdlib are always
skipped.

<a id="resolved"></a>

## `resolved`

- Kind: `function`

```python
resolved(explicit: 'bool | None') -> 'bool'
```

Resolve the effective switch: explicit argument, then env, then
the process-wide enable() flag.

<a id="current-source"></a>

## `current_source`

- Kind: `function`

```python
current_source() -> 'tuple[str, int] | None'
```

Walk the stack outward; return (absolute path, line) of the first
frame outside pyptx and the skip list, or None if there is none.
