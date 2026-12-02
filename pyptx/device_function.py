"""Device functions: Python-defined PTX ``.func`` definitions.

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

- Device-function parameters are declared as untyped ``.param .bN`` slots;
  the access width in ``ld.param`` / ``st.param`` carries the interpretation.
- ``bool``/``pred`` crosses ``.param`` as a ``.b32`` slot (``ld.param.s8`` +
  ``setp`` inbound, ``selp.b32`` + ``st.param.b32`` outbound).
- Pointers are plain ``.param .b64`` generic addresses (no ``.ptr``
  qualifier); ``Ptr(u32)`` is ``unsigned int*`` in the C++ header.
- Structs (:class:`pyptx.types.Struct`) pass by value through a single
  ``.param .align A .b8 name[size]`` slot, read and written piecewise at
  C-layout field offsets.
- The return value goes through a leading ``(.param .bN <fn>_retval0)``
  group (a ``.b8`` array for structs), written with ``st.param`` before
  ``ret``; void functions carry no return group.
- A call site is a ``{ ... }`` block of local ``.param`` declarations with
  ``st.param`` marshalling, ``call.uni (retval0), name, (param0, ...);`` and
  ``ld.param`` for the result. Block-local names may repeat across callseq
  blocks (NVCC does the same).

All of the above was verified against NVCC 13.3 on ``sm_120``.
"""

from __future__ import annotations

import functools
import inspect
import os
from typing import Any, Callable, Iterable

from pyptx._trace import get_ctx, trace_scope
from pyptx.ir.nodes import (
    AddressOperand,
    AddressSize,
    Block,
    FormattingInfo,
    Function,
    ImmediateOperand,
    Instruction,
    LabelOperand,
    Module,
    Param,
    ParenthesizedOperand,
    RegisterOperand,
    Statement,
    Target,
    VarDecl,
    Version,
)
from pyptx.ir.types import LinkingDirective, ScalarType, StateSpace
from pyptx.types import Ptr, PtxType, Struct, b16, pred as pred_type, u32, u64

# Untyped scalar used for .param slot declarations, keyed by bit width.
# Matches NVCC: a `unsigned int` device-function param is `.param .b32`.
_PARAM_WIDTH_TO_UNTYPED = {8: ".b8", 16: ".b16", 32: ".b32", 64: ".b64"}

# C++ scalar spellings for generated extern "C" declarations.
_CPP_TYPE_MAP = {
    "u32": "unsigned int",
    "s32": "int",
    "u64": "unsigned long long",
    "s64": "long long",
    "f32": "float",
    "f64": "double",
    "pred": "bool",
}


def _untyped_param_type(dtype: PtxType | Ptr) -> ScalarType:
    """Map a signature type to the untyped ``.bN`` ScalarType of its param slot.

    Verified against NVCC 13.3 / sm_120:

    - ``bool``/``pred`` crosses ``.param`` as ``.b32`` — NVCC loads it with
      ``ld.param.s8`` and reconstructs the predicate with ``setp.ne.b16``.
    - Pointers are plain ``.b64`` generic addresses (no ``.ptr`` qualifier).
    """
    if isinstance(dtype, Ptr):
        return ScalarType.from_ptx(".b64")
    if dtype.name == "pred":
        return ScalarType.from_ptx(".b32")
    untyped = _PARAM_WIDTH_TO_UNTYPED.get(dtype.bits)
    if untyped is None:
        raise TypeError(
            f"pyptx: device-function type {dtype.name} ({dtype.bits}-bit) is not "
            f"a supported parameter width (8/16/32/64)"
        )
    return ScalarType.from_ptx(untyped)


def _access_type(dtype: PtxType | Ptr) -> str:
    """The ``ld.param``/``st.param`` access width for a non-struct type."""
    if isinstance(dtype, Ptr):
        return ".b64"
    if dtype.name == "pred":
        # The pred slot is a .b32 (0/1); no st.param.pred exists.
        return ".b32"
    return dtype.ptx


def _reg_dtype(dtype: PtxType | Ptr) -> PtxType:
    """The PtxType of the register a non-struct signature type binds to."""
    return u64 if isinstance(dtype, Ptr) else dtype


def _validate_sig_type(t: Any, what: str) -> None:
    """Reject unsupported signature types eagerly (at decoration time)."""
    if isinstance(t, Struct):
        return  # field types are validated in Struct.__init__
    if isinstance(t, (PtxType, Ptr)):
        _untyped_param_type(t)  # fail fast on unsupported widths
        return
    raise TypeError(
        f"pyptx: device_function {what} must be a pyptx.types scalar type, "
        f"Ptr, or Struct, got {t!r}"
    )


def _normalize_return_type(
    return_type: Any,
    fn_name: str,
) -> PtxType | Ptr | Struct | None:
    """Normalize ``return_type``: None | type | Struct | tuple of types.

    A plain tuple becomes an anonymous struct (fields ``field0..N``) so
    multiple return values ride the verified byte-array ABI; the generated
    C++ header declares it as ``struct <fn>_ret``.
    """
    if return_type is None:
        return None
    if isinstance(return_type, tuple):
        if not return_type:
            raise ValueError("pyptx: return_type tuple must not be empty")
        for element in return_type:
            _validate_sig_type(element, "return_type element")
        return Struct(
            f"{fn_name}_ret",
            tuple((f"field{i}", t) for i, t in enumerate(return_type)),
        )
    _validate_sig_type(return_type, "return_type")
    return return_type


def _param_decl(dtype: PtxType | Ptr | Struct, name: str) -> Param:
    """The ``.func``-signature param declaration for a signature type."""
    if isinstance(dtype, Struct):
        return Param(
            state_space=StateSpace.PARAM,
            type=ScalarType.from_ptx(".b8"),
            name=name,
            array_size=dtype.size,
            alignment=dtype.align,
        )
    return Param(
        state_space=StateSpace.PARAM,
        type=_untyped_param_type(dtype),
        name=name,
    )


def _param_var_decl(
    dtype: PtxType | Ptr | Struct,
    name: str,
    formatting: FormattingInfo,
) -> VarDecl:
    """The callseq-block param declaration for a signature type."""
    if isinstance(dtype, Struct):
        return VarDecl(
            state_space=StateSpace.PARAM,
            type=ScalarType.from_ptx(".b8"),
            name=name,
            array_size=dtype.size,
            alignment=dtype.align,
            formatting=formatting,
        )
    return VarDecl(
        state_space=StateSpace.PARAM,
        type=_untyped_param_type(dtype),
        name=name,
        formatting=formatting,
    )


def _bind_param(ctx: Any, dtype: PtxType | Ptr | Struct, ir_name: str) -> Any:
    """Emit the loads that materialize a param; return Reg or tuple of Regs.

    Idioms verified against NVCC 13.3 / sm_120 output:

    - scalars: ``ld.param.<type>`` into a register of that type.
    - pred: ``ld.param.s8`` into a ``.b16`` register, then
      ``setp.ne.b16`` into the predicate register the body sees.
    - Ptr: ``ld.param.b64`` into a ``.u64`` (generic address) register.
    - Struct: piecewise ``ld.param.<field> [name+offset]`` per field.
    """
    from pyptx import reg

    if isinstance(dtype, Struct):
        pieces: list[Reg] = []
        for (_field_name, ftype), (offset, _bits) in zip(dtype.fields, dtype.layout):
            r = reg.scalar(_reg_dtype(ftype))
            ctx.emit(Instruction(
                opcode="ld",
                modifiers=(".param", _access_type(ftype)),
                operands=(
                    RegisterOperand(r.name),
                    AddressOperand(base=ir_name, offset=str(offset)),
                ),
            ))
            pieces.append(r)
        return tuple(pieces)
    if dtype.name == "pred":
        as_b16 = reg.scalar(b16)
        ctx.emit(Instruction(
            opcode="ld",
            modifiers=(".param", ".s8"),
            operands=(RegisterOperand(as_b16.name), AddressOperand(base=ir_name)),
        ))
        p = reg.scalar(pred_type)
        ctx.emit(Instruction(
            opcode="setp",
            modifiers=(".ne", ".b16"),
            operands=(
                RegisterOperand(p.name),
                RegisterOperand(as_b16.name),
                ImmediateOperand("0"),
            ),
        ))
        return p
    r = reg.scalar(_reg_dtype(dtype))
    ctx.emit(Instruction(
        opcode="ld",
        modifiers=(".param", _access_type(dtype)),
        operands=(RegisterOperand(r.name), AddressOperand(base=ir_name)),
    ))
    return r


class DeviceFunction:
    """A traced PTX device function. Create with :func:`device_function`."""

    def __init__(
        self,
        fn: Callable,
        args: tuple[PtxType | Ptr | Struct, ...],
        return_type: PtxType | Ptr | Struct | tuple | None,
        arch: str | None = None,
        version: tuple[int, int] | None = None,
    ) -> None:
        self._fn = fn
        self._name = fn.__name__
        self._args = tuple(args)
        self._return_type = return_type
        self._arch = arch
        self._version = version
        self._signature = inspect.signature(fn)
        self._positional_names: tuple[str, ...] = tuple(
            name
            for name, p in self._signature.parameters.items()
            if p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        )

        if len(self._positional_names) != len(self._args):
            raise TypeError(
                f"pyptx: device function {self._name!r} declares {len(self._args)} "
                f"arg type(s) but its Python signature has "
                f"{len(self._positional_names)} positional parameter(s)"
            )
        for a in self._args:
            _validate_sig_type(a, "args element")
        # Normalized return type: tuples become anonymous structs so multiple
        # return values ride the verified byte-array ABI.
        self._ret: PtxType | Ptr | Struct | None = _normalize_return_type(
            return_type, self._name
        )
        # Device functions are traced exactly once, so keyword-only "template"
        # parameters make no sense here (unlike @kernel).
        for p in self._signature.parameters.values():
            if p.kind is inspect.Parameter.KEYWORD_ONLY:
                raise TypeError(
                    f"pyptx: device function {self._name!r} must not have "
                    f"keyword-only parameters; device functions are traced "
                    f"once and do not specialize"
                )

        self._cached: Function | None = None
        # Direct callees recorded while this function's body is traced
        # (populated by __call__ via ctx.tracing_device_function).
        self._deps: list[DeviceFunction] = []
        functools.update_wrapper(self, fn)

    def __repr__(self) -> str:
        args = ", ".join(a.name for a in self._args)
        if self._ret is None:
            ret = "void"
        elif isinstance(self._ret, Struct):
            ret = f"({', '.join(t.name for _, t in self._ret.fields)})"
        else:
            ret = self._ret.name
        return f"DeviceFunction({self._name}({args}) -> {ret})"

    # -- Internal calls: call-site emission ---------------------------------

    def __call__(self, *args: Any) -> Any:
        """Call this device function from a ``@kernel`` body or from another
        device function's body.

        Emits a callseq block and returns the result (``None`` for void
        functions). Arguments must match the declared parameter types:
        registers for scalars/pointers/pred, a predicate register for
        ``pred``, and a tuple of registers for ``Struct``. Struct returns
        come back as a tuple of registers. The callee's ``.func`` definition
        is appended to the enclosing module automatically.
        """
        from pyptx.reg import scalar as reg_scalar

        ctx = get_ctx()
        kind = getattr(ctx, "trace_kind", "kernel")

        if len(args) != len(self._args):
            raise TypeError(
                f"pyptx: device function {self._name!r} takes {len(self._args)} "
                f"argument(s), got {len(args)}"
            )

        # Record usage so the enclosing module ships this definition:
        # kernels collect into ctx.device_functions; a device-function body
        # records the dependency on the function being traced (transitive
        # callees are resolved at module-assembly time).
        if kind == "device_function":
            caller = getattr(ctx, "tracing_device_function", None)
            if caller is None:
                raise RuntimeError(
                    f"pyptx: device function {self._name!r} called while "
                    f"tracing a device function, but no caller is active"
                )
            if self not in caller._deps:
                caller._deps.append(self)
        else:
            recorded = getattr(ctx, "device_functions", None)
            if recorded is None:
                recorded = []
                ctx.device_functions = recorded  # type: ignore[attr-defined]
            if self not in recorded:
                recorded.append(self)

        inner = FormattingInfo(indent="\t\t")
        statements: list[Statement] = []
        call_param_names: list[str] = []
        for i, (arg, dtype) in enumerate(zip(args, self._args)):
            self._check_call_arg(i, dtype, arg)
            pname = f"param{i}"
            call_param_names.append(pname)
            statements.append(_param_var_decl(dtype, pname, inner))
            self._emit_store_arg(statements, dtype, pname, arg, inner)

        if self._ret is not None:
            statements.append(_param_var_decl(self._ret, "retval0", inner))

        call_operands: list[Any] = [
            LabelOperand(self._name),
            ParenthesizedOperand(tuple(
                RegisterOperand(n) for n in call_param_names
            )),
        ]
        if self._ret is not None:
            # Void callees carry no return group (verified against NVCC:
            # `call.uni nop, (param0);`).
            call_operands.insert(0, ParenthesizedOperand((RegisterOperand("retval0"),)))
        statements.append(Instruction(
            opcode="call",
            modifiers=(".uni",),
            operands=tuple(call_operands),
            formatting=inner,
        ))

        result: Any = None
        if self._ret is not None:
            result = self._emit_load_result(statements, inner)

        ctx.emit(Block(body=tuple(statements), formatting=FormattingInfo(indent="\t")))
        return result

    def _check_call_arg(self, i: int, dtype: Any, arg: Any) -> None:
        """Validate one call-site argument against its declared type."""
        where = f"pyptx: device function {self._name!r} argument {i}"
        if isinstance(dtype, Struct):
            if not isinstance(arg, (tuple, list)):
                raise TypeError(
                    f"{where} is a {dtype.name} struct and must be a tuple of "
                    f"registers (one per field: "
                    f"{', '.join(n for n, _ in dtype.fields)}), got {arg!r}"
                )
            if len(arg) != len(dtype.fields):
                raise TypeError(
                    f"{where} is a {dtype.name} struct with "
                    f"{len(dtype.fields)} field(s), got {len(arg)} value(s)"
                )
            for j, ((_fname, ftype), piece) in enumerate(zip(dtype.fields, arg)):
                self._check_reg_arg(f"{where} field {j} ({_fname})", ftype, piece)
            return
        self._check_reg_arg(where, dtype, arg)

    def _check_reg_arg(self, where: str, dtype: Any, arg: Any) -> None:
        if not isinstance(arg, Reg):
            raise TypeError(
                f"{where} must be a register (Reg), got {arg!r}. Device "
                f"functions take registers, not Python values."
            )
        if dtype.name == "pred":
            if arg.dtype.name != "pred":
                raise TypeError(
                    f"{where} expects a predicate register, got "
                    f"{arg.dtype.bits}-bit register {arg.name} ({arg.dtype.name})"
                )
            return
        if arg.dtype.bits != dtype.bits:
            raise TypeError(
                f"{where} expects a {dtype.bits}-bit value ({dtype.name}), got "
                f"{arg.dtype.bits}-bit register {arg.name} ({arg.dtype.name})"
            )

    def _emit_store_arg(
        self,
        statements: list[Statement],
        dtype: Any,
        pname: str,
        arg: Any,
        inner: FormattingInfo,
    ) -> None:
        """Emit the callseq ``st.param`` marshalling for one argument.

        Idioms verified against NVCC 13.3 / sm_120: scalars store with their
        typed width; pred converts to a 0/1 ``.b32`` via ``selp.b32``;
        structs store field-by-field at their C-layout offsets.
        """
        from pyptx.reg import scalar as reg_scalar

        if isinstance(dtype, Struct):
            for (field_name, ftype), (offset, _bits) in zip(dtype.fields, dtype.layout):
                assert isinstance(arg, (tuple, list))
                piece = arg[[n for n, _ in dtype.fields].index(field_name)]
                statements.append(Instruction(
                    opcode="st",
                    modifiers=(".param", _access_type(ftype)),
                    operands=(
                        AddressOperand(base=pname, offset=str(offset)),
                        RegisterOperand(piece.name),
                    ),
                    formatting=inner,
                ))
        elif dtype.name == "pred":
            as_u32 = reg_scalar(u32)
            statements.append(Instruction(
                opcode="selp",
                modifiers=(".b32",),
                operands=(
                    RegisterOperand(as_u32.name),
                    ImmediateOperand("1"),
                    ImmediateOperand("0"),
                    RegisterOperand(arg.name),
                ),
                formatting=inner,
            ))
            statements.append(Instruction(
                opcode="st",
                modifiers=(".param", ".b32"),
                operands=(AddressOperand(base=pname), RegisterOperand(as_u32.name)),
                formatting=inner,
            ))
        else:
            statements.append(Instruction(
                opcode="st",
                modifiers=(".param", _access_type(dtype)),
                operands=(AddressOperand(base=pname), RegisterOperand(arg.name)),
                formatting=inner,
            ))

    def _emit_load_result(
        self,
        statements: list[Statement],
        inner: FormattingInfo,
    ) -> Any:
        """Emit the callseq ``ld.param`` unmarshalling; return the result value.

        Mirrors ``_emit_store_arg``: scalars load with their typed width,
        pred reconstructs a predicate from the 0/1 ``.b32`` result, and
        structs load field-by-field into a tuple of registers.
        """
        from pyptx.reg import scalar as reg_scalar

        rt = self._ret
        assert rt is not None
        if isinstance(rt, Struct):
            pieces: list[Reg] = []
            for (_fname, ftype), (offset, _bits) in zip(rt.fields, rt.layout):
                r = reg_scalar(_reg_dtype(ftype))
                statements.append(Instruction(
                    opcode="ld",
                    modifiers=(".param", _access_type(ftype)),
                    operands=(
                        RegisterOperand(r.name),
                        AddressOperand(base="retval0", offset=str(offset)),
                    ),
                    formatting=inner,
                ))
                pieces.append(r)
            return tuple(pieces)
        if rt.name == "pred":
            as_u32 = reg_scalar(u32)
            statements.append(Instruction(
                opcode="ld",
                modifiers=(".param", ".b32"),
                operands=(RegisterOperand(as_u32.name), AddressOperand(base="retval0")),
                formatting=inner,
            ))
            p = reg_scalar(pred_type)
            statements.append(Instruction(
                opcode="setp",
                modifiers=(".ne", ".b32"),
                operands=(
                    RegisterOperand(p.name),
                    RegisterOperand(as_u32.name),
                    ImmediateOperand("0"),
                ),
                formatting=inner,
            ))
            return p
        result = reg_scalar(_reg_dtype(rt))
        statements.append(Instruction(
            opcode="ld",
            modifiers=(".param", _access_type(rt)),
            operands=(RegisterOperand(result.name), AddressOperand(base="retval0")),
            formatting=inner,
        ))
        return result

    # -- Tracing -------------------------------------------------------------

    def _declared_repr(self) -> str:
        """Human-readable form of the declared return type (for messages)."""
        rt = self._return_type
        if rt is None:
            return "None"
        if isinstance(rt, tuple):
            return f"({', '.join(t.name for t in rt)})"
        if isinstance(rt, Struct):
            return rt.name
        return rt.name

    def function(self) -> Function:
        """Trace (once) and return the ``ir.nodes.Function``.

        The node has ``is_entry=False`` and external (``.visible``) linkage.
        The frozen result is cached and safe to share across modules.

        Parameter binding follows the declared type: scalars and pointers
        bind to a single register, ``pred`` to a predicate register, and
        structs to a tuple of registers (one per field, in field order).
        The body must return a matching shape — a single ``Reg`` or a
        tuple of ``Reg``.
        """
        if self._cached is not None:
            return self._cached

        with trace_scope() as ctx:
            ctx.trace_kind = "device_function"  # type: ignore[attr-defined]
            # Callees record their dependency on this function via __call__.
            ctx.tracing_device_function = self  # type: ignore[attr-defined]
            self._deps = []

            params: list[Param] = []
            bound: list[Any] = []
            for i, dtype in enumerate(self._args):
                param_ir_name = f"{self._name}_param_{i}"
                params.append(_param_decl(dtype, param_ir_name))
                bound.append(_bind_param(ctx, dtype, param_ir_name))

            result = self._fn(*bound)

            return_params: tuple[Param, ...] | None = None
            if self._ret is not None:
                self._emit_store_result(ctx, result)
                return_params = (_param_decl(self._ret, f"{self._name}_retval0"),)
            elif result is not None:
                raise TypeError(
                    f"pyptx: device function {self._name!r} declares no "
                    f"return_type but its body returned {result!r}; return "
                    f"nothing for void device functions"
                )

            ctx.emit(Instruction(opcode="ret"))
            body = ctx.body()

        self._cached = Function(
            is_entry=False,
            name=self._name,
            params=tuple(params),
            return_params=return_params,
            body=body,
            linking=LinkingDirective.VISIBLE,
        )
        return self._cached

    def _emit_store_result(self, ctx: Any, result: Any) -> None:
        """Validate the traced body's result and emit the ``st.param`` return.

        Mirrors the NVCC idioms in ``_bind_param``/``_emit_load_result``:
        scalars and pointers store with their typed width, ``pred`` goes
        through ``selp.b32`` into a 0/1 ``.b32`` slot, and structs store
        field-by-field at their C-layout offsets.
        """
        from pyptx.reg import scalar as reg_scalar

        rt = self._ret
        assert rt is not None
        where = (
            f"pyptx: device function {self._name!r} declares "
            f"return_type={self._declared_repr()}"
        )
        if isinstance(rt, Struct):
            if not isinstance(result, (tuple, list)):
                raise TypeError(
                    f"{where} (a struct) but its body returned {result!r}; "
                    f"return a tuple of registers, one per field "
                    f"({', '.join(n for n, _ in rt.fields)})"
                )
            if len(result) != len(rt.fields):
                raise TypeError(
                    f"{where} with {len(rt.fields)} field(s) but its body "
                    f"returned {len(result)} value(s)"
                )
            retval_name = f"{self._name}_retval0"
            for (field_name, ftype), (offset, _bits), piece in zip(
                rt.fields, rt.layout, result
            ):
                if not isinstance(piece, Reg):
                    raise TypeError(
                        f"pyptx: device function {self._name!r} return field "
                        f"{field_name!r} must be a register, got {piece!r}"
                    )
                if piece.dtype.bits != ftype.bits:
                    raise TypeError(
                        f"pyptx: device function {self._name!r} return field "
                        f"{field_name!r} expects a {ftype.bits}-bit value "
                        f"({ftype.name}), got {piece.dtype.bits}-bit register "
                        f"{piece.name} ({piece.dtype.name})"
                    )
                ctx.emit(Instruction(
                    opcode="st",
                    modifiers=(".param", _access_type(ftype)),
                    operands=(
                        AddressOperand(base=retval_name, offset=str(offset)),
                        RegisterOperand(piece.name),
                    ),
                ))
            return
        if not isinstance(result, Reg):
            raise TypeError(
                f"{where} but its body returned {result!r}; return the Reg "
                f"holding the result"
            )
        if result.dtype.bits != rt.bits:
            raise TypeError(
                f"{where} ({rt.bits}-bit) but returned a "
                f"{result.dtype.bits}-bit register {result.name} "
                f"({result.dtype.name})"
            )
        retval_name = f"{self._name}_retval0"
        if rt.name == "pred":
            # NVCC bool-return ABI: selp.b32 into a 0/1 .b32 slot.
            as_u32 = reg_scalar(u32)
            ctx.emit(Instruction(
                opcode="selp",
                modifiers=(".b32",),
                operands=(
                    RegisterOperand(as_u32.name),
                    ImmediateOperand("1"),
                    ImmediateOperand("0"),
                    RegisterOperand(result.name),
                ),
            ))
            result = as_u32
        ctx.emit(Instruction(
            opcode="st",
            modifiers=(".param", _access_type(rt)),
            operands=(AddressOperand(base=retval_name), RegisterOperand(result.name)),
        ))

    # -- External use: export ------------------------------------------------

    def module(
        self,
        *,
        arch: str | None = None,
        version: tuple[int, int] | None = None,
    ) -> Module:
        """Build a standalone PTX module containing this device function.

        Any device functions this one calls are included, each defined
        before its caller; the exported ``extern "C"`` header still only
        declares this function.
        """
        from pyptx.kernel import _default_version_for_arch

        arch = arch or self._arch
        if arch is None:
            raise ValueError(
                f"pyptx: device function {self._name!r} has no target arch — "
                f"pass arch=... to @device_function or to module()"
            )
        ver = version or self._version or _default_version_for_arch(arch)
        return Module(
            version=Version(ver[0], ver[1]),
            target=Target((arch,)),
            address_size=AddressSize(64),
            directives=tuple(
                df.function() for df in _ordered_with_deps((self,))
            ),
        )

    def ptx(
        self,
        *,
        arch: str | None = None,
        version: tuple[int, int] | None = None,
    ) -> str:
        """Emit the device function as standalone PTX text."""
        from pyptx.emitter import emit

        return emit(self.module(arch=arch, version=version))

    def cuda_declaration(self) -> str:
        """Generate the ``extern "C" __device__`` declaration for this function.

        The declaration binds to the *unmangled* symbol (verified: NVCC keeps
        ``extern "C" __device__`` functions unmangled in SASS while kernels
        are C++-mangled), so it must stay ``extern "C"``.

        ``Ptr`` parameters map to C++ pointers, ``Struct`` parameters to a
        matching struct definition (emitted above the declaration), and a
        tuple ``return_type`` to an anonymous ``struct <fn>_ret``.
        """
        def cpp_type(dtype: Any) -> str:
            if isinstance(dtype, Ptr):
                return f"{cpp_type(dtype.pointee)}*"
            if isinstance(dtype, Struct):
                return f"struct {dtype.name}"
            try:
                return _CPP_TYPE_MAP[dtype.name]
            except KeyError:
                raise TypeError(
                    f"pyptx: no C++ scalar mapping for device-function type "
                    f"{dtype.name!r} (supported: {sorted(_CPP_TYPE_MAP)})"
                ) from None

        def struct_def(dtype: Struct) -> str:
            fields = "\n".join(
                f"    {cpp_type(ftype)} {field_name};"
                for field_name, ftype in dtype.fields
            )
            return f"struct {dtype.name} {{\n{fields}\n}};"

        # Struct definitions must precede the declaration that uses them.
        defs: list[str] = []
        for dtype in self._args:
            if isinstance(dtype, Struct) and not any(
                d.startswith(f"struct {dtype.name} ") for d in defs
            ):
                defs.append(struct_def(dtype))
        if isinstance(self._ret, Struct) and not any(
            d.startswith(f"struct {self._ret.name} ") for d in defs
        ):
            defs.append(struct_def(self._ret))

        ret_cpp = (
            cpp_type(self._ret) if self._ret is not None else "void"
        )
        param_list = ", ".join(
            f"{cpp_type(dtype)} {name}"
            for name, dtype in zip(self._positional_names, self._args)
        )
        lines = [
            "// Generated by pyptx from device function "
            f"{self._name!r}.",
            f"// Do not edit: must match the PTX ABI of {self._name}.ptx.",
            "#pragma once",
            "",
        ]
        lines.extend(defs)
        if defs:
            lines.append("")
        lines.append('extern "C" __device__')
        lines.append(f"{ret_cpp} {self._name}({param_list});")
        return "\n".join(lines) + "\n"

    def export(
        self,
        *,
        path: str | None = None,
        header: str | None = None,
        arch: str | None = None,
        version: tuple[int, int] | None = None,
    ) -> None:
        """Export the device function as a PTX file and/or a CUDA header.

        Args:
            path: destination for the standalone ``.ptx`` module.
            header: destination for the ``extern "C"`` ``.cuh`` declaration.
            arch: target arch, e.g. ``"sm_120"`` (falls back to the
                decorator's ``arch=``).
            version: PTX ISA version override.
        """
        if path is not None:
            text = self.ptx(arch=arch, version=version)
            _ensure_parent_dir(path)
            with open(path, "w") as f:
                f.write(text)
        if header is not None:
            _ensure_parent_dir(header)
            with open(header, "w") as f:
                f.write(self.cuda_declaration())


def _ordered_with_deps(
    direct: Iterable[DeviceFunction],
) -> list[DeviceFunction]:
    """Return ``direct`` plus their transitive callees, callees first.

    Traces each function on the way (idempotent — ``function()`` caches),
    which is what populates ``_deps``; dependencies discovered mid-trace
    are included. Used for module assembly so the emitted module defines
    every callee's ``.func`` before its caller.
    """
    ordered: list[DeviceFunction] = []
    seen: set[DeviceFunction] = set()

    def visit(df: DeviceFunction) -> None:
        if df in seen:
            return
        seen.add(df)
        df.function()
        for dep in df._deps:
            visit(dep)
        ordered.append(df)

    for df in direct:
        visit(df)
    return ordered


def _ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def device_function(
    args: tuple[PtxType | Ptr | Struct, ...],
    return_type: PtxType | Ptr | Struct | tuple | None = None,
    *,
    arch: str | None = None,
    version: tuple[int, int] | None = None,
) -> Callable[[Callable], DeviceFunction]:
    """Decorate a Python function as a reusable PTX device function.

    The body is written with the same explicit PTX DSL as kernels
    (``ptx.*``, ``reg.*``). Parameter binding follows the declared type:

    - scalars bind to a single register,
    - ``pred`` binds to a predicate register,
    - ``Ptr(T)`` binds to a ``.u64`` register (generic address),
    - ``Struct`` binds to a tuple of registers, one per field.

    The body returns a matching shape: a ``Reg``, or a tuple of ``Reg``
    for structs. ``return_type`` may also be a plain tuple of types, which
    becomes an anonymous struct (multiple return values).

    Args:
        args: one signature type per positional parameter, in order —
            scalars, ``Ptr``, or ``Struct``.
        return_type: scalar type, ``Ptr``, ``Struct``, tuple of types
            (multi-value return), or None for void.
        arch: optional default target for external-use export (e.g. "sm_120").
        version: optional PTX ISA version override for external-use export.

    Example:

        @device_function(args=(u32,), return_type=u32)
        def add_one(x):
            r = reg.scalar(u32)
            ptx.add(u32, r, x, 1)
            return r
    """
    def decorator(fn: Callable) -> DeviceFunction:
        return DeviceFunction(fn, args, return_type, arch=arch, version=version)
    return decorator


# Imported late to keep the type annotation above readable.
from pyptx.reg import Reg  # noqa: E402
