"""Thread-local tracing context for kernel construction.

When a @kernel-decorated function executes, a TraceContext is active.
All reg, smem, and ptx calls record into the current context.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Generator

from pyptx.ir.nodes import (
    ImmediateOperand,
    Instruction,
    Label,
    LabelOperand,
    RegDecl,
    Statement,
    VarDecl,
)


class TraceContext:
    """Accumulates IR nodes during kernel tracing."""

    def __init__(
        self,
        *,
        ptx_version: tuple[int, int] | None = None,
        target: str | None = None,
        lineinfo: bool = False,
    ) -> None:
        self.reg_decls: list[RegDecl] = []
        self.var_decls: list[VarDecl] = []
        self.statements: list[Statement] = []
        self.ptx_version: tuple[int, int] | None = ptx_version
        # The module target (e.g. "sm_120a") the kernel will be compiled
        # for. Used by the family-specific feature check in spec validation.
        self.target: str | None = target
        self._label_counter = 0
        self._reg_counter: dict[str, int] = {}  # prefix -> next id
        self._if_stack: list[tuple[str, str]] = []  # (else_lbl, end_lbl)
        # Loop-entry guards to re-verify when enclosing loop bodies complete:
        # (comparison setp position, guard statement position, comparison
        # input registers, while_do label).
        self._guard_obligations: list[tuple[int, int, set[str], str]] = []
        # Dynamic SMEM tracking: when total exceeds 48KB, kernel switches
        # to extern .shared mode with cuFuncSetAttribute at launch time.
        self.dyn_smem_offset: int = 0  # running byte offset
        self.force_dynamic_smem: bool = False  # set True to name allocs dyn_smem
        self._scope_depth: int = 0  # >0 means inside a ptx.scope() block
        # Module-level .file table: source path -> file index (1-based,
        # numbered in order of first use). Populated by ptx.file_ (explicit
        # index) and by the line-info hook. Written into the module by
        # Kernel/DeviceFunction assembly, never into the function body —
        # ptxas rejects a .file inside .entry/.func.
        self.file_table: dict[str, int] = {}
        # Line info: when on, every traced
        # instruction gets a .loc naming the Python line that emitted it,
        # unless that (file, line) is unchanged from the previous
        # instruction's. Labels, declarations and callseq blocks get none.
        self._lineinfo = lineinfo
        self._last_loc: tuple[str, int] | None = None

    def emit(self, stmt: Statement) -> None:
        """Record a statement (instruction, label, etc.)."""
        if self._lineinfo and isinstance(stmt, Instruction):
            self._attach_lineinfo(stmt)
        self.statements.append(stmt)

    def _attach_lineinfo(self, stmt: Instruction) -> None:
        """Prepend a .loc for stmt's source line when it changed.

        The walked frame is the first one outside pyptx (and the skip
        filter) — the task line that emitted this instruction. The file
        lands in the module's .file table; the column is 0 because Python
        offers no useful one here.
        """
        from pyptx.lineinfo import current_source

        src = current_source()
        if src is None or src == self._last_loc:
            return
        self._last_loc = src
        path, lineno = src
        idx = self.register_file(path)
        self.statements.append(Instruction(
            opcode=".loc",
            modifiers=(),
            operands=(
                ImmediateOperand(str(idx)),
                ImmediateOperand(str(lineno)),
                ImmediateOperand("0"),
            ),
        ))

    def register_file(self, path: str) -> int:
        """Return the .file index for path, assigning the next free one."""
        idx = self.file_table.get(path)
        if idx is None:
            idx = len(self.file_table) + 1
            self.file_table[path] = idx
        return idx

    def emit_reg_decl(self, decl: RegDecl) -> None:
        """Record a register declaration.

        When inside a ``ptx.scope()`` block, the decl goes into
        ``statements`` (block-local). Otherwise it goes into
        ``reg_decls`` (hoisted to function top).
        """
        if self._scope_depth > 0:
            self.statements.append(decl)
        else:
            self.reg_decls.append(decl)

    def fresh_label(self, prefix: str = "L") -> str:
        """Generate a unique label name."""
        n = self._label_counter
        self._label_counter += 1
        return f"$_{prefix}_{n}"

    def alloc_reg_name(self, prefix: str = "%r") -> int:
        """Return the next available index for a register prefix."""
        n = self._reg_counter.get(prefix, 0)
        self._reg_counter[prefix] = n + 1
        return n

    def body(self) -> tuple[Statement, ...]:
        """Return the full function body: decls then statements.

        Applies copy propagation to remove unnecessary mov instructions
        from RegArray.__setitem__ and operator sugar.
        """
        parts: list[Statement] = []
        parts.extend(self.reg_decls)
        parts.extend(self.var_decls)
        parts.extend(self.statements)
        return tuple(parts)


# -- Module .file table ------------------------------------------------------


def file_directives(file_table: dict[str, int]) -> tuple[Instruction, ...]:
    """Build the module-level ``.file`` directives from a trace file table.

    One ``.file <n> "<path>"`` per entry, ordered by index. These belong
    after the module header and before the declarations: ptxas rejects a
    ``.file`` inside a function body.
    """
    return tuple(
        Instruction(
            opcode=".file",
            modifiers=(),
            operands=(ImmediateOperand(str(idx)), LabelOperand(f'"{path}"')),
        )
        for path, idx in sorted(file_table.items(), key=lambda kv: kv[1])
    )


# -- Thread-local storage ---------------------------------------------------

_local = threading.local()


def get_ctx() -> TraceContext:
    """Get the active trace context. Raises if not inside a @kernel."""
    ctx: TraceContext | None = getattr(_local, "ctx", None)
    if ctx is None:
        raise RuntimeError(
            "No active kernel trace. "
            "This function must be called inside a @kernel-decorated function."
        )
    return ctx


@contextmanager
def trace_scope(
    *,
    ptx_version: tuple[int, int] | None = None,
    target: str | None = None,
    lineinfo: bool = False,
) -> Generator[TraceContext, None, None]:
    """Context manager that activates a fresh TraceContext."""
    ctx = TraceContext(ptx_version=ptx_version, target=target, lineinfo=lineinfo)
    old = getattr(_local, "ctx", None)
    _local.ctx = ctx
    try:
        yield ctx
    finally:
        _local.ctx = old
