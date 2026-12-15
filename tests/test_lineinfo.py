"""Line info from the traced Python source.

What the tests cover:

* ptx.file_ records into the trace context's file table; Kernel and
  DeviceFunction assembly write one .file <n> "<path>" per entry after
  the header and before the declarations. A hand-written ptx.loc keeps
  working and refers to the recorded entry.
* With the switch on (lineinfo=True, PYPTX_LINEINFO=1 or
  pyptx.lineinfo.enable()), every traced instruction is preceded by a
  .loc naming the Python line that emitted it; labels, declarations and
  callseq blocks get none; the skip filter moves the blame off a helper
  layer; with the switch off the output is byte-identical.
* ptxas behavior, asserted by the probes below whenever ptxas is
  available: a .file inside a function body is a syntax error; the
  comma+semicolon .loc form (".loc 1, 42, 0;") is a syntax error; the
  canonical .file 1 "path" / .loc 1 42 0 forms assemble, also under
  -c --generate-line-info.
"""

import inspect
import os
import shutil
import subprocess
import tempfile

import pytest

from pyptx._trace import file_directives
from pyptx.emitter import emit
from pyptx.ir.nodes import ImmediateOperand, Instruction, LabelOperand
from pyptx.kernel import kernel
from pyptx.parser import parse
from pyptx import reg
import pyptx.ptx as ptx
from pyptx.types import b32, pred, u32, u64


def _find_tool(name: str) -> str | None:
    """Locate a CUDA binary: $PYPTX_<NAME> override first, then PATH."""
    override = os.environ.get(f"PYPTX_{name.upper()}")
    if override:
        return override
    return shutil.which(name)


def _find_ptxas() -> str | None:
    return _find_tool("ptxas")


def _trace_with_file() -> str:
    @kernel(arch="sm_90a")
    def k():
        ptx.file_(1, "task.py")
        ptx.loc(1, 42, 0)
        r = reg.scalar(b32)
        ptx.mov(b32, r, 42)
        ptx.ret()

    return k.ptx()


# ---------------------------------------------------------------------------
# The .file table
# ---------------------------------------------------------------------------

class TestFileTable:
    def test_file_lands_at_module_level(self):
        text = _trace_with_file()
        entry_pos = text.index(".entry k()")
        file_line = '.file 1 "task.py"'
        assert text.count(file_line) == 1
        assert text.index(file_line) < entry_pos, ".file must precede .entry"
        # Not inside the function body: nothing between { and } .
        body = text[text.index("{"):text.rindex("}")]
        assert ".file" not in body

    def test_file_directive_is_canonical(self):
        """Space-separated, no trailing semicolon — the form ptxas accepts."""
        text = _trace_with_file()
        assert '.file 1 "task.py"\n' in text
        assert '.file 1, "task.py"' not in text
        assert '.file 1 "task.py";' not in text

    def test_hand_written_loc_refers_to_file_table(self):
        text = _trace_with_file()
        # Canonical in-body .loc, comma/semicolon-free.
        assert "\t.loc 1 42 0\n" in text
        assert ".loc 1, 42, 0" not in text
        # The .loc's file index is the recorded entry.
        file_idx_line = [l for l in text.splitlines() if l.startswith(".file")]
        assert file_idx_line == ['.file 1 "task.py"']

    def test_register_file_numbers_from_one_in_first_use_order(self):
        from pyptx._trace import TraceContext

        ctx = TraceContext()
        assert ctx.register_file("a.py") == 1
        assert ctx.register_file("b.py") == 2
        assert ctx.register_file("a.py") == 1  # idempotent per path
        assert ctx.file_table == {"a.py": 1, "b.py": 2}

    def test_file_directives_ordered_by_index(self):
        dirs = file_directives({"b.py": 2, "a.py": 1})
        assert dirs == (
            Instruction(
                opcode=".file",
                modifiers=(),
                operands=(ImmediateOperand("1"), LabelOperand('"a.py"')),
            ),
            Instruction(
                opcode=".file",
                modifiers=(),
                operands=(ImmediateOperand("2"), LabelOperand('"b.py"')),
            ),
        )

    def test_explicit_index_is_recorded(self):
        from pyptx._trace import TraceContext

        ctx = TraceContext()
        with _trace_scope(ctx):
            ptx.file_(3, "x.py")
        assert ctx.file_table == {"x.py": 3}
        dirs = file_directives(ctx.file_table)
        assert dirs[0].operands[0] == ImmediateOperand("3")


def _trace_scope(ctx):
    """Bind an existing TraceContext as the active one (for direct tests)."""
    from pyptx import _trace

    class _Binding:
        def __enter__(self):
            _trace._local.ctx = ctx

        def __exit__(self, *exc):
            _trace._local.ctx = None

    return _Binding()


# ---------------------------------------------------------------------------
# Round-trip through the parser
# ---------------------------------------------------------------------------

class TestRoundTrip:
    def test_module_round_trips_through_parser(self):
        text = _trace_with_file()
        assert emit(parse(text)) == text

    def test_file_survives_in_reconstructed_ir(self):
        """With raw_source stripped, the .file stays a module-level
        Instruction and renders canonically."""
        import dataclasses

        module = parse(_trace_with_file())
        files = [d for d in module.directives
                 if isinstance(d, Instruction) and d.opcode == ".file"]
        assert len(files) == 1
        assert files[0].operands == (
            ImmediateOperand("1"), LabelOperand('"task.py"'),
        )

        recon = emit(dataclasses.replace(
            module, raw_source=None, raw_header=None,
        ))
        assert '.file 1 "task.py"' in recon
        entry_pos = recon.index(".entry")
        assert recon.index('.file 1 "task.py"') < entry_pos


# ---------------------------------------------------------------------------
# Device functions
# ---------------------------------------------------------------------------

class TestDeviceFunction:
    def test_device_function_module_carries_its_file_table(self):
        from pyptx.device_function import device_function

        @device_function(args=(u32,), return_type=u32)
        def helper(x):
            ptx.file_(1, "helper.py")
            ptx.loc(1, 7, 0)
            return x * 2

        text = helper.ptx(arch="sm_90a")
        entry_pos = text.index(".func")
        assert text.count('.file 1 "helper.py"') == 1
        assert text.index('.file 1 "helper.py"') < entry_pos
        assert "\t.loc 1 7 0\n" in text

    def test_caller_does_not_inherit_callee_file_table(self):
        """A kernel calling a device function declares it .extern; the
        callee's .file belongs to the callee's own module."""
        from pyptx.device_function import device_function

        @device_function(args=(u32,), return_type=u32)
        def helper(x):
            ptx.file_(1, "helper.py")
            ptx.loc(1, 7, 0)
            return x * 2

        @kernel(arch="sm_90a")
        def k():
            r = reg.scalar(b32)
            ptx.mov(b32, r, 42)
            helper(r)
            ptx.ret()

        text = k.ptx()
        assert ".file" not in text
        assert "helper" in text  # declared .extern


# ---------------------------------------------------------------------------
# ptxas probes (recorded facts; skipped without ptxas)
# ---------------------------------------------------------------------------

def _run_ptxas(text: str, *flags: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [_find_ptxas(), *flags, "-"],
        input=text.encode(), capture_output=True,
    )


# A .file inside the function body is a syntax error. If a future ptxas
# tolerates it, flip this and update the note at the top of the file.
IN_BODY_FILE_ACCEPTED = False


@pytest.mark.skipif(_find_ptxas() is None, reason="ptxas not available")
class TestPtxas:
    def test_in_body_file_is_rejected(self):
        in_body_file = """\
.version 8.5
.target sm_90a
.address_size 64

.visible .entry k()
{
	.file 1 "task.py"
	.reg .b32 %r0;
	mov.b32 %r0, 42;
	ret;
}
"""
        p = _run_ptxas(in_body_file, "-arch=sm_90a", "-o", "/dev/null")
        assert p.returncode == 0 if IN_BODY_FILE_ACCEPTED else p.returncode != 0
        if not IN_BODY_FILE_ACCEPTED:
            assert b".file" in p.stderr

    def test_module_file_with_loc_assembles_with_lineinfo(self):
        text = _trace_with_file()
        p = _run_ptxas(
            text, "-arch=sm_90a", "--generate-line-info", "-o", "/dev/null",
        )
        assert p.returncode == 0, p.stderr.decode()

    def test_comma_loc_form_is_rejected(self):
        """The comma+semicolon .loc form (.loc 1, 42, 0;) is not PTX
        ptxas accepts; the canonical space-separated form is mandatory."""
        comma_loc = """\
.version 8.5
.target sm_90a
.address_size 64

	.file 1 "task.py"
.visible .entry k()
{
	.reg .b32 %r0;
	.loc 1, 42, 0;
	mov.b32 %r0, 42;
	ret;
}
"""
        p = _run_ptxas(comma_loc, "-arch=sm_90a", "-o", "/dev/null")
        assert p.returncode != 0


# ---------------------------------------------------------------------------
# Through the toolchain: ptxas and the link
# ---------------------------------------------------------------------------

# A cubin assembled from a
# .loc-carrying PTX keeps the line tables with OR WITHOUT
# --generate-line-info. Flip this if a toolchain drops them without the
# flag.
PTXAS_NEEDS_LINEINFO_FLAG = False

# Whether nvJitLink keeps the line tables with NO -lineinfo option.
# Like ptxas, the tables survive without the flag.
# Pass -lineinfo anyway (see the debugging guide).
NVLINK_KEEPS_LINES_WITHOUT_OPTION = True


def _line_marker(path: str, line: int) -> str:
    """The nvdisasm --print-line-info marker for one source line."""
    return f'## File "{path}", line {line}'


def _nvdisasm_lineinfo(cubin: bytes) -> str:
    nvdisasm = _find_tool("nvdisasm")
    assert nvdisasm is not None
    with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as f:
        f.write(cubin)
        path = f.name
    try:
        out = subprocess.run(
            [nvdisasm, "--print-line-info", path],
            capture_output=True, text=True,
        )
        assert out.returncode == 0, out.stderr
        return out.stdout
    finally:
        os.unlink(path)


@pytest.mark.skipif(
    _find_ptxas() is None or _find_tool("nvdisasm") is None,
    reason="ptxas/nvdisasm not available",
)
class TestToolchain:
    def test_cubin_carries_the_python_lines(self, tmp_path):
        k = _opt_kernel()
        ptx_path = tmp_path / "k.ptx"
        ptx_path.write_text(k.ptx())
        store_line = _line_of(k._fn, 'ptx.inst.st.global_.u32(ptx.addr(g), a)')
        dead_line = _line_of(k._fn, "ptx.add(u32, dead, a, 3)")
        path = os.path.abspath(__file__)

        kept = {}
        for flag in ([], ["--generate-line-info"]):
            cubin = tmp_path / f"k{len(flag)}.cubin"
            p = subprocess.run(
                [_find_ptxas(), "-arch=sm_90a", *flag, "-c",
                 "-o", str(cubin), str(ptx_path)],
                capture_output=True, text=True,
            )
            assert p.returncode == 0, p.stderr
            listing = _nvdisasm_lineinfo(cubin.read_bytes())
            assert "## File" in listing
            # The store survives ptxas and carries its Python line; the
            # dead add produces no SASS and no line entry.
            kept[bool(flag)] = _line_marker(path, store_line) in listing
            if flag:
                assert _line_marker(path, dead_line) not in listing

        assert kept[True], "lines lost even with --generate-line-info"
        assert kept[False] == (not PTXAS_NEEDS_LINEINFO_FLAG), (
            "recorded ptxas behavior changed; update PTXAS_NEEDS_LINEINFO_FLAG"
        )

    def test_linker_preserves_lineinfo(self):
        """The image pyptx.linker.link produces keeps the .loc tables of
        both inputs (kernel + callee linked from separate modules)."""
        from pyptx.device_function import device_function
        from pyptx.linker import link, nvjitlink_available

        if not nvjitlink_available():
            pytest.skip("libnvJitLink not available")

        @device_function(args=(u32,), return_type=u32, lineinfo=True)
        def li_helper(x):
            r = reg.scalar(u32)
            ptx.add(u32, r, x, 1)
            return r

        @kernel(arch="sm_90a", lineinfo=True)
        def li_caller():
            a = reg.scalar(u32)
            ptx.mov(u32, a, 7)
            li_helper(a)
            ptx.ret()

        cubin = link(
            [li_helper.ptx(arch="sm_90a"), li_caller.ptx()],
            arch="sm_90a",
            options=["-lineinfo"],
        )
        listing = _nvdisasm_lineinfo(cubin)
        path = os.path.abspath(__file__)
        assert _line_marker(path, _line_of(li_helper._fn, "ptx.add(u32, r, x, 1)")) in listing
        assert _line_marker(path, _line_of(li_caller._fn, "ptx.mov(u32, a, 7)")) in listing

    def test_linker_without_option_keeps_lines(self):
        """Pins the recorded nvJitLink behavior (see the constant above):
        the linked cubin keeps the line tables with no -lineinfo too."""
        from pyptx.linker import link, nvjitlink_available

        if not nvjitlink_available() or _find_tool("nvdisasm") is None:
            pytest.skip("libnvJitLink/nvdisasm not available")

        k = _opt_kernel()
        cubin = link([k.ptx()], arch="sm_90a")
        store_line = _line_of(k._fn, 'ptx.inst.st.global_.u32(ptx.addr(g), a)')
        kept = _line_marker(os.path.abspath(__file__), store_line) \
            in _nvdisasm_lineinfo(cubin)
        if NVLINK_KEEPS_LINES_WITHOUT_OPTION is None:
            pytest.skip(
                "record now: nvJitLink without -lineinfo kept lines="
                f"{kept} — set NVLINK_KEEPS_LINES_WITHOUT_OPTION"
            )
        assert kept == NVLINK_KEEPS_LINES_WITHOUT_OPTION


# ---------------------------------------------------------------------------
# The hook and the switch
# ---------------------------------------------------------------------------

import pyptx.lineinfo as lineinfo

HELPER = "tests._lineinfo_helper"


def _line_of(fn, needle: str) -> int:
    """Absolute line number of the first line of fn's source containing
    needle."""
    lines, start = inspect.getsourcelines(fn)
    for i, line in enumerate(lines):
        if needle in line:
            return start + i
    raise AssertionError(f"{needle!r} not in {fn.__name__} source")


def _body_lines(text: str) -> list[str]:
    return text[text.index("{"):text.rindex("}")].splitlines()


class TestHook:
    @kernel(arch="sm_90a", lineinfo=True)
    def k_lines():
        r = reg.scalar(b32)
        ptx.mov(b32, r, 42)
        ptx.mov(b32, r, 43); ptx.mov(b32, r, 44)
        ptx.ret()

    def test_loc_names_the_emitting_line(self):
        fn = type(self).k_lines._fn
        text = type(self).k_lines.ptx()
        body = "\n".join(_body_lines(text))
        # One .loc per distinct source line, naming that line; the two
        # movs emitted on one line share a single .loc.
        for needle in ("ptx.mov(b32, r, 42)", "ptx.mov(b32, r, 43)", "ptx.ret()"):
            line = _line_of(fn, needle)
            assert f"\t.loc 1 {line} 0" in body, (needle, body)
        # The 44-mov follows the 43-mov with no .loc of its own.
        assert body.index("mov.b32 %r0, 43") < body.index("mov.b32 %r0, 44")
        seg = body[body.index("mov.b32 %r0, 43"):body.index("mov.b32 %r0, 44")]
        assert ".loc" not in seg

    def test_file_table_holds_the_absolute_test_file(self):
        text = type(self).k_lines.ptx()
        assert f'.file 1 "{os.path.abspath(__file__)}"' in text
        # Every .loc refers to that entry (index 1).
        for line in text.splitlines():
            if line.strip().startswith(".loc"):
                assert line.split()[1] == "1"

    def test_no_loc_repeats_a_line(self):
        module = parse(type(self).k_lines.ptx())
        func = module.directives[-1]
        locs = [
            (s.operands[0].text, s.operands[1].text)
            for s in func.body
            if isinstance(s, Instruction) and s.opcode == ".loc"
        ]
        assert len(locs) == len(set(locs))

    def test_labels_and_declarations_get_none(self):
        @kernel(arch="sm_90a", lineinfo=True)
        def k_branchy():
            r = reg.scalar(b32)
            p = reg.scalar(pred)
            c = r < 100
            with ptx.if_(c):
                ptx.mov(b32, r, 1)
            ptx.ret()

        func = parse(k_branchy.ptx()).directives[-1]
        body = func.body
        # The .reg decl leads the body: nothing (in particular no .loc)
        # before it, and no .loc anywhere in front of a Label.
        assert not isinstance(body[0], Instruction) or body[0].opcode != ".loc"
        for i, s in enumerate(body):
            if isinstance(s, Instruction) and s.opcode == ".loc":
                nxt = body[i + 1]
                assert isinstance(nxt, Instruction), f".loc before {nxt!r}"
                assert nxt.opcode != ".loc"

    def test_switch_off_is_byte_identical(self):
        """With the switch off the output is exactly what the tracer
        emitted before line info existed."""
        @kernel(arch="sm_90a")
        def k_plain():
            r = reg.scalar(b32)
            ptx.mov(b32, r, 42)
            ptx.ret()

        assert k_plain.ptx() == (
            ".version 8.5\n"
            ".target sm_90a\n"
            ".address_size 64\n"
            "\n"
            ".visible .entry k_plain()\n"
            "{\n"
            "\t.reg .b32 %r0;\n"
            "\tmov.b32 %r0, 42;\n"
            "\tret;\n"
            "}\n"
        )
        assert ".loc" not in k_plain.ptx()
        assert ".file" not in k_plain.ptx()


class TestSwitch:
    def _kernel(self):
        @kernel(arch="sm_90a")
        def k():
            r = reg.scalar(b32)
            ptx.mov(b32, r, 42)
            ptx.ret()

        return k

    def test_env_switch(self, monkeypatch):
        k = self._kernel()
        monkeypatch.setenv("PYPTX_LINEINFO", "1")
        assert ".loc" in k.ptx()
        monkeypatch.delenv("PYPTX_LINEINFO")
        assert ".loc" not in k.ptx()

    def test_enable_disable(self):
        k = self._kernel()
        lineinfo.enable()
        try:
            assert ".loc" in k.ptx()
        finally:
            lineinfo.disable()
        assert ".loc" not in k.ptx()

    def test_explicit_argument_wins(self, monkeypatch):
        k = self._kernel()
        monkeypatch.setenv("PYPTX_LINEINFO", "1")

        @kernel(arch="sm_90a", lineinfo=False)
        def k_off():
            r = reg.scalar(b32)
            ptx.mov(b32, r, 42)
            ptx.ret()

        assert ".loc" not in k_off.ptx()

        @kernel(arch="sm_90a", lineinfo=True)
        def k_on():
            r = reg.scalar(b32)
            ptx.mov(b32, r, 42)
            ptx.ret()

        monkeypatch.delenv("PYPTX_LINEINFO")
        assert ".loc" in k_on.ptx()

    def test_cache_never_mixes_switch_states(self, monkeypatch):
        """A module traced without line info is never reused for one that
        asks for it, and vice versa."""
        k = self._kernel()
        monkeypatch.setenv("PYPTX_LINEINFO", "1")
        with_loc = k.ptx()
        monkeypatch.delenv("PYPTX_LINEINFO")
        without_loc = k.ptx()
        monkeypatch.setenv("PYPTX_LINEINFO", "1")
        assert ".loc" in with_loc
        assert ".loc" not in without_loc
        assert k.ptx() == with_loc  # the on-trace again, not the off one


class TestSkipFilter:
    def test_helper_takes_the_blame_by_default(self):
        from tests import _lineinfo_helper as helper

        @kernel(arch="sm_90a", lineinfo=True)
        def k():
            helper.emit_mov(7)
            ptx.ret()

        text = k.ptx()
        helper_path = os.path.abspath(helper.__file__)
        assert f'.file 1 "{helper_path}"' in text
        mov_line = _line_of(helper.emit_mov, "ptx.mov(b32, r, val)")
        assert f"\t.loc 1 {mov_line} 0" in text

    def test_skip_filter_moves_blame_to_the_caller(self, monkeypatch):
        from tests import _lineinfo_helper as helper

        monkeypatch.setattr(lineinfo, "_SKIP_PREFIXES", (HELPER,))

        @kernel(arch="sm_90a", lineinfo=True)
        def k():
            helper.emit_mov(7)
            ptx.ret()

        text = k.ptx()
        helper_path = os.path.abspath(helper.__file__)
        assert helper_path not in text
        test_path = os.path.abspath(__file__)
        assert f'.file 1 "{test_path}"' in text
        # The .loc names the kernel-body line that called the helper.
        call_line = _line_of(k._fn, "helper.emit_mov(7)")
        assert f"\t.loc 1 {call_line} 0" in text


class TestDeviceFunctionSwitch:
    def test_scaffolding_takes_the_def_line(self):
        """ld.param/st.param/ret are pyptx-generated; they attribute to
        the decorated function's def line (like an nvcc prologue), not
        to whichever line called .ptx()."""
        import inspect

        from pyptx.device_function import device_function

        @device_function(args=(u32,), return_type=u32, lineinfo=True)
        def li_step(x):
            r = reg.scalar(u32)
            ptx.add(u32, r, x, 1)
            return r

        call_line = inspect.currentframe().f_lineno + 1
        text = li_step.ptx(arch="sm_90a")
        def_line = li_step._fn.__code__.co_firstlineno
        body_line = _line_of(li_step._fn, "ptx.add(u32, r, x, 1)")

        lines = text.splitlines()

        def loc_before(prefix: str) -> str:
            i = next(j for j, l in enumerate(lines)
                     if l.strip().startswith(prefix))
            return lines[i - 1].strip()

        assert loc_before("ld.param.u32") == f".loc 1 {def_line} 0"
        assert loc_before("add.u32") == f".loc 1 {body_line} 0"
        assert loc_before("st.param.u32") == f".loc 1 {def_line} 0"
        # The .ptx() call site never takes the blame.
        assert f".loc 1 {call_line} 0" not in text

    def test_device_function_switch(self):
        from pyptx.device_function import device_function

        @device_function(args=(u32,), return_type=u32, lineinfo=True)
        def on_fn(x):
            r = reg.scalar(u32)
            ptx.mov(u32, r, x)
            return r

        text = on_fn.ptx(arch="sm_90a")
        assert "\t.loc 1 " in text
        assert os.path.abspath(__file__) in text

        @device_function(args=(u32,), return_type=u32)
        def off_fn(x):
            r = reg.scalar(u32)
            ptx.mov(u32, r, x)
            return r

        assert ".loc" not in off_fn.ptx(arch="sm_90a")

    def test_cached_trace_never_mixes_switch_states(self, monkeypatch):
        from pyptx.device_function import device_function

        @device_function(args=(u32,), return_type=u32)
        def df(x):
            r = reg.scalar(u32)
            ptx.mov(u32, r, x)
            return r

        monkeypatch.setenv("PYPTX_LINEINFO", "1")
        assert ".loc" in df.ptx(arch="sm_90a")
        monkeypatch.delenv("PYPTX_LINEINFO")
        assert ".loc" not in df.ptx(arch="sm_90a")


# ---------------------------------------------------------------------------
# The optimizer carries the attribution
# ---------------------------------------------------------------------------

from collections import Counter

from pyptx.ir.nodes import Function as FuncNode
from pyptx.ir.optimize import optimize_module


def _opt_kernel():
    """A kernel that gives the passes something to do: a duplicate
    invariant compute (gvn), a dead def (dce), a conditional (labels) —
    plus an unremovable global store, so ptxas cannot optimize the whole
    body away when the cubin tests look for its lines."""

    @kernel(
        arch="sm_90a",
        lineinfo=True,
        raw_params=(("u64.ptr.global.palign1", "out"),),
    )
    def k_opt():
        r = reg.array(b32, 4)
        a = reg.scalar(u32)
        ptx.add(u32, a, 10, 20)
        ptx.add(u32, a, 10, 20)
        dead = reg.scalar(u32)
        ptx.add(u32, dead, a, 3)  # dead def -> dce removes
        ptx.mov(b32, r[0], a)
        rd = reg.scalar(u64)
        ptx.inst.ld.param.u64(rd, ptx.addr("out"))
        g = reg.scalar(u64)
        ptx.inst.cvta.to.global_.u64(g, rd)
        ptx.inst.st.global_.u32(ptx.addr(g), a)
        p = a < 100
        with ptx.if_(p):
            ptx.mov(b32, r[1], 1)
        ptx.ret()

    return k_opt


def _opcode_line_pairs(module):
    """(opcode, (file_idx, line)) per instruction; line None when the
    instruction continues the previous .loc's line."""
    func = next(d for d in module.directives if isinstance(d, FuncNode))
    pairs = []
    pending = None
    for s in func.body:
        if isinstance(s, Instruction) and s.opcode == ".loc" \
                and len(s.operands) == 3:
            pending = (s.operands[0].text, s.operands[1].text)
        elif isinstance(s, Instruction) and s.opcode != ".loc":
            pairs.append((s.opcode, pending))
            pending = None
    return pairs


class TestOptimizer:
    def test_lines_survive_every_level(self):
        k = _opt_kernel()
        base = Counter(_opcode_line_pairs(k.module()))
        for level in (1, 2, 3, 4, 5):
            opt = Counter(_opcode_line_pairs(
                optimize_module(k.module(), level=level),
            ))
            extra = opt - base  # nothing appears that wasn't there before
            assert not extra, f"level {level} invented {dict(extra)}"

    def test_optimization_actually_ran(self):
        """The sweep above must not be vacuous: level 1 removes the
        duplicate add and the dead mul."""
        k = _opt_kernel()
        base = _opcode_line_pairs(k.module())
        opt = _opcode_line_pairs(optimize_module(k.module(), level=1))
        assert len(opt) < len(base)

    def test_removed_instruction_takes_its_loc_along(self):
        k = _opt_kernel()
        dead_line = _line_of(k._fn, "ptx.add(u32, dead, a, 3)")
        opt = optimize_module(k.module(), level=1)
        body = "\n".join(_body_lines(emit(opt)))
        # The dead add and its .loc are gone from the module entirely:
        # its line produced only that instruction.
        assert f".loc 1 {dead_line} 0" not in body

    def test_function_a_pass_cannot_handle_stays_unchanged(self):
        """setmaxnreg bodies are skipped wholesale (see optimize_body);
        the .loc statements come out exactly as traced."""

        @kernel(arch="sm_90a", lineinfo=True)
        def k_regbudget():
            r = reg.scalar(b32)
            ptx.setmaxnreg(240, inc=True)
            ptx.mov(b32, r, 42)
            ptx.ret()

        import warnings as _w

        before = k_regbudget.ptx()
        with _w.catch_warnings(record=True) as caught:
            _w.simplefilter("always")
            opt = optimize_module(k_regbudget.module(), level=5)
        assert any("setmaxnreg" in str(w.message) for w in caught)
        assert emit(opt) == before

    def test_optimized_lineinfo_module_assembles(self):
        """End to end: the optimized module's .loc/.file survive emission
        and ptxas still takes them (skipped without ptxas)."""
        k = _opt_kernel()
        text = emit(optimize_module(k.module(), level=4))
        assert ".loc 1 " in text
        assert ".file 1 " in text
        if _find_ptxas() is None:
            pytest.skip("ptxas not available")
        p = _run_ptxas(
            text, "-arch=sm_90a", "--generate-line-info", "-o", "/dev/null",
        )
        assert p.returncode == 0, p.stderr.decode()
