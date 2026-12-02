"""Tests for @pyptx.device_function.

Covers the feature layer by layer:

- tracing: definition structure, return plumbing, validation
- internal calls: intra-module call-site emission inside @kernel modules
- external use: standalone PTX export + extern "C" header generation

GPU tests (ptxas assembly, driver-JIT launch) skip automatically when the
toolchain / device is unavailable.
"""

import ctypes
import re
import shutil
import struct

import pytest

from pyptx import device_function, kernel, ptx, reg
from pyptx._trace import trace_scope
from pyptx.device_function import DeviceFunction, _ordered_with_deps
from pyptx.emitter import emit
from pyptx.ir.nodes import Block, Function, Instruction
from pyptx.ir.types import LinkingDirective
from pyptx.parser import parse
from pyptx.types import PtxType, bf16, f16, f32, f64, s16, s64, u32, u64, u8


@device_function(args=(u32,), return_type=u32)
def add_one(x):
    r = reg.scalar(u32)
    ptx.add(u32, r, x, 1)
    return r


@device_function(args=(u32, u32), return_type=None)
def add_two_void(a, b):
    r = reg.scalar(u32)
    ptx.add(u32, r, a, b)
    return None


# ---------------------------------------------------------------------------
# P1: definition tracing
# ---------------------------------------------------------------------------


class TestDefinition:
    def test_function_node_structure(self):
        func = add_one.function()
        assert isinstance(func, Function)
        assert not func.is_entry
        assert func.name == "add_one"
        assert func.linking is LinkingDirective.VISIBLE
        assert [p.name for p in func.params] == ["add_one_param_0"]
        assert func.return_params is not None
        assert [p.name for p in func.return_params] == ["add_one_retval0"]
        opcodes = [s.opcode for s in func.body if isinstance(s, Instruction)]
        assert opcodes == ["ld", "add", "st", "ret"]

    def test_void_function_has_no_return_params(self):
        func = add_two_void.function()
        assert func.return_params is None
        opcodes = [s.opcode for s in func.body if isinstance(s, Instruction)]
        assert opcodes == ["ld", "ld", "add", "ret"]

    def test_function_cached(self):
        assert add_one.function() is add_one.function()

    def test_standalone_module_golden(self):
        text = add_one.ptx(arch="sm_90")
        assert text == (
            ".version 8.5\n"
            ".target sm_90\n"
            ".address_size 64\n"
            "\n"
            ".visible .func (.param .b32 add_one_retval0) add_one(\n"
            "\t.param .b32 add_one_param_0\n"
            ")\n"
            "{\n"
            "\t.reg .u32 %r0;\n"
            "\t.reg .u32 %r1;\n"
            "\tld.param.u32 %r0, [add_one_param_0];\n"
            "\tadd.u32 %r1, %r0, 1;\n"
            "\tst.param.u32 [add_one_retval0], %r1;\n"
            "\tret;\n"
            "}\n"
        )

    def test_module_roundtrip(self):
        text = add_one.ptx(arch="sm_90")
        assert emit(parse(text)) == text

    def test_arch_required_for_module(self):
        @device_function(args=(u32,), return_type=u32)
        def needs_arch(x):
            r = reg.scalar(u32)
            ptx.add(u32, r, x, 1)
            return r

        with pytest.raises(ValueError, match="no target arch"):
            needs_arch.module()
        assert needs_arch.ptx(arch="sm_120").startswith(".version")


# ---------------------------------------------------------------------------
# P2 (internal calls): call-site emission in kernel modules
# ---------------------------------------------------------------------------


@kernel(
    raw_params=(("u64.ptr.global.palign1", "out"),),
    block=(256, 1, 1),
    arch="sm_90",
)
def call_add_one(out):
    rd = reg.scalar(u64)
    ptx.inst.ld.param.u64(rd, ptx.addr("out"))
    g = reg.scalar(u64)
    ptx.inst.cvta.to.global_.u64(g, rd)
    tid = reg.from_(ptx.special.tid.x(), u32)
    y = add_one(tid)
    z = add_one(y)
    off = reg.scalar(u64)
    ptx.inst.mul.wide.u32(off, tid, 4)
    addr = reg.scalar(u64)
    ptx.add(u64, addr, g, off)
    ptx.inst.st.global_.u32(ptx.addr(addr), z)
    ptx.ret()


class TestCallSite:
    def test_module_contains_func_and_entry(self):
        mod = call_add_one.module()
        funcs = [d for d in mod.directives if isinstance(d, Function)]
        assert len(funcs) == 2
        # .func definitions come first, .entry last.
        assert funcs[0].name == "add_one" and not funcs[0].is_entry
        assert funcs[1].name == "call_add_one" and funcs[1].is_entry

    def test_callseq_golden(self):
        text = emit(call_add_one.module())
        first_callseq = (
            "\t{\n"
            "\t\t.param .b32 param0;\n"
            "\t\tst.param.u32 [param0], %r0;\n"
            "\t\t.param .b32 retval0;\n"
            "\t\tcall.uni (retval0), add_one, (param0);\n"
            "\t\tld.param.u32 %r1, [retval0];\n"
            "\t}\n"
        )
        assert first_callseq in text
        # Two calls; block-local param names are reused across callseq
        # blocks (matching NVCC), with the second call fed by the first
        # call's result register.
        assert text.count("call.uni (retval0), add_one, (param0);") == 2
        assert "\t\tst.param.u32 [param0], %r1;" in text

    def test_module_roundtrip(self):
        text = emit(call_add_one.module())
        assert emit(parse(text)) == text

    def test_device_function_reused_across_kernels(self):
        # Tracing a second kernel must not duplicate or mutate the cached
        # .func definition.
        func_before = add_one.function()

        @kernel(
            raw_params=(("u64.ptr.global.palign1", "out"),),
            block=(64, 1, 1),
            arch="sm_90",
        )
        def another(out):
            tid = reg.from_(ptx.special.tid.x(), u32)
            y = add_one(tid)
            ptx.ret()

        mod = another.module()
        funcs = [d for d in mod.directives if isinstance(d, Function)]
        assert len(funcs) == 2
        assert funcs[0] is func_before


# ---------------------------------------------------------------------------
# Device -> device calls (transitive module assembly)
# ---------------------------------------------------------------------------


@device_function(args=(u32,), return_type=u32)
def d2d_inner(x):
    r = reg.scalar(u32)
    ptx.add(u32, r, x, 1)
    return r


@device_function(args=(u32,), return_type=u32)
def d2d_outer(x):
    y = d2d_inner(x)
    r = reg.scalar(u32)
    ptx.add(u32, r, y, 2)
    return r


@kernel(
    raw_params=(("u64.ptr.global.palign1", "out"),),
    block=(256, 1, 1),
    arch="sm_90",
)
def call_d2d_outer(out):
    rd = reg.scalar(u64)
    ptx.inst.ld.param.u64(rd, ptx.addr("out"))
    g = reg.scalar(u64)
    ptx.inst.cvta.to.global_.u64(g, rd)
    tid = reg.from_(ptx.special.tid.x(), u32)
    y = d2d_outer(tid)
    off = reg.scalar(u64)
    ptx.inst.mul.wide.u32(off, tid, 4)
    addr = reg.scalar(u64)
    ptx.add(u64, addr, g, off)
    ptx.inst.st.global_.u32(ptx.addr(addr), y)
    ptx.ret()


class TestDeviceToDevice:
    def test_external_module_contains_callee_first(self):
        text = d2d_outer.ptx(arch="sm_90")
        # inner's .func is defined before outer's; outer's body callseq
        # references inner by name.
        assert text.index("d2d_inner(") < text.index("d2d_outer(")
        callseq = (
            "\t{\n"
            "\t\t.param .b32 param0;\n"
            "\t\tst.param.u32 [param0], %r0;\n"
            "\t\t.param .b32 retval0;\n"
            "\t\tcall.uni (retval0), d2d_inner, (param0);\n"
            "\t\tld.param.u32 %r1, [retval0];\n"
            "\t}\n"
        )
        assert callseq in text

    def test_kernel_module_is_transitive_and_ordered(self):
        text = emit(call_d2d_outer.module())
        order = re.findall(r"\.visible \.(func|entry)(?: \([^)]*\))? (\w+)\(", text)
        assert order == [
            ("func", "d2d_inner"),
            ("func", "d2d_outer"),
            ("entry", "call_d2d_outer"),
        ]

    def test_shared_callee_dedup_and_order(self):
        # Direct list [outer, inner]: outer is traced first (populating its
        # dep on inner), inner must be emitted once, before outer.
        ordered = _ordered_with_deps((d2d_outer, d2d_inner))
        assert ordered == [d2d_inner, d2d_outer]

    def test_cached_definition_stable(self):
        assert d2d_outer.function() is d2d_outer.function()
        assert d2d_inner.function() is d2d_inner.function()

    def test_module_roundtrip(self):
        text = d2d_outer.ptx(arch="sm_90")
        assert emit(parse(text)) == text

    def test_kernel_module_roundtrip(self):
        text = emit(call_d2d_outer.module())
        assert emit(parse(text)) == text

    def test_bad_call_args_still_rejected(self):
        with pytest.raises(TypeError, match="must.*be a register"):
            with trace_scope():
                d2d_outer(42)


# ---------------------------------------------------------------------------
# P4: wider scalars (u64/s64/f64/f32) and void callees
# ---------------------------------------------------------------------------


@device_function(args=(u64, u64), return_type=u64)
def p4_add64(a, b):
    r = reg.scalar(u64)
    ptx.add(u64, r, a, b)
    return r


@device_function(args=(s64,), return_type=s64)
def p4_neg64(x):
    zero = reg.scalar(s64)
    ptx.mov(s64, zero, 0)
    r = reg.scalar(s64)
    ptx.sub(s64, r, zero, x)
    return r


@device_function(args=(f64, f64), return_type=f64)
def p4_dmul(x, y):
    r = reg.scalar(f64)
    ptx.mul(f64, r, x, y)
    return r


@device_function(args=(f32, f32), return_type=f32)
def p4_fmul(x, y):
    r = reg.scalar(f32)
    ptx.mul(f32, r, x, y)
    return r


@kernel(
    raw_params=(("u64.ptr.global.palign1", "out"),),
    block=(256, 1, 1),
    arch="sm_90",
)
def call_p4_add64(out):
    g = _global_out()
    tid = reg.from_(ptx.special.tid.x(), u32)
    tid64 = reg.scalar(u64)
    ptx.inst.cvt.u64.u32(tid64, tid)
    three = reg.scalar(u64)
    ptx.mov(u64, three, 3)
    res = p4_add64(tid64, three)
    off = reg.scalar(u64)
    ptx.inst.mul.wide.u32(off, tid, 8)
    addr = reg.scalar(u64)
    ptx.add(u64, addr, g, off)
    ptx.inst.st.global_.u64(ptx.addr(addr), res)
    ptx.ret()


def _global_out():
    """Load the 'out' kernel param and cvta it to a global generic address."""
    rd = reg.scalar(u64)
    ptx.inst.ld.param.u64(rd, ptx.addr("out"))
    g = reg.scalar(u64)
    ptx.inst.cvta.to.global_.u64(g, rd)
    return g


@kernel(
    raw_params=(("u64.ptr.global.palign1", "out"),),
    block=(256, 1, 1),
    arch="sm_90",
)
def call_add_two_void(out):
    g = _global_out()
    tid = reg.from_(ptx.special.tid.x(), u32)
    one = reg.scalar(u32)
    ptx.mov(u32, one, 1)
    add_two_void(tid, one)
    off = reg.scalar(u64)
    ptx.inst.mul.wide.u32(off, tid, 4)
    addr = reg.scalar(u64)
    ptx.add(u64, addr, g, off)
    ptx.inst.st.global_.u32(ptx.addr(addr), tid)
    ptx.ret()


@kernel(
    raw_params=(("u64.ptr.global.palign1", "out"),),
    block=(256, 1, 1),
    arch="sm_90",
)
def call_p4_neg64(out):
    g = _global_out()
    tid = reg.from_(ptx.special.tid.x(), u32)
    tid64 = reg.scalar(s64)
    ptx.inst.cvt.s64.u32(tid64, tid)
    res = p4_neg64(tid64)
    off = reg.scalar(u64)
    ptx.inst.mul.wide.u32(off, tid, 8)
    addr = reg.scalar(u64)
    ptx.add(u64, addr, g, off)
    ptx.inst.st.global_.s64(ptx.addr(addr), res)
    ptx.ret()


@kernel(
    raw_params=(("u64.ptr.global.palign1", "out"),),
    block=(256, 1, 1),
    arch="sm_90",
)
def call_p4_dmul(out):
    g = _global_out()
    tid = reg.from_(ptx.special.tid.x(), u32)
    x = reg.scalar(f64)
    ptx.inst.cvt.rn.f64.u32(x, tid)
    two = reg.scalar(f64)
    ptx.mov(f64, two, 2.0)
    res = p4_dmul(x, two)
    off = reg.scalar(u64)
    ptx.inst.mul.wide.u32(off, tid, 8)
    addr = reg.scalar(u64)
    ptx.add(u64, addr, g, off)
    ptx.inst.st.global_.f64(ptx.addr(addr), res)
    ptx.ret()


@kernel(
    raw_params=(("u64.ptr.global.palign1", "out"),),
    block=(256, 1, 1),
    arch="sm_90",
)
def call_p4_fmul(out):
    g = _global_out()
    tid = reg.from_(ptx.special.tid.x(), u32)
    x = reg.scalar(f32)
    ptx.inst.cvt.rn.f32.u32(x, tid)
    two = reg.scalar(f32)
    ptx.mov(f32, two, 2.0)
    res = p4_fmul(x, two)
    off = reg.scalar(u64)
    ptx.inst.mul.wide.u32(off, tid, 4)
    addr = reg.scalar(u64)
    ptx.add(u64, addr, g, off)
    ptx.inst.st.global_.f32(ptx.addr(addr), res)
    ptx.ret()


class TestBroadTypes:
    def test_wide_scalar_slots(self):
        text = p4_add64.ptx(arch="sm_90")
        assert "(.param .b64 p4_add64_retval0)" in text
        assert "ld.param.u64" in text
        assert "st.param.u64 [p4_add64_retval0]" in text

    def test_s64_uses_typed_access(self):
        text = p4_neg64.ptx(arch="sm_90")
        assert ".param .b64 p4_neg64_param_0" in text
        assert "ld.param.s64" in text
        assert "st.param.s64 [p4_neg64_retval0]" in text

    def test_void_kernel_callseq_has_no_retval(self):
        text = emit(call_add_two_void.module())
        assert "call.uni add_two_void, (param0, param1);" in text
        assert "retval0" not in text

    def test_generic_ptr_param_roundtrip(self):
        # NVCC emits '.ptr .align 1' with no state space for generic
        # pointers; the parser must accept and re-emit it byte-identically.
        nvcc_text = (
            ".version 8.5\n"
            ".target sm_90\n"
            ".address_size 64\n"
            "\n"
            ".visible .entry _Z1kPj(\n"
            "\t.param .u64 .ptr .align 1 _Z1kPj_param_0\n"
            ")\n"
            "{\n"
            "\t.reg .b64 \t%rd1;\n"
            "\tld.param.b64 \t%rd1, [_Z1kPj_param_0];\n"
            "\tret;\n"
            "}\n"
        )
        assert emit(parse(nvcc_text)) == nvcc_text

    def test_unsupported_width_rejected(self):
        # 128-bit scalars have no verified ABI yet.
        fake = type("T", (PtxType,), {})("b128", 128)
        with pytest.raises(TypeError, match="not.*supported parameter width"):
            DeviceFunction(lambda x: None, (fake,), None)

    @pytest.mark.parametrize("t", [u8, s16, f16, bf16], ids=lambda t: t.name)
    def test_narrow_types_rejected(self, t):
        # Only 32/64-bit scalar ABIs are verified; 8/16-bit widths are
        # rejected up front rather than half-supported.
        with pytest.raises(TypeError, match="not.*supported parameter width"):
            DeviceFunction(lambda x: None, (t,), None)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


class TestValidation:
    def test_arg_count_mismatch_decorator(self):
        with pytest.raises(TypeError, match="arg type"):
            @device_function(args=(u32, u32), return_type=u32)
            def bad(x):
                return x

    def test_arg_count_mismatch_call(self):
        @device_function(args=(u32,), return_type=u32)
        def one(x):
            r = reg.scalar(u32)
            ptx.add(u32, r, x, 1)
            return r

        with pytest.raises(TypeError, match="takes 1 argument"):
            with trace_scope():
                one()

    def test_non_reg_argument(self):
        @device_function(args=(u32,), return_type=u32)
        def one(x):
            r = reg.scalar(u32)
            ptx.add(u32, r, x, 1)
            return r

        with pytest.raises(TypeError, match="must.*be a register"):
            with trace_scope():
                one(42)

    def test_width_mismatch(self):
        @device_function(args=(u32,), return_type=u32)
        def one(x):
            r = reg.scalar(u32)
            ptx.add(u32, r, x, 1)
            return r

        with pytest.raises(TypeError, match="64-bit register"):
            with trace_scope():
                wrong = reg.scalar(u64)
                one(wrong)

    def test_bad_return_value(self):
        @device_function(args=(u32,), return_type=u32)
        def bad(x):
            r = reg.scalar(u32)
            ptx.add(u32, r, x, 1)
            return 7

        with pytest.raises(TypeError, match="return_type=u32.*returned"):
            bad.function()

    def test_pred_param_rejected(self):
        from pyptx.types import pred

        with pytest.raises(TypeError, match="pred"):
            DeviceFunction(lambda p: None, (pred,), None)

    def test_keyword_only_params_rejected(self):
        with pytest.raises(TypeError, match="keyword-only"):
            @device_function(args=(u32,), return_type=None)
            def bad(x, *, flag=1):
                ptx.ret()

    def test_device_to_device_call(self):
        @device_function(args=(u32,), return_type=u32)
        def inner_fn(x):
            r = reg.scalar(u32)
            ptx.add(u32, r, x, 1)
            return r

        @device_function(args=(u32,), return_type=u32)
        def outer_fn(x):
            return inner_fn(x)

        func = outer_fn.function()
        opcodes = [s.opcode for s in func.body if isinstance(s, Instruction)]
        assert opcodes == ["ld", "st", "ret"]  # callseq is a Block, not an Instruction
        assert any(isinstance(s, Block) for s in func.body)


# ---------------------------------------------------------------------------
# P3 (external use): export
# ---------------------------------------------------------------------------


class TestExport:
    def test_export_writes_files(self, tmp_path):
        ptx_path = tmp_path / "build" / "add_one.ptx"
        header_path = tmp_path / "build" / "add_one.cuh"
        add_one.export(path=str(ptx_path), header=str(header_path), arch="sm_120")

        ptx_text = ptx_path.read_text()
        assert ptx_text.startswith(".version 8.7\n.target sm_120")
        assert ".visible .func (.param .b32 add_one_retval0) add_one(" in ptx_text

        header = header_path.read_text()
        assert '#pragma once' in header
        assert 'extern "C" __device__' in header
        assert "unsigned int add_one(unsigned int x);" in header

    def test_unsupported_cpp_type(self):
        # Every supported real type has a C++ mapping, so a fake 32-bit
        # type exercises the error path in cuda_declaration().
        fake = type("T", (PtxType,), {})("b32", 32)

        @device_function(args=(fake,), return_type=None)
        def weird(x):
            ptx.ret()

        with pytest.raises(TypeError, match=r"no C\+\+ scalar mapping"):
            weird.cuda_declaration()


# ---------------------------------------------------------------------------
# Toolchain-gated tests
# ---------------------------------------------------------------------------

_ptxas = shutil.which("ptxas")


@pytest.mark.skipif(_ptxas is None, reason="ptxas not in PATH")
class TestPtxas:
    def test_device_function_module_assembles(self, tmp_path):
        import subprocess

        path = tmp_path / "df.ptx"
        add_one.export(path=str(path), arch="sm_90")
        out = tmp_path / "df.cubin"
        result = subprocess.run(
            [_ptxas, "-arch=sm_90", "-o", str(out), str(path)],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr

    def test_kernel_module_with_calls_assembles(self, tmp_path):
        import subprocess

        text = emit(call_add_one.module())
        path = tmp_path / "k.ptx"
        path.write_text(text)
        out = tmp_path / "k.cubin"
        result = subprocess.run(
            [_ptxas, "-arch=sm_90", "-o", str(out), str(path)],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr

    def test_device_to_device_module_assembles(self, tmp_path):
        import subprocess

        path = tmp_path / "d2d.ptx"
        d2d_outer.export(path=str(path), arch="sm_90")
        out = tmp_path / "d2d.cubin"
        result = subprocess.run(
            [_ptxas, "-arch=sm_90", "-o", str(out), str(path)],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr

    @pytest.mark.parametrize(
        "df",
        [p4_add64, p4_neg64, p4_dmul, p4_fmul],
        ids=lambda df: df._name,
    )
    def test_broad_type_modules_assemble(self, df, tmp_path):
        import subprocess

        path = tmp_path / f"{df._name}.ptx"
        df.export(path=str(path), arch="sm_90")
        out = tmp_path / f"{df._name}.cubin"
        result = subprocess.run(
            [_ptxas, "-arch=sm_90", "-o", str(out), str(path)],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr

    @pytest.mark.parametrize(
        "k",
        [call_p4_add64, call_p4_neg64, call_p4_dmul, call_p4_fmul,
         call_add_two_void],
        ids=lambda k: k.__name__,
    )
    def test_broad_type_kernel_modules_assemble(self, k, tmp_path):
        import subprocess

        path = tmp_path / f"{k.__name__}.ptx"
        path.write_text(emit(k.module()))
        out = tmp_path / f"{k.__name__}.cubin"
        result = subprocess.run(
            [_ptxas, "-arch=sm_90", "-o", str(out), str(path)],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr


def _gpu_available() -> bool:
    """True when a CUDA driver context can be created (no third-party deps)."""
    try:
        libcuda = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return False
    try:
        if libcuda.cuInit(0) != 0:
            return False
        dev = ctypes.c_int()
        if libcuda.cuDeviceGet(ctypes.byref(dev), 0) != 0:
            return False
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _gpu_available(), reason="no CUDA device visible")
class TestDriverExecution:
    """Internal-call end-to-end: JIT the kernel module and launch it on the GPU.

    Uses only the CUDA driver API via ctypes — the same path pyptx's runtime
    uses (cuModuleLoadData), without jax/cuda-python dependencies.
    """

    def test_kernel_calling_device_function(self):
        libcuda = ctypes.CDLL("libcuda.so.1")
        assert libcuda.cuInit(0) == 0
        dev = ctypes.c_int()
        assert libcuda.cuDeviceGet(ctypes.byref(dev), 0) == 0
        ctx = ctypes.c_void_p()
        # cuCtxCreate_v4 misbehaves via ctypes on some drivers; the primary
        # context is what pyptx's runtime uses anyway.
        assert libcuda.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev) == 0
        assert libcuda.cuCtxSetCurrent(ctx) == 0

        text = emit(call_add_one.module())
        mod = ctypes.c_void_p()
        assert libcuda.cuModuleLoadData(ctypes.byref(mod), text.encode()) == 0, (
            "driver JIT rejected the module"
        )
        fn = ctypes.c_void_p()
        assert libcuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"call_add_one") == 0

        N = 256
        hmem = (ctypes.c_uint * N)()
        dmem = ctypes.c_void_p()
        assert libcuda.cuMemAlloc_v2(ctypes.byref(dmem), N * 4) == 0

        argptr = ctypes.c_void_p(dmem.value or 0)
        args = (ctypes.c_void_p * 1)(ctypes.cast(ctypes.byref(argptr), ctypes.c_void_p))
        assert libcuda.cuLaunchKernel(
            fn, 1, 1, 1, 256, 1, 1, 0, None, args, None
        ) == 0
        assert libcuda.cuCtxSynchronize() == 0
        assert libcuda.cuMemcpyDtoH_v2(ctypes.byref(hmem), dmem, N * 4) == 0

        mismatches = [i for i in range(N) if hmem[i] != (i + 2) & 0xFFFFFFFF]
        assert not mismatches, f"mismatched lanes: {mismatches[:5]}"

    def test_kernel_calling_device_function_chain(self):
        """Kernel -> outer -> inner: transitive internal calls on real HW."""
        libcuda = ctypes.CDLL("libcuda.so.1")
        assert libcuda.cuInit(0) == 0
        dev = ctypes.c_int()
        assert libcuda.cuDeviceGet(ctypes.byref(dev), 0) == 0
        ctx = ctypes.c_void_p()
        assert libcuda.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev) == 0
        assert libcuda.cuCtxSetCurrent(ctx) == 0

        text = emit(call_d2d_outer.module())
        mod = ctypes.c_void_p()
        assert libcuda.cuModuleLoadData(ctypes.byref(mod), text.encode()) == 0, (
            "driver JIT rejected the module"
        )
        fn = ctypes.c_void_p()
        assert libcuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"call_d2d_outer") == 0

        N = 256
        hmem = (ctypes.c_uint * N)()
        dmem = ctypes.c_void_p()
        assert libcuda.cuMemAlloc_v2(ctypes.byref(dmem), N * 4) == 0

        argptr = ctypes.c_void_p(dmem.value or 0)
        args = (ctypes.c_void_p * 1)(ctypes.cast(ctypes.byref(argptr), ctypes.c_void_p))
        assert libcuda.cuLaunchKernel(
            fn, 1, 1, 1, 256, 1, 1, 0, None, args, None
        ) == 0
        assert libcuda.cuCtxSynchronize() == 0
        assert libcuda.cuMemcpyDtoH_v2(ctypes.byref(hmem), dmem, N * 4) == 0

        # inner adds 1, outer adds 2: out[i] = i + 3.
        mismatches = [i for i in range(N) if hmem[i] != (i + 3) & 0xFFFFFFFF]
        assert not mismatches, f"mismatched lanes: {mismatches[:5]}"


def _launch_kernel_module(text: str, name: str, nbytes: int) -> bytes:
    """JIT ``text`` and launch kernel ``name`` with one pointer arg; return
    the output buffer contents (256 lanes launched, single block)."""
    libcuda = ctypes.CDLL("libcuda.so.1")
    assert libcuda.cuInit(0) == 0
    dev = ctypes.c_int()
    assert libcuda.cuDeviceGet(ctypes.byref(dev), 0) == 0
    ctx = ctypes.c_void_p()
    assert libcuda.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev) == 0
    assert libcuda.cuCtxSetCurrent(ctx) == 0

    mod = ctypes.c_void_p()
    assert libcuda.cuModuleLoadData(ctypes.byref(mod), text.encode()) == 0, (
        "driver JIT rejected the module"
    )
    fn = ctypes.c_void_p()
    assert libcuda.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode()) == 0

    dmem = ctypes.c_void_p()
    assert libcuda.cuMemAlloc_v2(ctypes.byref(dmem), nbytes) == 0
    argptr = ctypes.c_void_p(dmem.value or 0)
    args = (ctypes.c_void_p * 1)(ctypes.cast(ctypes.byref(argptr), ctypes.c_void_p))
    assert libcuda.cuLaunchKernel(fn, 1, 1, 1, 256, 1, 1, 0, None, args, None) == 0
    assert libcuda.cuCtxSynchronize() == 0
    buf = (ctypes.c_char * nbytes)()
    assert libcuda.cuMemcpyDtoH_v2(ctypes.byref(buf), dmem, nbytes) == 0
    return bytes(buf)


@pytest.mark.skipif(not _gpu_available(), reason="no CUDA device visible")
class TestBroadTypeExecution:
    """Runtime gates for the wider-scalar/void additions (compile + run)."""

    def test_u64_roundtrip(self):
        data = _launch_kernel_module(
            emit(call_p4_add64.module()), "call_p4_add64", 256 * 8
        )
        for i in range(256):
            (v,) = struct.unpack_from("<Q", data, i * 8)
            assert v == (i + 3) & 0xFFFFFFFFFFFFFFFF, f"lane {i}: {v}"

    def test_s64_roundtrip(self):
        data = _launch_kernel_module(
            emit(call_p4_neg64.module()), "call_p4_neg64", 256 * 8
        )
        for i in range(256):
            (v,) = struct.unpack_from("<q", data, i * 8)
            assert v == -i, f"lane {i}: {v}"

    def test_f64_roundtrip(self):
        data = _launch_kernel_module(
            emit(call_p4_dmul.module()), "call_p4_dmul", 256 * 8
        )
        for i in range(256):
            (v,) = struct.unpack_from("<d", data, i * 8)
            assert v == 2.0 * i, f"lane {i}: {v}"

    def test_f32_roundtrip(self):
        data = _launch_kernel_module(
            emit(call_p4_fmul.module()), "call_p4_fmul", 256 * 4
        )
        for i in range(256):
            (v,) = struct.unpack_from("<f", data, i * 4)
            assert v == 2.0 * i, f"lane {i}: {v}"

    def test_void_call_roundtrip(self):
        # The kernel stores tid *before* calling the void function, so a
        # correct result proves the callseq was emitted and didn't clobber.
        data = _launch_kernel_module(
            emit(call_add_two_void.module()), "call_add_two_void", 256 * 4
        )
        for i in range(256):
            (v,) = struct.unpack_from("<I", data, i * 4)
            assert v == i, f"lane {i}: {v}"
