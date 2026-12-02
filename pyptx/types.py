"""PTX scalar type descriptors.

The public API of this module is the set of singleton :class:`PtxType`
instances such as ``u32``, ``bf16``, ``f32``, and ``pred``.

These type objects are used throughout the DSL:

```python
from pyptx.types import bf16, f32, u32, pred

acc = reg.array(f32, 64)
sA = smem.alloc(bf16, (STAGES, BM, BK))
tid = reg.from_(ptx.special.tid.x(), u32)
p = reg.scalar(pred)
```

The type singletons are intentionally lightweight. They mostly serve as
an explicit bridge between Python code and PTX type spelling.
"""

from __future__ import annotations


class PtxType:
    """A PTX scalar type.

    Singleton instances (bf16, f32, etc.) are the public API.
    """

    __slots__ = ("name", "bits")

    def __init__(self, name: str, bits: int) -> None:
        self.name = name
        self.bits = bits

    @property
    def ptx(self) -> str:
        """PTX text form with leading dot: '.f32'."""
        return f".{self.name}"

    def __repr__(self) -> str:
        return self.name

    def __hash__(self) -> int:
        return hash(self.name)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, PtxType):
            return self.name == other.name
        return NotImplemented


# -- Bit types ---------------------------------------------------------------
b8 = PtxType("b8", 8)
b16 = PtxType("b16", 16)
b32 = PtxType("b32", 32)
b64 = PtxType("b64", 64)
b128 = PtxType("b128", 128)

# -- Unsigned integers -------------------------------------------------------
u8 = PtxType("u8", 8)
u16 = PtxType("u16", 16)
u32 = PtxType("u32", 32)
u64 = PtxType("u64", 64)

# -- Signed integers ---------------------------------------------------------
s8 = PtxType("s8", 8)
s16 = PtxType("s16", 16)
s32 = PtxType("s32", 32)
s64 = PtxType("s64", 64)

# -- Floating point ----------------------------------------------------------
f16 = PtxType("f16", 16)
f16x2 = PtxType("f16x2", 32)
bf16 = PtxType("bf16", 16)
bf16x2 = PtxType("bf16x2", 32)
tf32 = PtxType("tf32", 32)
f32 = PtxType("f32", 32)
f64 = PtxType("f64", 64)

# -- Alternate FP formats (Hopper/Blackwell) ---------------------------------
e4m3 = PtxType("e4m3", 8)
e5m2 = PtxType("e5m2", 8)

# -- Predicate --------------------------------------------------------------
pred = PtxType("pred", 1)


class Ptr:
    """A pointer type for device-function signatures.

    ``Ptr(u32)`` means ``unsigned int*`` in the generated C++ header. In
    PTX the value is a 64-bit generic address: NVCC passes device-function
    pointer params as plain ``.param .b64`` slots, with no ``.ptr`` or
    address-space qualifier (verified against NVCC 13.3 / sm_120).
    """

    __slots__ = ("pointee",)

    bits = 64

    def __init__(self, pointee: PtxType) -> None:
        self.pointee = pointee

    @property
    def name(self) -> str:
        return f"{self.pointee.name}.ptr"

    def __repr__(self) -> str:
        return f"Ptr({self.pointee.name})"

    def __hash__(self) -> int:
        return hash(("ptr", self.pointee.name))

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Ptr):
            return self.pointee.name == other.pointee.name
        return NotImplemented


def _align_up(value: int, alignment: int) -> int:
    remainder = value % alignment
    return value if remainder == 0 else value + alignment - remainder


class Struct:
    """An aggregate (C struct) passed by value in device-function signatures.

    ``Struct("upair", (("lo", u32), ("hi", u32)))`` occupies a single
    ``.param .align A .b8 name[size]`` slot; fields are read and written
    piecewise at C-layout offsets with their typed access width (verified
    against NVCC 13.3 / sm_120). In the generated C++ header it is a
    struct of the same layout.

    Fields are ``(name, type)`` pairs where type is a scalar :class:`PtxType`
    or a :class:`Ptr`. Nested structs and ``pred`` fields are not supported.
    """

    __slots__ = ("name", "fields")

    def __init__(self, name: str, fields: tuple[tuple[str, PtxType | Ptr], ...]) -> None:
        self.name = name
        self.fields = tuple(fields)
        if not self.fields:
            raise ValueError(f"pyptx: Struct {name!r} needs at least one field")
        field_names = [field_name for field_name, _ in self.fields]
        if len(set(field_names)) != len(field_names):
            raise ValueError(f"pyptx: duplicate field names in Struct {name!r}")
        for _, ftype in self.fields:
            if isinstance(ftype, PtxType) and ftype.name == "pred":
                raise TypeError(
                    f"pyptx: Struct {name!r} field types cannot be pred; "
                    f"predicates cannot ride a byte-array param slot"
                )
            if not isinstance(ftype, (PtxType, Ptr)):
                raise TypeError(
                    f"pyptx: Struct {name!r} field types must be scalar "
                    f"PtxTypes or Ptr, got {ftype!r}"
                )

    @property
    def layout(self) -> tuple[tuple[int, int], ...]:
        """``(byte_offset, bit_width)`` per field, following C layout rules."""
        result: list[tuple[int, int]] = []
        offset = 0
        for _, ftype in self.fields:
            field_align = ftype.bits // 8
            offset = _align_up(offset, field_align)
            result.append((offset, ftype.bits))
            offset += field_align
        return tuple(result)

    @property
    def align(self) -> int:
        """Struct alignment in bytes: the largest field alignment."""
        return max(ftype.bits // 8 for _, ftype in self.fields)

    @property
    def size(self) -> int:
        """Struct size in bytes: the aligned end of the last field."""
        last_offset, last_bits = self.layout[-1]
        return _align_up(last_offset + last_bits // 8, self.align)

    def __repr__(self) -> str:
        fields = ", ".join(f"{field_name}: {ftype.name}" for field_name, ftype in self.fields)
        return f"Struct({self.name!r}, {{{fields}}})"

    def __hash__(self) -> int:
        return hash((self.name, tuple((n, t.name) for n, t in self.fields)))

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Struct):
            return self.name == other.name and self.fields == other.fields
        return NotImplemented

# -- Lookup by name ----------------------------------------------------------
_BY_NAME: dict[str, PtxType] = {t.name: t for t in [
    b8, b16, b32, b64, b128,
    u8, u16, u32, u64,
    s8, s16, s32, s64,
    f16, f16x2, bf16, bf16x2, tf32, f32, f64,
    e4m3, e5m2,
    pred,
]}


def from_name(name: str) -> PtxType:
    """Look up a PtxType by name (with or without leading dot)."""
    raw = name.lstrip(".")
    t = _BY_NAME.get(raw)
    if t is None:
        raise ValueError(f"Unknown PTX type: {name!r}")
    return t
