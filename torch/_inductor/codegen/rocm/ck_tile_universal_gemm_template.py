# mypy: allow-untyped-defs, disable-error-code="attr-defined, valid-type"
import functools
import hashlib
import logging
import os
import random
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any, NamedTuple

import torch
from torch._inductor import config
from torch._inductor.codegen.rocm import ck_tile_selection
from torch._inductor.codegen.rocm.ck_tile_template import CKTileTemplate
from torch._inductor.codegen.rocm.compile_command import _rocm_header_search_dirs
from torch._inductor.codegen.rocm.rocm_kernel import ROCmTemplateKernel
from torch._inductor.codegen.rocm.rocm_template import ArgInfo
from torch._inductor.ir import Buffer, Layout
from torch.utils._ordered_set import OrderedSet

from ...utils import IndentedBuffer, rocm_gfx_arch


log = logging.getLogger(__name__)

# Dtypes for which universal GEMM instances are generated. Every entry must have
# a ck_dtype_to_size entry and a _CK_DTYPE_ALIASES entry on CKTileTemplate.
GEMM_DTYPES = (
    CKTileTemplate._TORCH_DTYPE_TO_CK[torch.float16],
    CKTileTemplate._TORCH_DTYPE_TO_CK[torch.bfloat16],
)

_CK_TILE_GEMM_HEADER_DIR = "ck_tile/ops/gemm"
_CK_TILE_PIPELINE_PROBLEM_HEADER = "ck_tile/ops/gemm/pipeline/gemm_pipeline_problem.hpp"
# Relative to _CK_TILE_GEMM_HEADER_DIR.
_CK_TILE_UNIVERSAL_GEMM_KERNEL_HEADER = "kernel/universal_gemm_kernel.hpp"
_STRUCT_ANCHOR = "struct UniversalGemmPipelineProblem"
_SCHEDULER_PARAM = "GemmPipelineScheduler Scheduler_"
_UNKNOWN = "unknown"


def _header_has_v2_universal_gemm_pipeline(header_text: str) -> bool | None:
    pos = header_text.find(_STRUCT_ANCHOR)
    if pos < 0:
        return None

    # ck_tile writes the template parameter list above the struct name.
    template_start = header_text.rfind("template", 0, pos)
    if template_start < 0:
        return None

    template_block = header_text[template_start:pos]
    sched_pos = template_block.rfind(_SCHEDULER_PARAM)
    if sched_pos < 0:
        return None

    after_scheduler = template_block[sched_pos:]
    elemwise_pos = after_scheduler.find("AElementWise_")
    hotloop_pos = after_scheduler.find("HasHotLoop_")
    if elemwise_pos >= 0 and (hotloop_pos < 0 or elemwise_pos < hotloop_pos):
        return True
    if hotloop_pos >= 0 and (elemwise_pos < 0 or hotloop_pos < elemwise_pos):
        return False
    return None


def _find_ck_tile_path(
    rocm_home: str | None, ck_dir: str | None, relative_path: str
) -> str | None:
    """Resolve a path under ck_tile the way the compiler resolves an include."""
    for include_dir in _rocm_header_search_dirs(rocm_home, ck_dir):
        path = os.path.join(include_dir, relative_path)
        if os.path.exists(path):
            return path
    return None


def _find_ck_tile_header(rocm_home: str | None, ck_dir: str | None) -> str | None:
    return _find_ck_tile_path(rocm_home, ck_dir, _CK_TILE_PIPELINE_PROBLEM_HEADER)


@functools.cache
def _ck_tile_gemm_header_fingerprint(rocm_home: str | None, ck_dir: str | None) -> str:
    """Digest of the installed ck_tile GEMM headers, or "unknown".

    The generated source includes these headers by path, so neither the source
    nor the compile command changes when their contents do, and a shared object
    built from the previous headers stays in the cache after the CK package is
    upgraded in place. Digests the sorted (relative path, size) listing of the
    GEMM op tree plus the bytes of the universal GEMM kernel header, which is
    the header whose host-side checks decide whether an instance can run.
    """
    gemm_dir = _find_ck_tile_path(rocm_home, ck_dir, _CK_TILE_GEMM_HEADER_DIR)
    if gemm_dir is None:
        return _UNKNOWN
    digest = hashlib.sha256()
    try:
        listing = sorted(
            (os.path.relpath(path, gemm_dir), os.path.getsize(path))
            for path in (
                os.path.join(dirpath, filename)
                for dirpath, _, filenames in os.walk(gemm_dir)
                for filename in filenames
            )
        )
        for relative_path, size in listing:
            digest.update(f"{relative_path}:{size}\n".encode())
        kernel_header = os.path.join(gemm_dir, _CK_TILE_UNIVERSAL_GEMM_KERNEL_HEADER)
        if os.path.exists(kernel_header):
            with open(kernel_header, "rb") as f:
                digest.update(f.read())
    except OSError as e:
        log.warning("Could not fingerprint the ck_tile GEMM headers (%s)", e)
        return _UNKNOWN
    # Half a sha256 is far more than this needs and keeps the comment readable.
    return digest.hexdigest()[:32]


# ck_tile::core::arch::amdgcn_target_id of the targets with a matrix core.
_CK_TILE_TARGET_IDS = {
    "gfx908": 0x0908,
    "gfx90a": 0x090A,
    "gfx942": 0x0942,
    "gfx950": 0x0950,
    "gfx1250": 0x1250,
}


def _resolved_target_arch() -> str:
    """The GPU target the generated source is compiled for, or "unknown".

    With an empty `config.rocm.arch` the compile command carries
    `--offload-arch=native`, which names a different target on every host, so
    resolve it here. Feature suffixes are stripped, as everywhere else Inductor
    compares ROCm targets.
    """
    if config.rocm.arch:
        return ",".join(config.rocm.arch)
    return rocm_gfx_arch() or _UNKNOWN


@functools.cache
def _ck_tile_universal_gemm_v2_api(rocm_home: str | None, ck_dir: str | None) -> bool:
    # ck_tile headers come from the compiler's include path at kernel compile
    # time, not from torch.version.hip, which is frozen when PyTorch is built.
    # Probe the header the compiler will pick, and say so loudly when we cannot:
    # the version fallback below is the very signal we are trying to avoid.
    if torch.version.hip is None:
        return False

    try:
        header_path = _find_ck_tile_header(rocm_home, ck_dir)
        if header_path is None:
            reason = f"{_CK_TILE_PIPELINE_PROBLEM_HEADER} is not on the include path"
        else:
            with open(header_path) as header_file:
                header_v2 = _header_has_v2_universal_gemm_pipeline(header_file.read())
            if header_v2 is not None:
                return header_v2
            reason = f"the template clause in {header_path} was not recognized"
    except OSError as e:
        reason = str(e)

    # torch.version.hip is the HIP version, conventionally aligned with ROCm.
    try:
        rocm_version = tuple(int(v) for v in torch.version.hip.split(".")[:2])
    except ValueError:
        log.warning(
            "Could not probe the CK-Tile universal GEMM API (%s) and "
            "torch.version.hip=%s is unparsable; assuming the legacy API",
            reason,
            torch.version.hip,
        )
        return False

    log.warning(
        "Could not probe the CK-Tile universal GEMM API (%s); falling back to "
        "torch.version.hip=%s, which reflects the ROCm PyTorch was built against "
        "rather than the headers these kernels compile against",
        reason,
        torch.version.hip,
    )
    return rocm_version >= (7, 14)


def is_static_int(number):
    import sympy

    return isinstance(number, (int, sympy.Integer))


def torch_layout_to_ck_layout(torch_layout):
    if torch_layout.stride[-1] == 1:
        return "Row"
    elif torch_layout.stride[-2] == 1:
        return "Col"
    else:
        return None


@dataclass
class CKTileGemmOperation:
    layout_a: str
    layout_b: str
    layout_c: str

    datatype_a: str
    datatype_b: str
    datatype_c: str

    tile_m: int
    tile_n: int
    tile_k: int

    warp_m: int
    warp_n: int
    warp_k: int

    warp_tile_m: int
    warp_tile_n: int
    warp_tile_k: int

    m_is_padded: str
    n_is_padded: str
    k_is_padded: str

    pipeline: str
    scheduler: str
    epilogue: str

    def layout_repr(self):
        return f"{self.layout_a[0]}{self.layout_b[0]}{self.layout_c[0]}"

    def dtype_repr(self):
        return f"{self.datatype_a}{self.datatype_b}{self.datatype_c}"

    def tile_sizes(self):
        return "_".join(
            [
                f"{self.tile_m}{self.tile_n}{self.tile_k}",
                f"{self.warp_m}{self.warp_n}{self.warp_k}",
                f"{self.warp_tile_m}{self.warp_tile_n}{self.warp_tile_k}",
            ]
        )

    def name(self):
        return "ck_tile_gemm_universal_" + "_".join(
            [
                f"{self.layout_repr()}",
                f"{self.dtype_repr()}",
                f"{self.tile_sizes()}",
                f"{self.pipeline}",
                f"{self.scheduler}",
                f"{self.epilogue}",
            ]
        )

    def dict_items(self):
        return asdict(self).items()


@dataclass(frozen=True)
class CKTileGemmProblem:
    """The GEMM an instance has to serve, as plain data.

    Everything the validity rules read, so that they are pure functions of
    (instance, kBatch, problem). A dimension is an integer or a symbolic
    expression; a datatype or a layout is None when the operand has no ck_tile
    equivalent, which no instance matches.
    """

    M: Any
    N: Any
    K: Any

    datatype_a: str | None
    datatype_b: str | None
    datatype_c: str | None

    layout_a: str | None
    layout_b: str | None
    layout_c: str | None

    # Whether the ck_tile headers these kernels compile against expose the v2
    # universal GEMM API.
    v2_api: bool


class CKTileValidity(NamedTuple):
    valid: bool
    # Empty when valid, otherwise "<rule id>: <why not>".
    reason: str


def _divides(divisor: int, dim_size) -> bool:
    """Whether `divisor` divides `dim_size`, skipping a symbolic dimension."""
    return not is_static_int(dim_size) or dim_size % divisor == 0


def _max_alignment(contiguous_elements_per_tile, elements_per_thread, ck_dtype):
    for vector_load_bytes in (16, 8, 4, 2, 1):
        alignment = vector_load_bytes // CKTileTemplate.ck_dtype_to_size[ck_dtype]
        if (
            alignment > 0
            and contiguous_elements_per_tile % alignment == 0
            and elements_per_thread % alignment == 0
        ):
            return alignment
    raise AssertionError(f"No vector load width fits {ck_dtype}")


def _threads_per_warp(op: "CKTileGemmOperation") -> int:
    """Wave size the instance is compiled for.

    gfx1250 executes wave32 and is the only target given 16x16 warp tiles;
    the gfx9 instances are wave64.
    """
    if (op.warp_tile_m, op.warp_tile_n) == (16, 16):
        return 32
    return CKTileTemplate.gfx9_threads_per_warp


def _vector_sizes_ab(op: "CKTileGemmOperation") -> tuple[int, int]:
    """Widest A and B global load of the instance, in tensor elements."""
    threads_per_block = op.warp_m * op.warp_n * op.warp_k * _threads_per_warp(op)
    return (
        _max_alignment(
            op.tile_k if op.layout_a == "Row" else op.tile_m,
            op.tile_m * op.tile_k / threads_per_block,
            op.datatype_a,
        ),
        _max_alignment(
            op.tile_n if op.layout_b == "Row" else op.tile_k,
            op.tile_n * op.tile_k / threads_per_block,
            op.datatype_b,
        ),
    )


def _vector_size_c(op: "CKTileGemmOperation") -> int:
    """How many elements the epilogue stores at once, GetVectorSizeC().

    The `default` epilogue writes C one tensor element at a time; the
    `cshuffle` epilogue is instantiated without a fixed vector size, so it
    writes 16 bytes at a time.
    """
    if op.epilogue == "CShuffle":
        return 16 // CKTileTemplate.ck_dtype_to_size[op.datatype_c]
    return 1


# Validity rules. Each mirrors a `return false` of the host-side check
# ck_tile::UniversalGemmKernel::IsSupportedArgument, so that the instances we
# offer to autotuning and the instances ck_tile accepts cannot drift apart
# check by check. Line numbers in the docstrings are
# ck_tile/ops/gemm/kernel/universal_gemm_kernel.hpp at the ck_tile commit these
# were read from, e2daf442864cfcbdedcaf891ebdaf5051ef481d0. The rule ids name
# the rules in the tests.
_ValidityRule = Callable[["CKTileGemmOperation", int, "CKTileGemmProblem"], str | None]


def _rule_v1_dtypes_and_layouts(op, k_batch, problem):
    """V1: the instance is built for these operand datatypes and layouts.

    Not a check of IsSupportedArgument: it is the kernel's signature.
    """
    for field in (
        "datatype_a",
        "datatype_b",
        "datatype_c",
        "layout_a",
        "layout_b",
        "layout_c",
    ):
        expected = getattr(problem, field)
        if getattr(op, field) != expected:
            return f"{field} is not {expected}"
    return None


def _rule_v2_cshuffle_needs_v2_api(op, k_batch, problem):
    """V2: the CShuffle epilogue needs the v2 universal GEMM API.

    Pre-v2 CShuffleEpilogueProblem takes a memory_operation_enum argument with
    no default, which we don't emit, so those instances don't compile. ck_tile
    dropped it one release after it simplified UniversalGemmPipelineProblem, so
    a snapshot taken between the two is misclassified as supported here; both
    shipped ROCm releases are on one side or the other.
    """
    if op.epilogue == "CShuffle" and not problem.v2_api:
        return "the CShuffle epilogue needs the v2 universal GEMM API"
    return None


def _rule_v3_block_tile_divisible(op, k_batch, problem):
    """V3: the block tile is a multiple of warps x warp tile in each dimension.

    Not evaluated: it reads the instance alone, and every instance ops()
    enumerates passes it.
    """
    if op.tile_m % (op.warp_m * op.warp_tile_m) != 0:
        return f"tile_m={op.tile_m} is not a multiple of the M warp tiles"
    if op.tile_n % (op.warp_n * op.warp_tile_n) != 0:
        return f"tile_n={op.tile_n} is not a multiple of the N warp tiles"
    if op.tile_k % (op.warp_k * op.warp_tile_k) != 0:
        return f"tile_k={op.tile_k} is not a multiple of the K warp tiles"
    return None


def _rule_v4_lds_budget(op, k_batch, problem):
    """V4: the A and B stages of one block tile fit in LDS.

    Not evaluated: the budget below is a 64 KB assumption (32 KB for the
    double-buffered CompV4 pipeline) rather than a number ck_tile reports, and
    every instance ops() enumerates passes it either way.
    """
    budget = 2**15 if op.pipeline == "CompV4" else 2**16
    staged_bytes = (
        CKTileTemplate.ck_dtype_to_size[op.datatype_a] * op.tile_m * op.tile_k
        + CKTileTemplate.ck_dtype_to_size[op.datatype_b] * op.tile_n * op.tile_k
    )
    if staged_bytes > budget:
        return f"{staged_bytes} staged bytes exceed the {budget} byte budget"
    return None


def _rule_v5_vector_alignment(op, k_batch, problem):
    """V5: every contiguous dimension is a multiple of its vector load size.

    universal_gemm_kernel.hpp:498 and :518 (A), :545 and :567 (B), :638 and
    :658 (C). Independent of the pad flags: padding changes the tile loop, not
    the width of a global access.
    """
    vector_size_a, vector_size_b = _vector_sizes_ab(op)
    if op.layout_a == "Row":
        if not _divides(vector_size_a, problem.K):
            return f"K={problem.K} is not a multiple of A load {vector_size_a}"
    elif not _divides(vector_size_a, problem.M):
        return f"M={problem.M} is not a multiple of A load {vector_size_a}"

    if op.layout_b == "Row":
        if not _divides(vector_size_b, problem.N):
            return f"N={problem.N} is not a multiple of B load {vector_size_b}"
    elif not _divides(vector_size_b, problem.K):
        return f"K={problem.K} is not a multiple of B load {vector_size_b}"

    vector_size_c = _vector_size_c(op)
    if op.layout_c == "Row":
        if not _divides(vector_size_c, problem.N):
            return f"N={problem.N} is not a multiple of C store {vector_size_c}"
    elif not _divides(vector_size_c, problem.M):
        return f"M={problem.M} is not a multiple of C store {vector_size_c}"
    return None


def _rule_v6_n_pad(op, k_batch, problem):
    """V6: an N that is not a multiple of tile_n needs the N pad flag.

    universal_gemm_kernel.hpp:536 (row-major B) and :629 (row-major C).
    """
    if op.layout_b != "Row" and op.layout_c != "Row":
        return None
    if op.n_is_padded == "true":
        return None
    if not _divides(op.tile_n, problem.N):
        return (
            f"N={problem.N} is not a multiple of tile_n={op.tile_n} "
            "and the N pad flag is off"
        )
    return None


def _rule_v7_k_pad(op, k_batch, problem):
    """V7: a K that is not a multiple of tile_k x kBatch needs the K pad flag.

    universal_gemm_kernel.hpp:487 (row-major A) and :556 (column-major B). The
    epilogue does not enter it: both are checks on the A and B side.
    """
    if op.layout_a != "Row" and op.layout_b != "Col":
        return None
    if op.k_is_padded == "true":
        return None
    if not _divides(op.tile_k * k_batch, problem.K):
        return (
            f"K={problem.K} is not a multiple of tile_k x kBatch = "
            f"{op.tile_k} x {k_batch} and the K pad flag is off"
        )
    return None


def _rule_v8_split_k_store(op, k_batch, problem):
    """V8: kBatch > 1 needs an epilogue that can accumulate partial sums.

    universal_gemm_kernel.hpp:457-468: a 16-bit output written by an odd number
    of elements at a time has no atomic store path, so k_batch has to be 1. The
    `default` epilogue writes one element at a time.
    """
    if k_batch == 1:
        return None
    if _vector_size_c(op) % 2 != 0 and op.datatype_c in GEMM_DTYPES:
        return f"kBatch={k_batch} needs a split-K capable epilogue"
    return None


def _k_batch_domain(k_batch: int) -> str | None:
    """V9's lower bound, which is ck_tile's domain rather than a check.

    is_valid applies it before any rule because universal_gemm_kernel.hpp:487
    divides by tile_k x kBatch.
    """
    if k_batch < 1:
        return f"kBatch={k_batch} is below 1"
    return None


def _rule_v9_k_batch_bound(op, k_batch, problem):
    """V9: 1 <= kBatch <= ceil(K / warp_tile_k).

    universal_gemm_kernel.hpp:470-478.
    """
    domain = _k_batch_domain(k_batch)
    if domain is not None:
        return domain
    if not is_static_int(problem.K):
        return None
    bound = -(-problem.K // op.warp_tile_k)
    if k_batch > bound:
        return f"kBatch={k_batch} is above ceil(K / warp_tile_k)={bound}"
    return None


def _rule_v10_m_pad(op, k_batch, problem):
    """V10: an M that is not a multiple of tile_m needs the M pad flag.

    universal_gemm_kernel.hpp:509 (column-major A) and :649 (column-major C).
    ck_tile reads the M pad flag nowhere else on the host side, which is why a
    row-major A and C need no M rule.
    """
    if op.layout_a != "Col" and op.layout_c != "Col":
        return None
    if op.m_is_padded == "true":
        return None
    if not _divides(op.tile_m, problem.M):
        return (
            f"M={problem.M} is not a multiple of tile_m={op.tile_m} "
            "and the M pad flag is off"
        )
    return None


# In evaluation order: a rule may rely on the rules above it, so V1 comes first
# and V5 may index ck_dtype_to_size.
_VALIDITY_RULES: dict[str, _ValidityRule] = {
    "V1": _rule_v1_dtypes_and_layouts,
    "V2": _rule_v2_cshuffle_needs_v2_api,
    "V3": _rule_v3_block_tile_divisible,
    "V4": _rule_v4_lds_budget,
    "V5": _rule_v5_vector_alignment,
    "V6": _rule_v6_n_pad,
    "V7": _rule_v7_k_pad,
    "V8": _rule_v8_split_k_store,
    "V9": _rule_v9_k_batch_bound,
    "V10": _rule_v10_m_pad,
}

# Rules that are listed to keep one rule set but are not evaluated; see their
# docstrings. They become live when an instance needs them.
_UNWIRED_VALIDITY_RULES = ("V3", "V4")

# kBatch is a kernel argument, so one compiled instance serves every value.
_K_BATCH_CHOICES = (1, 2, 4, 8, 16, 32)


def is_valid(
    op: "CKTileGemmOperation", k_batch: int, problem: CKTileGemmProblem
) -> CKTileValidity:
    """Whether ck_tile can run `op` at `k_batch` for `problem`.

    A rule that reads a dimension the GEMM node does not know statically is
    skipped, which is what the per-check `is_static_int` guards did and what
    keeps dynamic shapes unaffected: the instance is picked once, for every
    size the symbol will take.
    """
    domain = _k_batch_domain(k_batch)
    if domain is not None:
        return CKTileValidity(False, f"V9: {domain}")
    for rule_id, rule in _VALIDITY_RULES.items():
        if rule_id in _UNWIRED_VALIDITY_RULES:
            continue
        reason = rule(op, k_batch, problem)
        if reason is not None:
            return CKTileValidity(False, f"{rule_id}: {reason}")
    return CKTileValidity(True, "")


# Block tiles offered to autotune, per architecture.
#
# gfx9 keeps the tiles this template has always emitted.
_GFX9_BLOCK_TILES = ((256, 256, 32), (256, 256, 64))
_GFX9_COMPV4_BLOCK_TILES = ((256, 256, 32),)

# These come from an internal bf16 autotuning sweep.
# The set is weighted towards `Mem`, which leads `CompV3` on most shapes and by
# the wider margins.
_GFX1250_BLOCK_TILES = (
    (256, 256, 64),
    (128, 128, 64),
    (128, 128, 128),
    (64, 64, 256),
)
# CompV4 asserts DoubleSmemBuffer and returns 2 * Policy::GetSmemSize(), so it
# takes a single tile at half the staging footprint.
_GFX1250_COMPV4_BLOCK_TILES = ((128, 128, 64),)


@functools.cache
def ops(
    warp_tile=(32, 32, 16),
    block_tiles=_GFX9_BLOCK_TILES,
    compv4_block_tiles=_GFX9_COMPV4_BLOCK_TILES,
):
    """
    Generate the supported instance dataclasses.

    ``warp_tile`` is the (M, N, K) warp-tile shape emitted for every instance.
    gfx9 (MFMA) uses (32, 32, 16); gfx1250 (WMMA, wave32) uses (16, 16, 32).
    The K value is kept as a concrete int here for instance naming/dedup and the
    (unused) warp-tile divisibility check; ``emit_ck_instance`` renders the K as
    ``ck_tile::get_k_warp_tile<T, 16>()`` on gfx1250 so CK remains the device-side
    source of truth.

    ``block_tiles`` and ``compv4_block_tiles`` are the (M, N, K) block tiles to
    emit; CompV4 takes its own set because it double-buffers LDS. Both default to
    the gfx9 sets, so callers that do not pass them get the historical instances.
    All arguments must stay hashable -- this function is ``functools.cache``d.
    """
    import itertools

    gemm_dtypes = [(d,) * 3 for d in GEMM_DTYPES]
    (wt_m, wt_n, wt_k) = warp_tile

    compute_v3_instances = [
        CKTileGemmOperation(
            layout_a=layout_a,
            layout_b=layout_b,
            layout_c=layout_c,
            datatype_a=datatype_a,
            datatype_b=datatype_b,
            datatype_c=datatype_c,
            tile_m=tile_m,
            tile_n=tile_n,
            tile_k=tile_k,
            warp_m=warp_m,
            warp_n=warp_n,
            warp_k=warp_k,
            warp_tile_m=warp_tile_m,
            warp_tile_n=warp_tile_n,
            warp_tile_k=warp_tile_k,
            m_is_padded=m_is_padded,
            n_is_padded=n_is_padded,
            k_is_padded=k_is_padded,
            pipeline="CompV3",
            scheduler="Intrawave",
            epilogue=epilogue,
        )
        for (layout_a, layout_b, layout_c) in [
            ("Row", "Row", "Row"),
            ("Row", "Col", "Row"),
        ]
        for (datatype_a, datatype_b, datatype_c) in gemm_dtypes
        for (tile_m, tile_n, tile_k) in block_tiles
        for (warp_m, warp_n, warp_k) in [(2, 2, 1)]
        for (warp_tile_m, warp_tile_n, warp_tile_k) in [(wt_m, wt_n, wt_k)]
        for m_is_padded in ["true", "false"]
        for n_is_padded in ["true", "false"]
        for k_is_padded in ["true", "false"]
        for epilogue in ["Default", "CShuffle"]
    ]

    compute_v4_instances = [
        CKTileGemmOperation(
            layout_a=layout_a,
            layout_b=layout_b,
            layout_c=layout_c,
            datatype_a=datatype_a,
            datatype_b=datatype_b,
            datatype_c=datatype_c,
            tile_m=tile_m,
            tile_n=tile_n,
            tile_k=tile_k,
            warp_m=warp_m,
            warp_n=warp_n,
            warp_k=warp_k,
            warp_tile_m=warp_tile_m,
            warp_tile_n=warp_tile_n,
            warp_tile_k=warp_tile_k,
            m_is_padded=m_is_padded,
            n_is_padded=n_is_padded,
            k_is_padded=k_is_padded,
            pipeline="CompV4",
            scheduler="Intrawave",
            epilogue=epilogue,
        )
        for (layout_a, layout_b, layout_c) in [
            ("Row", "Row", "Row"),
            ("Row", "Col", "Row"),
        ]
        for (datatype_a, datatype_b, datatype_c) in gemm_dtypes
        # half the tile size since it has double buffering
        for (tile_m, tile_n, tile_k) in compv4_block_tiles
        for (warp_m, warp_n, warp_k) in [(2, 2, 1)]
        for (warp_tile_m, warp_tile_n, warp_tile_k) in [(wt_m, wt_n, wt_k)]
        for m_is_padded in ["true", "false"]
        for n_is_padded in ["true", "false"]
        for k_is_padded in ["true", "false"]
        for epilogue in ["Default", "CShuffle"]
    ]

    mem_instances = [
        CKTileGemmOperation(
            layout_a=layout_a,
            layout_b=layout_b,
            layout_c=layout_c,
            datatype_a=datatype_a,
            datatype_b=datatype_b,
            datatype_c=datatype_c,
            tile_m=tile_m,
            tile_n=tile_n,
            tile_k=tile_k,
            warp_m=warp_m,
            warp_n=warp_n,
            warp_k=warp_k,
            warp_tile_m=warp_tile_m,
            warp_tile_n=warp_tile_n,
            warp_tile_k=warp_tile_k,
            m_is_padded=m_is_padded,
            n_is_padded=n_is_padded,
            k_is_padded=k_is_padded,
            pipeline="Mem",
            scheduler=scheduler,
            epilogue=epilogue,
        )
        for (layout_a, layout_b, layout_c) in [
            ("Row", "Row", "Row"),
            ("Row", "Col", "Row"),
        ]
        for (datatype_a, datatype_b, datatype_c) in gemm_dtypes
        for (tile_m, tile_n, tile_k) in block_tiles
        for (warp_m, warp_n, warp_k) in [(2, 2, 1)]
        for (warp_tile_m, warp_tile_n, warp_tile_k) in [(wt_m, wt_n, wt_k)]
        for m_is_padded in ["true", "false"]
        for n_is_padded in ["true", "false"]
        for k_is_padded in ["true", "false"]
        for scheduler in ["Intrawave", "Interwave"]
        for epilogue in ["Default", "CShuffle"]
    ]

    return list(
        itertools.chain(compute_v3_instances, compute_v4_instances, mem_instances)
    )


class CKTileGemmTemplate(CKTileTemplate):
    """
    This class is used for rendering CK-Tile Universal GEMM kernels
    """

    gemm_kernel_launch = r"""
        const auto BiasTerms = std::array<const void*, 0> ();
        const auto BiasStrides = std::array<int32_t, 0> ();

        auto kargs = ck_tile::UniversalGemmKernelArgs<> {
           {X},
           {W},
           BiasTerms,
           Y,
           M,
           N,
           K,
           {LDA},
           {LDB},
           BiasStrides,
           LDC,
           kBatch
        };

        // The workspace size query is the only call the untimed paths make
        // before the first inference, so it is where an instance ck_tile
        // cannot run has to be reported. Run the host-side check first and
        // answer the query with a nonzero return code when it fails; the
        // caller turns that into an error at compile time.
        const bool workspace_size_query = workspace_size != nullptr;
        bool is_supported = false;

        {% if use_v2_api %}
        using Kernel = {{instance_namespace}}::Kernel;

        is_supported = Kernel::IsSupportedArgument(kargs);
        if (is_supported && !workspace_size_query) {
            auto stream_config = ck_tile::stream_config{stream};
            auto grid_size = Kernel::GridSize(M, N, kBatch);
            auto block_size = Kernel::BlockSize();
            constexpr auto lds_bytes = 0;
            constexpr auto kBlockPerCU = 1;
            auto gemm = ck_tile::make_kernel<kBlockPerCU>(Kernel{}, grid_size, block_size, lds_bytes, kargs);
            ck_tile::launch_kernel(stream_config, gemm);
        }
        {% else %}
        using {{instance_namespace}}::BaseGemmPipeline;
        using {{instance_namespace}}::TilePartitioner;

        constexpr auto TileK = {{instance_namespace}}::TileK;

        const ck_tile::index_t k_grain     = kBatch * TileK;
        const ck_tile::index_t K_split     = (K + k_grain - 1) / k_grain * TileK;
        const ck_tile::index_t num_loop    = TilePartitioner::GetLoopNum(K_split);
        const bool has_hot_loop            = BaseGemmPipeline::BlockHasHotloop(num_loop);
        const ck_tile::TailNumber tail_num = BaseGemmPipeline::GetBlockLoopTailNum(num_loop);

        // The tail handler is what resolves the kernel type, so the check runs
        // inside it even when all the caller asked for is the workspace size.
        const auto Run = [&](const auto has_hot_loop_, const auto tail_number_) {
            constexpr bool has_hot_loop_v = has_hot_loop_.value;
            constexpr auto tail_number_v = tail_number_.value;

            using Kernel = {{instance_namespace}}::Kernel<has_hot_loop_v, tail_number_v>;

            is_supported = Kernel::IsSupportedArgument(kargs);
            if (!is_supported || workspace_size_query) {
                return;
            }
            auto stream_config = ck_tile::stream_config{stream};
            auto grid_size = Kernel::GridSize(M, N, kBatch);
            auto block_size = Kernel::BlockSize();
            constexpr auto lds_bytes = 0;
            constexpr auto kBlockPerCU = 1;
            auto gemm = ck_tile::make_kernel<kBlockPerCU>(Kernel{}, grid_size, block_size, lds_bytes, kargs);
            ck_tile::launch_kernel(stream_config, gemm);
        };

        BaseGemmPipeline::TailHandler(Run, has_hot_loop, tail_num);
        {% endif %}

        if (workspace_size_query) {
            *workspace_size = 0;
            return is_supported ? 0 : 1;
        }
        if (!is_supported) {
            // we do our best to statically avoid this case in filter_op, and
            // the return code above is what the untimed paths see; this is the
            // execution path, whose caller discards the return code
            throw std::runtime_error("invalid argument");
        }
    """

    gemm_template = r"""{{version_comment}}
    {{headers}}
    {{globals}}
    {{instance_definition}}
    extern "C" {
    PT_EXPORT {{kernel_definition}} {
{{kernel_launch}}
        return 0;
    } // kernel definition
    } // extern C
    """

    def __init__(
        self,
        input_nodes: list[Buffer],
        layout: Layout,
    ) -> None:
        super().__init__(
            "ck_tile_gemm_template",
            input_nodes=input_nodes,
            layout=layout,
        )

    def _target_arch(self) -> str:
        """Base gfx arch string (e.g. "gfx1250") of the *compile target*.

        This must match the arch that ``compile_command`` passes to
        ``--offload-arch``, NOT the physical runtime device -- otherwise the
        rendered source (WMMA macros, warp tile) can be emitted for one arch and
        compiled for another. A single instance is rendered for one arch; for a
        multi-arch list take the first.
        """
        return _resolved_target_arch().split(",")[0].split(":")[0]

    def _is_gfx1250(self) -> bool:
        return self._target_arch() == "gfx1250"

    def _target_id_define(self) -> str:
        """Names the compile target to ck_tile, for both compiler passes.

        ck_tile picks its warp-level kernel from this macro. Without it the host
        pass describes the kernel for no GPU at all: the default epilogue then
        reports a C vector size of 0, and IsSupportedArgument computes N % 0.
        Must precede every ck_tile include. Releases that do not know the macro
        ignore it.
        """
        target_id = _CK_TILE_TARGET_IDS.get(self._target_arch())
        if target_id is None:
            return ""
        return f"#define CK_CMAKE_GPU_TARGET_IDS {target_id:#06x}\n"

    def header(self) -> IndentedBuffer:
        res = super().header()
        res.splice(
            """
                // CK GEMM header(s)

                #include "ck_tile/ops/gemm.hpp"
                #include "ck_tile/ops/epilogue.hpp"
            """
        )
        return res

    def globals(self) -> IndentedBuffer:
        res = super().globals()
        res.splice(
            """
                // CK GEMM globals

                using Row = ck_tile::tensor_layout::gemm::RowMajor;
                using Col = ck_tile::tensor_layout::gemm::ColumnMajor;
            """
        )
        return res

    def get_gemm_problem_size(self):
        X_size, W_size = [T.get_layout().size for T in [*self.input_nodes]]

        M, K = X_size
        _, N = W_size

        return M, N, K

    def gemm_problem(self) -> CKTileGemmProblem:
        """The GEMM this template has to serve, as the validity rules read it."""
        tensors = [*self.input_nodes, self.output_node]
        datatypes = [self._TORCH_DTYPE_TO_CK.get(T.get_layout().dtype) for T in tensors]
        layouts = [torch_layout_to_ck_layout(T.get_layout()) for T in tensors]
        return CKTileGemmProblem(
            *self.get_gemm_problem_size(),
            *datatypes,
            *layouts,
            v2_api=_ck_tile_universal_gemm_v2_api(
                config.rocm.rocm_home, config.rocm.ck_dir
            ),
        )

    def filter_op(self, op: "CKTileGemmOperation"):
        """
        Determines whether a given op definition is suitable for the current
        input / output of the operation that this template implements.

        Returns None if no kBatch value makes the instance valid, otherwise the
        op, which k_batch_choices then expands over the valid kBatch values.
        """
        problem = self.gemm_problem()
        if any(is_valid(op, k_batch, problem).valid for k_batch in _K_BATCH_CHOICES):
            return op
        return None

    def emit_ck_instance(self, op: "CKTileGemmOperation", *, use_v2_api: bool):
        """
        This method is used to generate code which defines the type alias for the generated kernel class
        """
        template_definition = r"""
    // Gemm operator {{operation_name}}

    namespace {{operation_name}} {
         // block tile
        constexpr int32_t TileM = {{tile_m}};
        constexpr int32_t TileN = {{tile_n}};
        constexpr int32_t TileK = {{tile_k}};
        // warps per block
        constexpr int32_t WarpM = {{warp_m}};
        constexpr int32_t WarpN = {{warp_n}};
        constexpr int32_t WarpK = {{warp_k}};
        // xdl tile
        constexpr int32_t WarpTileM = {{warp_tile_m}};
        constexpr int32_t WarpTileN = {{warp_tile_n}};
        constexpr int32_t WarpTileK = {{warp_tile_k}};

        constexpr bool kPadM = {{m_is_padded}};
        constexpr bool kPadN = {{n_is_padded}};
        constexpr bool kPadK = {{k_is_padded}};

        using ALayout = {{layout_a}};
        using BLayout = {{layout_b}};
        using CLayout = {{layout_c}};

        using ADataType = {{datatype_a}};
        using BDataType = {{datatype_b}};
        using CDataType = {{datatype_c}};
        using AccDataType = F32;

        constexpr bool permuteA = false;
        constexpr bool permuteB = false;
        constexpr bool DoubleSmemBuffer = {{has_double_smem_buffer}};
        constexpr bool TransposeC = false;

        constexpr int kBlockPerCu                         = 1;
        constexpr ck_tile::index_t TilePartitionerGroupNum = 8;
        constexpr ck_tile::index_t TilePartitionerM01      = 4;

        using GemmShape =
            ck_tile::TileGemmShape<ck_tile::sequence<TileM, TileN, TileK>,
                                   ck_tile::sequence<WarpM, WarpN, WarpK>,
                                   ck_tile::sequence<WarpTileM, WarpTileN, WarpTileK>,
                                   permuteA,
                                   permuteB>;

        using TilePartitioner =
            ck_tile::GemmSpatiallyLocalTilePartitioner<GemmShape,
                                                       TilePartitionerGroupNum,
                                                       TilePartitionerM01>;

        using GemmUniversalTraits =
            ck_tile::TileGemmUniversalTraits<kPadM, kPadN, kPadK, DoubleSmemBuffer,
                                             ALayout, BLayout, CLayout, TransposeC>;

        {{rendered_pipeline_problem}}

        {{rendered_scheduler}}

        {{rendered_universal_gemm_problem}}

        {{rendered_pipeline}}

        {{rendered_epilogue}}

        {{rendered_kernel}}
    }

"""

        def render_epilogue(epilogue_type):
            if epilogue_type == "Default":
                return r"""
            using DsDataType = ck_tile::tuple<>;
            using DsLayout = ck_tile::tuple<>;
            using CDElementwise = ck_tile::element_wise::PassThrough;

            using EpilogueProblem = ck_tile::DefaultGemm2DEpilogueProblem<ADataType,
                                                                          BDataType,
                                                                          DsDataType,
                                                                          AccDataType,
                                                                          CDataType,
                                                                          DsLayout,
                                                                          CLayout,
                                                                          CDElementwise,
                                                                          TileM,
                                                                          TileN,
                                                                          kPadM,
                                                                          kPadN,
                                                                          WarpTileM,
                                                                          WarpTileN,
                                                                          WarpTileK,
                                                                          TransposeC>;
            using GemmEpilogue = ck_tile::DefaultGemm2DEpilogue<EpilogueProblem>;
        """
            elif epilogue_type == "CShuffle":
                return r"""
            using DsDataType = ck_tile::tuple<>; // no bias terms for vanilla GEMM
            using DsLayout = ck_tile::tuple<>;
            using ELayout = CLayout;
            using CDEElementWise = ck_tile::element_wise::PassThrough; // no-op
            using EpilogueProblem = ck_tile::CShuffleEpilogueProblem<ADataType,
                                                                     BDataType,
                                                                     DsDataType,
                                                                     AccDataType,
                                                                     CDataType,
                                                                     DsLayout,
                                                                     ELayout,
                                                                     CDEElementWise,
                                                                     TileM,
                                                                     TileN,
                                                                     WarpM,
                                                                     WarpN,
                                                                     WarpTileM,
                                                                     WarpTileN,
                                                                     WarpTileK,
                                                                     TransposeC>;

            using GemmEpilogue = ck_tile::CShuffleEpilogue<EpilogueProblem>;
        """
            else:
                raise AssertionError("Epilogue must be set")

        def render_pipeline_v1(pipeline_type):
            return rf"""
            using BaseGemmPipeline = ck_tile::BaseGemmPipelineAgBgCr{pipeline_type}<GemmPipelineProblem>;

            template<bool has_hot_loop_v, ck_tile::TailNumber tail_number_v>
            using GemmPipeline = ck_tile::GemmPipelineAgBgCr{pipeline_type}<UniversalGemmProblem<has_hot_loop_v, tail_number_v>>;
        """

        def render_pipeline_v2(pipeline_type):
            return rf"""
            using UniversalGemmProblem =
                ck_tile::UniversalGemmPipelineProblem<ADataType,
                                                      BDataType,
                                                      AccDataType,
                                                      GemmShape,
                                                      GemmUniversalTraits,
                                                      scheduler>;

            using GemmPipeline = ck_tile::GemmPipelineAgBgCr{pipeline_type}<UniversalGemmProblem>;
        """

        if use_v2_api:
            rendered_pipeline_problem = ""
            rendered_universal_gemm_problem = ""
            rendered_pipeline = render_pipeline_v2(op.pipeline)
            rendered_kernel = "using Kernel = ck_tile::GemmKernel<TilePartitioner, GemmPipeline, GemmEpilogue>;"
        else:
            rendered_pipeline_problem = r"""
        using Traits  =
            ck_tile::TileGemmTraits<kPadM, kPadN, kPadK, ALayout, BLayout, CLayout>;

        using GemmPipelineProblem =
            ck_tile::GemmPipelineProblem<ADataType, BDataType, AccDataType, GemmShape, Traits>;
        """
            rendered_universal_gemm_problem = r"""
        template<bool has_hot_loop_v, ck_tile::TailNumber tail_number_v>
        using UniversalGemmProblem =
            ck_tile::UniversalGemmPipelineProblem<ADataType,
                                                  BDataType,
                                                  AccDataType,
                                                  GemmShape,
                                                  GemmUniversalTraits,
                                                  scheduler,
                                                  has_hot_loop_v,
                                                  tail_number_v>;
        """
            rendered_pipeline = render_pipeline_v1(op.pipeline)
            rendered_kernel = r"""
        template<bool has_hot_loop_v, ck_tile::TailNumber tail_number_v>
        using Kernel = ck_tile::GemmKernel<TilePartitioner, GemmPipeline<has_hot_loop_v, tail_number_v>, GemmEpilogue>;
        """

        def render_scheduler(scheduler_type):
            return rf"""
            constexpr auto scheduler = ck_tile::GemmPipelineScheduler::{scheduler_type};
        """

        fields = asdict(op)
        if self._is_gfx1250():
            # On gfx1250 the K warp tile is CK's device-side authority: emit
            # ck_tile::get_k_warp_tile<T, WarpTileM>() (returns 32 for fp16/bf16,
            # 64 for 8-bit) instead of the Python-side int, so the compiled kernel
            # always matches CK's own WMMA shape. The int in `op.warp_tile_k` is
            # kept only for instance naming/dedup and host-side filtering.
            fields["warp_tile_k"] = (
                f"ck_tile::get_k_warp_tile<{op.datatype_a}, {op.warp_tile_m}>()"
            )

        rendered_definition = self._template_from_string(template_definition).render(
            operation_name=op.name(),
            **fields,
            rendered_pipeline_problem=rendered_pipeline_problem,
            rendered_scheduler=render_scheduler(op.scheduler),
            rendered_universal_gemm_problem=rendered_universal_gemm_problem,
            rendered_pipeline=rendered_pipeline,
            rendered_epilogue=render_epilogue(op.epilogue),
            rendered_kernel=rendered_kernel,
            has_double_smem_buffer=("true" if op.pipeline == "CompV4" else "false"),
        )
        return rendered_definition

    @classmethod
    def version_comment(cls, op: "CKTileGemmOperation") -> str:
        """The header comment of the rendered source.

        The source is the cache key of the shared object built from it, so what
        the generated code depends on without spelling it out belongs here: the
        resolved GPU target and the ck_tile GEMM headers.
        """
        header_fingerprint = _ck_tile_gemm_header_fingerprint(
            config.rocm.rocm_home, config.rocm.ck_dir
        )
        return rf"""/**
* Generated code for CK inductor backend
* See {cls.__module__}.{cls.__qualname__}
*
* Template instance {op}
*
* {torch.__version__=}
* torch.version.git_version={getattr(torch.version, "git_version", "None")}
* target_arch={_resolved_target_arch()}
* ck_tile_gemm_headers={header_fingerprint}
*/
"""

    def render(  # type: ignore[override]
        self, kernel: ROCmTemplateKernel, op: "CKTileGemmOperation", **kwargs
    ) -> str:
        """
        The primary entry point for the code rendering process used in this template.
        """
        epilogue_nodes = kwargs.get("epilogue_nodes")
        if not (epilogue_nodes is None or 0 == len(epilogue_nodes)):
            raise AssertionError("expected no epilogue_nodes for CK tile gemm template")
        template_buffer_node = kwargs.get("template_buffer_node")
        if template_buffer_node is not None:
            self.output_node = template_buffer_node
        if 2 != len(self.input_nodes):
            raise AssertionError(f"expected 2 input_nodes, got {len(self.input_nodes)}")
        X, W = self.input_nodes
        Y = self.output_node

        use_v2_api = _ck_tile_universal_gemm_v2_api(
            config.rocm.rocm_home, config.rocm.ck_dir
        )
        instance_definition = self.emit_ck_instance(op, use_v2_api=use_v2_api)

        version_comment = self.version_comment(op)
        if self._is_gfx1250():
            # Select CK's gfx1250 WMMA path. These must precede every ck_tile
            # include (the version_comment is emitted before {{headers}}), because
            # get_k_warp_tile() is guarded by
            # `#if CK_TILE_USE_WMMA && defined(CK_USE_GFX1250)`.
            version_comment = (
                "#define CK_TILE_USE_WMMA 1\n#define CK_USE_GFX1250\n" + version_comment
            )
        version_comment = self._target_id_define() + version_comment

        kernel_launch = self._template_from_string(self.gemm_kernel_launch).render(
            instance_namespace=op.name(),
            use_v2_api=use_v2_api,
        )

        return self._template_from_string(self.gemm_template).render(
            headers=self.header().getvalue(),
            globals=self.globals().getvalue(),
            instance_definition=instance_definition,
            kernel_definition=kernel.def_kernel(
                inputs=[X, W],  # type: ignore[list-item]
                outputs=[Y],
                names_str="X, W, Y",
                size_args=[
                    f"int32_t {arg}" for arg in ["M", "N", "K", "LDA", "LDB", "LDC"]
                ],
            ),
            kernel_launch=kernel_launch,
            version_comment=version_comment,
        )

    def gen_ops(self):
        """
        Creates a list of `CKTileGemmOperation` instances that match the GEMM operation this template represents.
        The instances are guaranteed to have the correct layout, dtype and dimension padding for the GEMM input arguments.

        An instance may invalidate the GEMM configuration at runtime.
        Such instances will be assigned +inf runtime by the autotune process.
        """
        # gfx1250 (WMMA, wave32) needs a 16x16 warp tile; gfx9 arches (MFMA) use
        # 32x32x16. On gfx1250 the (32,32,16) instances compile to matrix-core-free
        # stubs and are discarded at autotune, so we replace (not augment) the product.
        # K=32 is the concrete value get_k_warp_tile<T,16>() returns for fp16/bf16;
        # emit_ck_instance renders the actual C++ as the function call.
        #
        # The block tiles are selected on the same axis: gfx9 keeps its historical
        # set, gfx1250 gets the tiles that measure well for the pipelines emitted
        # here. See the block tile constants above ops().
        if self._is_gfx1250():
            warp_tile = (16, 16, 32)
            block_tiles = _GFX1250_BLOCK_TILES
            compv4_block_tiles = _GFX1250_COMPV4_BLOCK_TILES
        else:
            warp_tile = (32, 32, 16)
            block_tiles = _GFX9_BLOCK_TILES
            compv4_block_tiles = _GFX9_COMPV4_BLOCK_TILES
        instances = ops(warp_tile, block_tiles, compv4_block_tiles)
        if not instances:
            raise AssertionError(
                "No Composable Kernel Universal GEMM instances found. "
                "Please check if the library is installed."
            )
        filtered_instances = list(filter(self.filter_op, instances))
        if not filtered_instances:
            # No instance fits this GEMM: fp32 operands, or a K or N that no
            # instance can pad to. There is nothing to sample, and the
            # stratified branch below would divide by the number of strata.
            log.debug("no ck tile instances passed the filter")
            return []
        selected = self._select_ops(instances, filtered_instances)
        if selected is not None:
            log.debug("selected %d ck instances: %s", len(selected), selected)
            return selected
        # NB: when using a fixed list order, most likely we will pick the subset of instances
        # which are very similar to each other. Stratified sampling ensures coverage of
        # different pipeline/epilogue combinations while still randomizing within each stratum.
        # Use a local Random instance so we don't mutate the global RNG state shared with
        # other inductor code paths.
        rng = random.Random(-11)
        max_configs = config.rocm.ck_tile_max_profiling_configs
        if max_configs:
            strata: dict[tuple[str, str], list] = defaultdict(list)
            for inst in filtered_instances:
                strata[(inst.pipeline, inst.epilogue)].append(inst)
            # Shuffle stratum keys so that when len(strata) > max_configs, the strata that
            # get represented are not biased by filter/insertion order.
            stratum_keys = list(strata.keys())
            rng.shuffle(stratum_keys)
            # Distribute the budget across strata as evenly as possible. The first
            # `remainder` strata get one extra slot.
            per_stratum, remainder = divmod(max_configs, len(stratum_keys))
            chosen_instances: list = []
            for i, key in enumerate(stratum_keys):
                quota = per_stratum + (1 if i < remainder else 0)
                if quota == 0:
                    break
                group = strata[key]
                chosen_instances.extend(rng.sample(group, min(len(group), quota)))
            # If some strata were smaller than their quota, fill the slack from the global
            # remainder so we still hit max_configs when possible.
            shortfall = max_configs - len(chosen_instances)
            if shortfall > 0:
                chosen_ids = OrderedSet(id(x) for x in chosen_instances)
                remaining = [x for x in filtered_instances if id(x) not in chosen_ids]
                if remaining:
                    chosen_instances.extend(
                        rng.sample(remaining, min(len(remaining), shortfall))
                    )
        else:
            chosen_instances = filtered_instances
        log.debug(
            "generated %d ck instances after sample: %s",
            len(chosen_instances),
            chosen_instances,
        )
        return chosen_instances

    def _select_ops(self, instances, eligible):
        """
        The instances config.rocm.ck_tile_selection_policy picks, best first, or
        None to sample as if the policy were "off".
        """
        policy = config.rocm.ck_tile_selection_policy
        if policy == "off":
            return None
        problem = self.gemm_problem()
        if not all(is_static_int(d) for d in (problem.M, problem.N, problem.K)):
            return None
        op = eligible[0]
        request = ck_tile_selection.SelectionRequest(
            arch=self._target_arch(),
            dtype=op.datatype_a,
            layout=op.layout_repr(),
            M=int(problem.M),
            N=int(problem.N),
            K=int(problem.K),
        )
        return ck_tile_selection.select(
            eligible,
            map(ck_tile_selection.family_id, instances),
            request,
            policy,
            config.rocm.ck_tile_selection_budget,
            config.rocm.ck_tile_selection_model,
        )

    @staticmethod
    def add_choices(
        choices,
        layout,
        input_nodes,
    ):
        """
        Add Composable Kernel Universal GEMM instance choices to the auto-tuning list.
        """
        template = CKTileGemmTemplate(
            input_nodes,
            layout,
        )
        ops = template.gen_ops()
        for op in ops:
            for k_batch in template.k_batch_choices(op):
                template.maybe_append_choice(
                    choices,
                    op=op,
                    kBatch=k_batch,
                )

    def k_batch_choices(self, op: "CKTileGemmOperation") -> tuple[int, ...]:
        """
        Returns a list of k_batch choices for the template.
        """
        problem = self.gemm_problem()
        return tuple(
            k_batch
            for k_batch in _K_BATCH_CHOICES
            if is_valid(op, k_batch, problem).valid
        )

    def size_args(self):
        """
        Sizes and strides to be used for the kernel call
        """
        X = self.input_nodes[0]
        W = self.input_nodes[1]
        Y = self.output_node

        M = X.get_size()[0]
        K = X.get_size()[1]
        N = W.get_size()[1]
        LDA = X.get_stride()[0 if X.get_stride()[1] == 1 else 1]
        LDB = W.get_stride()[0 if W.get_stride()[1] == 1 else 1]
        LDC = Y.get_stride()[0 if Y.get_stride()[1] == 1 else 1]

        return M, N, K, LDA, LDB, LDC

    def get_runtime_arg_info(self) -> list[ArgInfo]:
        return [ArgInfo("kBatch", "int32_t")]

    def get_runtime_arg_values(self, **kwargs: Any) -> list[Any]:
        # maybe_append_choice kwarg for k_batch must match the name of the argument
        arg_names = OrderedSet([arg.name for arg in self.get_runtime_arg_info()])
        if not arg_names.issubset(kwargs):
            raise ValueError(
                "Missing runtime arguments: " + ", ".join(arg_names - kwargs.keys())
            )
        return [kwargs[k] for k in arg_names]
