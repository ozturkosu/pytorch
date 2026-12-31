# Owner(s): ["module: inductor"]
"""
Tests for the CK-Tile GEMM kernel selection that need neither ROCm, nor a GPU,
nor the Composable Kernel package: the code under test is plain Python over
plain data, and the ck_tile header probes are pointed at temporary directories.
The on-device behaviour of the same code is covered by test_ck_backend.py.
"""

import contextlib
import dataclasses
import os
import tempfile
import unittest
from typing import Any, NamedTuple
from unittest.mock import patch

import sympy

import torch
from torch._inductor import config
from torch._inductor.codegen.rocm import ck_tile_universal_gemm_template as ck_tile
from torch._inductor.codegen.rocm.rocm_kernel import ROCmTemplateCaller
from torch._inductor.ir import Buffer, FixedLayout
from torch._inductor.test_case import run_tests, TestCase
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    subtest,
)


class _FakeBenchmarkRequest:
    """Stands in for ROCmBenchmarkRequest, which writes and compiles a source file."""

    def __init__(self, hash_key: str) -> None:
        self.hash_key = hash_key
        self.source_file = f"{hash_key}.cpp"


class _NoRuntimeArgTemplate:
    """Stands in for a ROCm template without runtime arguments (CK convolution)."""

    def get_runtime_arg_info(self):
        return []


def _make_template(m=2048, n=2048, k=2048, *, dtype=torch.float16):
    # A cuda layout is the device ROCm tensors report; nothing here allocates.
    device = torch.device("cuda")
    X = Buffer(name="X", layout=FixedLayout(device, dtype, [m, k]))
    W = Buffer(name="W", layout=FixedLayout(device, dtype, [k, n]))
    return ck_tile.CKTileGemmTemplate([X, W], FixedLayout(device, dtype, [m, n]))


def _v2_api(enabled: bool = True):
    """Pin the installed-header probe: CShuffle is offered only with the v2 API."""
    return patch.object(ck_tile, "_ck_tile_universal_gemm_v2_api", lambda *_: enabled)


def _find_op(**fields: Any) -> "ck_tile.CKTileGemmOperation":
    """The enumerated instance with these fields; there is exactly one."""
    matches = [
        op
        for op in ck_tile.ops()
        if all(getattr(op, name) == value for name, value in fields.items())
    ]
    if len(matches) != 1:
        raise AssertionError(f"{len(matches)} instances match {fields}")
    return matches[0]


def _f16_rrr(**fields: Any) -> "ck_tile.CKTileGemmOperation":
    """A row-major fp16 instance, the shape every test case below starts from."""
    return _find_op(
        layout_a="Row",
        layout_b="Row",
        layout_c="Row",
        datatype_a="F16",
        datatype_b="F16",
        datatype_c="F16",
        **fields,
    )


def _problem(
    m=2048,
    n=2048,
    k=2048,
    *,
    datatype="F16",
    layout_a="Row",
    layout_b="Row",
    v2_api=True,
):
    return ck_tile.CKTileGemmProblem(
        m, n, k, datatype, datatype, datatype, layout_a, layout_b, "Row", v2_api=v2_api
    )


_PADS_OFF = {"m_is_padded": "false", "n_is_padded": "false", "k_is_padded": "false"}
_PADS_ON = {"m_is_padded": "true", "n_is_padded": "true", "k_is_padded": "true"}


def _pads(**overrides: str) -> dict[str, str]:
    return {**_PADS_OFF, **overrides}


def _make_caller(template, op, source_hash="source", **runtime_args):
    return ROCmTemplateCaller(
        name="rocm_ck_tile_gemm_template_0",
        category="ck_tile_gemm_template",
        input_nodes=template.input_nodes,
        layout=template.output_node.get_layout(),
        make_kernel_render=lambda *args, **kwargs: "",
        bmreq=_FakeBenchmarkRequest(source_hash),
        template=template,
        info_kwargs={"op": op, **runtime_args},
    )


@contextlib.contextmanager
def _fake_ck_dir(gemm_headers: dict[str, str] | None):
    """A CK directory holding the given ck_tile GEMM headers, and nothing else."""
    ck_tile._ck_tile_gemm_header_fingerprint.cache_clear()
    try:
        with tempfile.TemporaryDirectory() as ck_dir:
            for relative_path, body in (gemm_headers or {}).items():
                path = os.path.join(
                    ck_dir, "include", ck_tile._CK_TILE_GEMM_HEADER_DIR, relative_path
                )
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "w") as f:
                    f.write(body)
            with config.patch({"rocm.rocm_home": ck_dir, "rocm.ck_dir": ck_dir}):
                yield
    finally:
        ck_tile._ck_tile_gemm_header_fingerprint.cache_clear()


@instantiate_parametrized_tests
class TestCKTileChoiceIdentity(TestCase):
    """
    One CK-Tile source serves every kBatch value, and kBatch is passed to the
    kernel at run time. The two identities of a choice therefore differ, and
    conflating them either compiles the same source once per kBatch or stores a
    single timing for all of them.
    """

    def setUp(self):
        super().setUp()
        self.template = _make_template()
        self.op = ck_tile.ops()[0]

    def test_k_batch_separates_choices(self):
        keys = {
            k_batch: _make_caller(self.template, self.op, kBatch=k_batch).hash_key()
            for k_batch in (1, 2, 4)
        }
        self.assertEqual(len(set(keys.values())), len(keys))

    def test_k_batch_variants_share_one_compilation(self):
        # select_algorithm de-duplicates precompilation by kernel_hash_key.
        kernel_keys = {
            _make_caller(self.template, self.op, kBatch=k_batch).kernel_hash_key()
            for k_batch in (1, 2, 4)
        }
        self.assertEqual(len(kernel_keys), 1)

    def test_distinct_sources_stay_distinct(self):
        first = _make_caller(self.template, self.op, source_hash="a", kBatch=1)
        second = _make_caller(self.template, self.op, source_hash="b", kBatch=1)
        self.assertNotEqual(first.kernel_hash_key(), second.kernel_hash_key())
        self.assertNotEqual(first.hash_key(), second.hash_key())

    def test_choice_without_runtime_args_keeps_its_key(self):
        # Templates with no runtime arguments (CK convolution) must not have
        # their cached timings invalidated by this change.
        caller = _make_caller(self.template, self.op, kBatch=1)
        caller.template = _NoRuntimeArgTemplate()
        self.assertEqual(caller.hash_key(), caller.kernel_hash_key())
        self.assertEqual(caller.hash_key(), "ck_tile_gemm_template-source")

    @parametrize("k_batch", (1, 8))
    def test_info_dict_reports_k_batch(self, k_batch):
        info = _make_caller(self.template, self.op, kBatch=k_batch).info_dict()
        self.assertEqual(info["kBatch"], k_batch)
        # The instance fields are still reported alongside it.
        self.assertEqual(info["pipeline"], self.op.pipeline)


class TestCKTileSourceIdentity(TestCase):
    """
    The rendered source is the cache key of the shared object built from it, so
    it has to name the things the generated code depends on by path rather than
    by value: the GPU target and the ck_tile GEMM headers.
    """

    _KERNEL_HEADER = ck_tile._CK_TILE_UNIVERSAL_GEMM_KERNEL_HEADER
    _HEADERS = {
        _KERNEL_HEADER: "// universal gemm kernel v1\n",
        "pipeline/gemm_pipeline_problem.hpp": "// pipeline problem\n",
    }

    def _fingerprint(self):
        return ck_tile._ck_tile_gemm_header_fingerprint(
            config.rocm.rocm_home, config.rocm.ck_dir
        )

    def test_comment_carries_target_arch_and_header_fingerprint(self):
        with _fake_ck_dir(self._HEADERS), config.patch({"rocm.arch": ["gfx950"]}):
            comment = ck_tile.CKTileGemmTemplate.version_comment(ck_tile.ops()[0])
            self.assertIn("* target_arch=gfx950", comment)
            self.assertIn(f"* ck_tile_gemm_headers={self._fingerprint()}", comment)

    def test_target_arch_is_unknown_without_a_device_or_a_configured_arch(self):
        # On a host without a ROCm device there is nothing to resolve
        # --offload-arch=native to, and saying so beats naming the wrong target.
        if torch.version.hip and torch.cuda.is_available():
            raise unittest.SkipTest("a ROCm device resolves the native target")
        with config.patch({"rocm.arch": []}):
            self.assertEqual(ck_tile._resolved_target_arch(), "unknown")

    def test_fingerprint_follows_kernel_header_contents(self):
        # Same byte count, different bytes: only the digest of the universal
        # GEMM kernel header can tell these two installations apart.
        with _fake_ck_dir(self._HEADERS):
            baseline = self._fingerprint()
        edited = dict(self._HEADERS)
        edited[self._KERNEL_HEADER] = "// universal gemm kernel v2\n"
        with _fake_ck_dir(edited):
            self.assertNotEqual(baseline, self._fingerprint())

    def test_fingerprint_follows_the_header_listing(self):
        with _fake_ck_dir(self._HEADERS):
            baseline = self._fingerprint()
        with _fake_ck_dir({**self._HEADERS, "pipeline/new_pipeline.hpp": "// new\n"}):
            self.assertNotEqual(baseline, self._fingerprint())

    def test_fingerprint_is_unknown_without_headers(self):
        with _fake_ck_dir(None):
            self.assertEqual(self._fingerprint(), "unknown")


@instantiate_parametrized_tests
class TestCKTileGenOps(TestCase):
    """
    gen_ops has to answer "no instance fits this GEMM" rather than raise: every
    caller is a lowering, and a cap is a profiling knob, not a correctness one.
    """

    # Each of these leaves filter_op with nothing to return: fp32 is not a
    # CK-Tile GEMM dtype, and the K and N cases fail the vector-load alignment
    # of every instance.
    _EMPTY = {
        "fp32": {"dtype": torch.float32},
        "unaligned_k": {"k": 1001},
        "unaligned_n": {"n": 1001},
    }

    @parametrize("case", tuple(_EMPTY))
    @parametrize("max_configs", (None, 8))
    def test_no_instance_fits(self, case, max_configs):
        template = _make_template(**self._EMPTY[case])
        with config.patch({"rocm.ck_tile_max_profiling_configs": max_configs}):
            self.assertEqual(template.gen_ops(), [])

    @parametrize("max_configs", (None, 8))
    def test_instances_that_fit_are_unaffected(self, max_configs):
        template = _make_template()
        with config.patch({"rocm.ck_tile_max_profiling_configs": max_configs}):
            instances = template.gen_ops()
        self.assertTrue(instances)
        if max_configs is not None:
            self.assertEqual(len(instances), max_configs)


class _Case(NamedTuple):
    """One hand-written answer of the ck_tile host check."""

    name: str
    op: "ck_tile.CKTileGemmOperation"
    k_batch: int
    problem: "ck_tile.CKTileGemmProblem"
    # The rule that has to reject, or None when the pair has to be accepted.
    rule: str | None
    # The lines of universal_gemm_kernel.hpp this case is read from.
    cite: str


# The instances these cases are built from. Named by what distinguishes them:
# the epilogue decides the C store width and whether split-K is possible, the
# pad flags decide which divisibility rules apply.
_CSHUFFLE = _f16_rrr(pipeline="CompV3", epilogue="CShuffle", tile_k=32, **_PADS_OFF)
_CSHUFFLE_PADDED = _f16_rrr(
    pipeline="CompV3", epilogue="CShuffle", tile_k=32, **_PADS_ON
)
_DEFAULT = _f16_rrr(pipeline="CompV3", epilogue="Default", tile_k=32, **_PADS_OFF)
_DEFAULT_K_PADDED = _f16_rrr(
    pipeline="CompV3", epilogue="Default", tile_k=32, **_pads(k_is_padded="true")
)
_N_PADDED = _f16_rrr(
    pipeline="CompV3", epilogue="CShuffle", tile_k=32, **_pads(n_is_padded="true")
)
_K_PADDED = _f16_rrr(
    pipeline="CompV3", epilogue="CShuffle", tile_k=32, **_pads(k_is_padded="true")
)
_N_K_PADDED = _f16_rrr(
    pipeline="CompV3",
    epilogue="CShuffle",
    tile_k=32,
    **_pads(n_is_padded="true", k_is_padded="true"),
)
# ops() enumerates no column-major operand, so the M rule and the column-major
# B rule have to be built by hand. The rule set mirrors the host check rather
# than the pool, and the pool is meant to grow.
_COL_A = dataclasses.replace(_CSHUFFLE, layout_a="Col")
_COL_A_M_PADDED = dataclasses.replace(_COL_A, m_is_padded="true")
_COL_B_N_UNPADDED = dataclasses.replace(_K_PADDED, layout_b="Col")
_COL_B_K_UNPADDED = dataclasses.replace(_N_PADDED, layout_b="Col")

_VALIDITY_CASES = (
    _Case(
        name="other_datatypes_are_not_this_instance",
        op=_CSHUFFLE,
        k_batch=1,
        problem=_problem(datatype="F32"),
        rule="V1",
        cite="the kernel signature, not IsSupportedArgument",
    ),
    _Case(
        name="matching_datatypes_and_layouts",
        op=_CSHUFFLE,
        k_batch=1,
        problem=_problem(),
        rule=None,
        cite="the kernel signature, not IsSupportedArgument",
    ),
    _Case(
        name="cshuffle_without_the_v2_api",
        op=_CSHUFFLE,
        k_batch=1,
        problem=_problem(v2_api=False),
        rule="V2",
        cite="CShuffleEpilogueProblem, not IsSupportedArgument",
    ),
    _Case(
        name="default_epilogue_without_the_v2_api",
        op=_DEFAULT,
        k_batch=1,
        problem=_problem(v2_api=False),
        rule=None,
        cite="CShuffleEpilogueProblem, not IsSupportedArgument",
    ),
    _Case(
        name="k_not_a_multiple_of_the_a_vector_load",
        op=_N_K_PADDED,
        k_batch=1,
        problem=_problem(k=1001),
        rule="V5",
        cite="universal_gemm_kernel.hpp:498",
    ),
    _Case(
        name="n_not_a_multiple_of_the_b_vector_load",
        op=_N_K_PADDED,
        k_batch=1,
        problem=_problem(n=1001),
        rule="V5",
        cite="universal_gemm_kernel.hpp:545",
    ),
    _Case(
        name="n_and_k_a_multiple_of_the_vector_loads_but_not_of_the_tiles",
        op=_N_K_PADDED,
        k_batch=1,
        problem=_problem(n=1000, k=1000),
        rule=None,
        cite="universal_gemm_kernel.hpp:545, :638, :498",
    ),
    _Case(
        name="n_not_a_multiple_of_tile_n_without_the_n_pad",
        op=_K_PADDED,
        k_batch=1,
        problem=_problem(n=1000),
        rule="V6",
        cite="universal_gemm_kernel.hpp:536, :629",
    ),
    _Case(
        name="n_not_a_multiple_of_tile_n_with_the_n_pad",
        op=_N_K_PADDED,
        k_batch=1,
        problem=_problem(n=1000),
        rule=None,
        cite="universal_gemm_kernel.hpp:536, :629",
    ),
    _Case(
        name="column_major_b_still_has_the_row_major_c_n_rule",
        op=_COL_B_N_UNPADDED,
        k_batch=1,
        problem=_problem(n=1000, layout_b="Col"),
        rule="V6",
        cite="universal_gemm_kernel.hpp:629",
    ),
    _Case(
        name="k_not_a_multiple_of_tile_k_without_the_k_pad",
        op=_DEFAULT,
        k_batch=1,
        problem=_problem(k=1000),
        rule="V7",
        cite="universal_gemm_kernel.hpp:487",
    ),
    _Case(
        name="k_not_a_multiple_of_tile_k_with_the_k_pad",
        op=_DEFAULT_K_PADDED,
        k_batch=1,
        problem=_problem(k=1000),
        rule=None,
        cite="universal_gemm_kernel.hpp:487",
    ),
    _Case(
        name="k_not_a_multiple_of_tile_k_times_k_batch",
        op=_CSHUFFLE,
        k_batch=16,
        problem=_problem(k=256),
        rule="V7",
        cite="universal_gemm_kernel.hpp:487",
    ),
    _Case(
        name="k_a_multiple_of_tile_k_times_k_batch",
        op=_CSHUFFLE,
        k_batch=8,
        problem=_problem(k=256),
        rule=None,
        cite="universal_gemm_kernel.hpp:487",
    ),
    _Case(
        name="column_major_b_k_not_a_multiple_of_tile_k",
        op=_COL_B_K_UNPADDED,
        k_batch=1,
        problem=_problem(k=1000, layout_b="Col"),
        rule="V7",
        cite="universal_gemm_kernel.hpp:556",
    ),
    _Case(
        name="split_k_with_a_one_element_c_store",
        op=_DEFAULT_K_PADDED,
        k_batch=2,
        problem=_problem(),
        rule="V8",
        cite="universal_gemm_kernel.hpp:457-468",
    ),
    _Case(
        name="split_k_with_a_wide_c_store",
        op=_CSHUFFLE_PADDED,
        k_batch=2,
        problem=_problem(),
        rule=None,
        cite="universal_gemm_kernel.hpp:457-468",
    ),
    _Case(
        name="k_batch_above_the_k_warp_tiles",
        op=_CSHUFFLE_PADDED,
        k_batch=32,
        problem=_problem(k=256),
        rule="V9",
        cite="universal_gemm_kernel.hpp:470-478",
    ),
    _Case(
        name="k_batch_at_the_k_warp_tiles",
        op=_CSHUFFLE_PADDED,
        k_batch=16,
        problem=_problem(k=256),
        rule=None,
        cite="universal_gemm_kernel.hpp:470-478",
    ),
    _Case(
        name="column_major_a_m_not_a_multiple_of_tile_m",
        op=_COL_A,
        k_batch=1,
        problem=_problem(m=1000, layout_a="Col"),
        rule="V10",
        cite="universal_gemm_kernel.hpp:509",
    ),
    _Case(
        name="column_major_a_m_not_a_multiple_of_tile_m_with_the_m_pad",
        op=_COL_A_M_PADDED,
        k_batch=1,
        problem=_problem(m=1000, layout_a="Col"),
        rule=None,
        cite="universal_gemm_kernel.hpp:509",
    ),
)


@instantiate_parametrized_tests
class TestCKTileValidity(TestCase):
    """
    One answer per rule of the host-side check an offered instance has to pass,
    ck_tile::UniversalGemmKernel::IsSupportedArgument. Each case names the
    lines of universal_gemm_kernel.hpp it was read from, at the ck_tile commit
    the rules were written against (e2daf442864cfcbdedcaf891ebdaf5051ef481d0).
    """

    @parametrize("case", [subtest(case, name=case.name) for case in _VALIDITY_CASES])
    def test_case(self, case):
        validity = ck_tile.is_valid(case.op, case.k_batch, case.problem)
        self.assertEqual(
            validity.valid,
            case.rule is None,
            f"{case.op.name()} at kBatch={case.k_batch} for {case.problem}: "
            f"expected {case.rule or 'no rejection'} ({case.cite}), "
            f"got {validity.reason or 'no rejection'}",
        )
        if case.rule is not None:
            self.assertTrue(validity.reason.startswith(f"{case.rule}: "))

    def test_every_rule_has_a_case(self):
        # A rule nobody wrote a case for is a rule nobody read at the source.
        covered = {case.rule for case in _VALIDITY_CASES} - {None}
        wired = set(ck_tile._VALIDITY_RULES) - set(ck_tile._UNWIRED_VALIDITY_RULES)
        self.assertEqual(covered, wired)

    def test_the_unwired_rules_accept_every_enumerated_instance(self):
        # They are listed but not evaluated because the pool passes them; if
        # that stops being true they have to be wired in, not deleted.
        problem = _problem()
        for rule_id in ck_tile._UNWIRED_VALIDITY_RULES:
            rule = ck_tile._VALIDITY_RULES[rule_id]
            for op in ck_tile.ops():
                self.assertIsNone(rule(op, 1, problem), f"{rule_id} {op.name()}")

    def test_a_k_batch_outside_the_domain_is_refused_not_divided_by(self):
        # The host check divides by tile_k x kBatch, so zero is not a value
        # is_valid may pass on to the rules.
        self.assertFalse(ck_tile.is_valid(_CSHUFFLE, 0, _problem()).valid)


@instantiate_parametrized_tests
class TestCKTileOfferedChoices(TestCase):
    """
    What the three fixed rules change about the instances and the kBatch values
    the template offers for a shape.
    """

    def test_n_unpadded_instances_are_not_offered_for_an_unpadded_n(self):
        # N = 1000 is a multiple of the B vector load but not of any block
        # tile, so only the N-padded half of the pool can run it.
        with _v2_api():
            instances = _make_template(n=1000).gen_ops()
        self.assertTrue(instances)
        self.assertEqual({op.n_is_padded for op in instances}, {"true"})

    def test_k_unpadded_default_instances_are_not_offered_for_an_unpadded_k(self):
        # The default epilogue only ever runs at kBatch = 1, which used to hide
        # the K divisibility rule for it.
        with _v2_api():
            instances = _make_template(k=1000).gen_ops()
        self.assertTrue(instances)
        self.assertEqual({op.k_is_padded for op in instances}, {"true"})

    @parametrize("k,k_batch_cap", ((256, 16), (512, 32)))
    def test_k_batch_is_bounded_by_the_k_warp_tiles(self, k, k_batch_cap):
        # ceil(K / warp_tile_k) splits of K, no more: a split with no work in
        # it is rejected by ck_tile rather than idle.
        template = _make_template(k=k)
        with _v2_api():
            offered = {
                k_batch
                for op in template.gen_ops()
                for k_batch in template.k_batch_choices(op)
            }
        self.assertTrue(offered)
        self.assertLessEqual(max(offered), k_batch_cap)

    def test_every_offered_choice_is_valid(self):
        # gen_ops and k_batch_choices answer the same rule set, so the pairs
        # add_choices builds out of them cannot contradict it.
        for n, k in ((2048, 2048), (1000, 768), (2048, 256)):
            template = _make_template(n=n, k=k)
            with _v2_api():
                problem = template.gemm_problem()
                for op in template.gen_ops():
                    k_batches = template.k_batch_choices(op)
                    self.assertTrue(k_batches, f"{op.name()} offered with no kBatch")
                    for k_batch in k_batches:
                        validity = ck_tile.is_valid(op, k_batch, problem)
                        self.assertTrue(validity.valid, validity.reason)


@instantiate_parametrized_tests
class TestCKTileSymbolicShapes(TestCase):
    """
    An instance is picked once per GEMM node and has to serve every size a
    symbolic dimension takes, so a rule that reads one is skipped. These cases
    pin that the rules behave exactly as the individual checks did.
    """

    _SYMBOL = sympy.Symbol("s0", integer=True, positive=True)

    def _choices(self, **sizes):
        """Every (instance, kBatch) pair the template offers, by instance text:
        the pad flags are not part of an instance name but are part of what is
        offered."""
        template = _make_template(**sizes)
        with _v2_api():
            return {
                (str(op), k_batch)
                for op in template.gen_ops()
                for k_batch in template.k_batch_choices(op)
            }

    @parametrize("dimension", ("m", "n", "k"))
    def test_a_symbolic_dimension_is_offered_what_a_divisible_one_is(self, dimension):
        # 2048 passes every rule that reads a dimension, so the two have to
        # agree: nothing is rejected for a symbol.
        symbolic = self._choices(**{dimension: self._SYMBOL})
        static = self._choices(**{dimension: 2048})
        self.assertEqual(symbolic, static)

    @parametrize("dimension", ("n", "k"))
    def test_a_symbolic_dimension_is_offered_more_than_an_indivisible_one(
        self, dimension
    ):
        # The counterpart: with 1000 the same rules do reject, so the previous
        # test is not comparing two sets that nothing can tell apart.
        symbolic = self._choices(**{dimension: self._SYMBOL})
        static = self._choices(**{dimension: 1000})
        self.assertTrue(static < symbolic, f"{len(static)} of {len(symbolic)}")

    def test_a_symbolic_k_keeps_every_k_batch(self):
        # What the template offered before there was one rule set: the whole
        # sweep for a split-K capable epilogue, kBatch = 1 for the other one.
        template = _make_template(k=self._SYMBOL)
        with _v2_api():
            for epilogue, expected in (
                ("CShuffle", (1, 2, 4, 8, 16, 32)),
                ("Default", (1,)),
            ):
                op = _f16_rrr(
                    pipeline="CompV3", epilogue=epilogue, tile_k=32, **_PADS_OFF
                )
                self.assertEqual(template.k_batch_choices(op), expected)

    def test_a_symbolic_n_keeps_every_instance(self):
        # Likewise for the instance list: 112 is the whole fp16 row-major pool.
        with _v2_api():
            self.assertEqual(len(_make_template(n=self._SYMBOL).gen_ops()), 112)


def _render_kernel_launch(use_v2_api: bool) -> str:
    template = ck_tile.CKTileGemmTemplate
    return template._template_from_string(template.gemm_kernel_launch).render(
        instance_namespace="test_ns", use_v2_api=use_v2_api
    )


@instantiate_parametrized_tests
class TestCKTileWorkspaceSizeQuery(TestCase):
    """
    The paths that do not benchmark a choice (a single choice, deterministic
    mode, AOTInductor) call the generated function once to ask for its
    workspace size and never call it again until inference. That query is the
    only place an instance ck_tile refuses can be reported at compile time, so
    the rendered source has to answer it with the host check rather than
    before it, in both of the APIs it renders for.

    This asserts the shape of the rendered text. Compiling it needs a ROCm
    toolchain and the ck_tile headers; test_ck_backend.py does that.
    """

    @parametrize("use_v2_api", (True, False))
    def test_the_check_runs_before_the_workspace_answer(self, use_v2_api):
        code = _render_kernel_launch(use_v2_api)
        self.assertLess(
            code.index("IsSupportedArgument"), code.index("*workspace_size = 0;")
        )

    @parametrize("use_v2_api", (True, False))
    def test_the_query_answers_with_the_check(self, use_v2_api):
        code = _render_kernel_launch(use_v2_api)
        start = code.index("if (workspace_size_query) {")
        answer = code[start : code.index("\n        }", start)]
        self.assertIn("*workspace_size = 0;", answer)
        self.assertIn("return is_supported ? 0 : 1;", answer)

    @parametrize("use_v2_api", (True, False))
    def test_the_query_does_not_launch_the_kernel(self, use_v2_api):
        # Whatever the API, the query flag is read between the check and the
        # launch, so a query returns without running the GEMM.
        code = _render_kernel_launch(use_v2_api)
        checked = code.index("IsSupportedArgument")
        launched = code.index("launch_kernel")
        self.assertLess(checked, code.index("workspace_size_query", checked))
        self.assertLess(code.index("workspace_size_query", checked), launched)

    @parametrize("use_v2_api", (True, False))
    def test_the_execution_path_still_throws(self, use_v2_api):
        # The call that runs the GEMM discards the return code, so an invalid
        # argument there has to stay an exception.
        code = _render_kernel_launch(use_v2_api)
        self.assertIn('throw std::runtime_error("invalid argument");', code)

    def test_the_pre_v2_check_runs_inside_the_tail_handler(self):
        # Before the v2 API the kernel type depends on the tail number, so it
        # only exists inside the lambda the tail handler calls.
        code = _render_kernel_launch(use_v2_api=False)
        self.assertLess(code.index("const auto Run = "), code.index("IsSupported"))
        self.assertLess(code.index("IsSupported"), code.index("TailHandler(Run"))


if __name__ == "__main__":
    run_tests()
