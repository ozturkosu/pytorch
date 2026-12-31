# Owner(s): ["module: inductor"]
"""
Tests for the CK-Tile GEMM kernel selection that need neither ROCm, nor a GPU,
nor the Composable Kernel package: the code under test is plain Python over
plain data, and the ck_tile header probes are pointed at temporary directories.
The on-device behaviour of the same code is covered by test_ck_backend.py.
"""

import contextlib
import os
import tempfile
import unittest

import torch
from torch._inductor import config
from torch._inductor.codegen.rocm import ck_tile_universal_gemm_template as ck_tile
from torch._inductor.codegen.rocm.rocm_kernel import ROCmTemplateCaller
from torch._inductor.ir import Buffer, FixedLayout
from torch._inductor.test_case import run_tests, TestCase
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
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


if __name__ == "__main__":
    run_tests()
