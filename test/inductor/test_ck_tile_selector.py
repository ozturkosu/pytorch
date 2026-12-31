# Owner(s): ["module: inductor"]
"""
Tests for the CK-Tile GEMM kernel selection that need neither ROCm, nor a GPU,
nor the Composable Kernel package: the code under test is plain Python over
plain data.
The on-device behaviour of the same code is covered by test_ck_backend.py.
"""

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


if __name__ == "__main__":
    run_tests()
