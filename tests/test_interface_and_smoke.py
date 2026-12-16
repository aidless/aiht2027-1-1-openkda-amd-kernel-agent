"""课题 1.1 新增模块测试：解析器 fixture、覆盖手算、冒烟确定性、降级路径。

只用标准库 unittest（+ numpy 经被测模块）。在仓库根目录运行：
    python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from interface_inventory import (  # noqa: E402
    EXPECTED_ENTRIES,
    compute_coverage,
    parse_github_contents_json,
    parse_kda_readme,
)
from smoke_check import run_smoke, smoke_summary  # noqa: E402

FIXTURE_README = """# Fixture KDA kernels

A KDA kernel may use CUDA or Triton. Runtime must import sglang.kernels.ops.
KernelBackend.KDA records provenance. Targets mentioned: SM120 and gfx950.

| Kernel family | Implementation | Provenance |
|---|---|---|
| Tiny GEMM on SM120 | `tiny_gemm.py` | PR #1 |
| Fake norm scale-shift | `fake_norm_jit.py`, `csrc/norm.cu` | PR #2 |
"""


class TestParserOnFixture(unittest.TestCase):
    def test_parses_table_backends_and_files(self) -> None:
        parsed = parse_kda_readme(FIXTURE_README)
        self.assertFalse(parsed["degraded"])
        self.assertEqual(parsed["backends_present"], ["CUDA", "Triton"])  # 无据的 CuTe DSL 不登记
        self.assertEqual([r["family"] for r in parsed["table_rows"]],
                         ["Tiny GEMM on SM120", "Fake norm scale-shift"])
        self.assertEqual(parsed["implementation_files"], ["csrc/norm.cu", "fake_norm_jit.py", "tiny_gemm.py"])
        self.assertTrue(parsed["facade_mentioned"])
        self.assertTrue(parsed["kernelbackend_kda_mentioned"])
        self.assertIn("SM120", parsed["gpu_targets_present"])
        self.assertIn("gfx950", parsed["gpu_targets_present"])
        self.assertIsNone(parsed["signature_clue"])  # 表格无签名，不反推


class TestCoverageHandCalc(unittest.TestCase):
    def test_coverage_matches_hand_computation(self) -> None:
        # 手算：fixture 含 CUDA/Triton/GEMM/scale-shift/decode? 无 decode/prefill/Conv3D/residual-gate/split-RoPE/FP8/CuTe DSL
        cov = compute_coverage(EXPECTED_ENTRIES, FIXTURE_README)
        expected_matched = {"backend.cuda", "backend.triton", "facade.sglang_kernels_ops",
                            "provenance.kernelbackend_kda", "family.gemm", "family.norm_scale_shift"}
        self.assertEqual(set(cov["matched"]), expected_matched)
        self.assertEqual(cov["expected_total"], len(EXPECTED_ENTRIES))
        self.assertEqual(cov["coverage_ratio"], len(expected_matched) / len(EXPECTED_ENTRIES))
        missing_ids = {m["id"] for m in cov["missing"]}
        self.assertIn("backend.cutedsl", missing_ids)
        self.assertIn("family.attention_decode", missing_ids)


class TestDegradedPath(unittest.TestCase):
    def test_empty_text_degrades_without_inventing(self) -> None:
        parsed = parse_kda_readme("")
        self.assertTrue(parsed["degraded"])
        self.assertEqual(parsed["status"], "unverified_no_upstream_text")
        self.assertEqual(parsed["implementation_files"], [])
        cov = compute_coverage(EXPECTED_ENTRIES, None)
        self.assertTrue(cov["degraded"])
        self.assertIsNone(cov["coverage_ratio"])  # 未知 != 0
        self.assertTrue(all(m["status"] == "unverified_no_upstream_text" for m in cov["missing"]))

    def test_dir_listing_error_object_degrades(self) -> None:
        bad = parse_github_contents_json('{"message": "API rate limit exceeded"}')
        self.assertTrue(bad["degraded"])
        ok = parse_github_contents_json('[{"name": "a.py", "type": "file", "size": 3}]')
        self.assertFalse(ok["degraded"])
        self.assertEqual(ok["entries"][0]["name"], "a.py")


class TestSmokeDeterminism(unittest.TestCase):
    def test_repeated_runs_identical_and_pass(self) -> None:
        first = run_smoke()
        second = run_smoke()
        self.assertEqual(first, second)  # 同种子逐位可复现（含浮点误差值）
        summary = smoke_summary()
        self.assertEqual(summary["op_count"], 4)
        self.assertTrue(summary["all_pass"])
        by_id = {r["op_id"]: r for r in first}
        self.assertEqual(by_id["matmul"]["inventory_entry_id"], "family.gemm")
        self.assertIsNone(by_id["softmax"]["inventory_entry_id"])
        for row in first:
            self.assertGreaterEqual(row["max_abs_diff"], 0.0)
            self.assertLessEqual(row["max_abs_diff"], row["tol"])


if __name__ == "__main__":
    unittest.main()
