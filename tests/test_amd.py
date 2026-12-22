"""AMD GPU 探测测试：KFD 拓扑解析（纯标准库，任何机器可跑）。

在仓库根目录运行：
    python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from env_probe import amd_gpu_status, amd_gpus, gfx_name  # noqa: E402


class TestGfxName(unittest.TestCase):
    def test_known_targets(self) -> None:
        cases = {110000: "gfx1100", 120001: "gfx1201", 110501: "gfx1151", 90500: "gfx950", 90010: "gfx90a", 90402: "gfx942"}
        for version, name in cases.items():
            self.assertEqual(gfx_name(version), name)


class TestKfdTopology(unittest.TestCase):
    """用临时目录伪造 sysfs：CPU 节点、可见 GPU、容器里不可见（无 renderD）的 GPU。"""

    def _fake(self, root: Path) -> tuple[Path, Path]:
        nodes, dri = root / "nodes", root / "dri"
        dri.mkdir(parents=True)
        specs = {"0": (0, 0), "1": (110000, 128), "2": (120001, 129)}
        for node, (target, minor) in specs.items():
            (nodes / node).mkdir(parents=True)
            (nodes / node / "properties").write_text(
                f"cpu_cores_count 0\nsimd_count 192\ngfx_target_version {target}\n"
                f"drm_render_minor {minor}\nwave_front_size 32\ndevice_id 29771\n",
                encoding="utf-8",
            )
        (dri / "renderD128").touch()
        return nodes, dri

    def test_only_accessible_gpus_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            nodes, dri = self._fake(Path(tmp))
            gpus = amd_gpus(nodes, dri)
            self.assertEqual([(g["arch"], g["render_node"]) for g in gpus], [("gfx1100", "renderD128")])
            status = amd_gpu_status(nodes, dri)
            self.assertEqual(status["status"], "found")
            self.assertEqual(status["archs"], ["gfx1100"])

    def test_no_kfd_is_not_found(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            status = amd_gpu_status(Path(tmp) / "missing", Path(tmp))
            self.assertEqual(status["status"], "not_found")
            self.assertEqual(status["gpus"], [])


if __name__ == "__main__":
    unittest.main()
