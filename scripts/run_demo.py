"""课题 1.1 demo：离线读上游快照算清单覆盖 + 冒烟误差，落盘 results/demo.json。

默认离线（读 data/upstream/ 快照，2026-12-16 curl 实取并记 PROVENANCE）；
加 --fetch 才尝试实时重取上游 README（15s 超时），失败如实记录并回退快照。
只用标准库 + numpy（经 src/smoke_check）。在仓库根目录运行：
    python3 scripts/run_demo.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from interface_inventory import EXPECTED_ENTRIES, compute_coverage, parse_github_contents_json, parse_kda_readme  # noqa: E402
from smoke_check import smoke_summary  # noqa: E402

UPSTREAM_URL = "https://raw.githubusercontent.com/sgl-project/sglang/main/python/sglang/kernels/kda_kernels/README.md"


def try_fetch(timeout: float = 15.0) -> tuple[str | None, str]:
    try:
        req = urllib.request.Request(UPSTREAM_URL, headers={"User-Agent": "aiht2027-1.1-demo"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed official URL
            return resp.read().decode("utf-8"), "fetched_live"
    except Exception as exc:  # 网络失败如实记录，走快照
        return None, f"fetch_failed:{type(exc).__name__}"


def main() -> int:
    parser = argparse.ArgumentParser(description="1.1 demo: 上游清单覆盖 + 离线冒烟（不判 AMD 性能）")
    parser.add_argument("--fetch", action="store_true", help="尝试实时重取上游 README（默认用 2026-12-16 快照）")
    args = parser.parse_args()

    snapshot_path = REPO_ROOT / "data" / "upstream" / "kda_kernels_README.md"
    provenance = json.loads((REPO_ROOT / "data" / "upstream" / "PROVENANCE.json").read_text(encoding="utf-8"))

    text: str | None = None
    source = "snapshot"
    fetch_note = "未尝试实时取（默认离线可复现）"
    if args.fetch:
        live, note = try_fetch()
        fetch_note = note
        if live:
            text, source = live, "live_fetch"
    if text is None:
        text = snapshot_path.read_text(encoding="utf-8")

    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    parsed = parse_kda_readme(text)
    dir_listing = parse_github_contents_json(None)  # demo 不联网调 API；状态见 PROVENANCE
    coverage = compute_coverage(EXPECTED_ENTRIES, text)
    smoke = smoke_summary()

    demo = {
        "topic": "1.1",
        "generated_by": "scripts/run_demo.py",
        "upstream": {
            "repo": provenance["upstream_repo"],
            "readme_url": provenance["readme_url"],
            "fetched_at": provenance["fetched_at"],
            "main_head_sha_at_fetch": provenance["main_head_sha_at_fetch"],
            "snapshot_sha256": provenance["readme_sha256"],
            "snapshot_sha256_prefix16": provenance["readme_sha256"][:16],
            "used_text_sha256": sha,
            "used_text_source": source,
            "fetch_attempt_note": fetch_note,
            "dir_listing_status": provenance["dir_listing"],
        },
        "inventory": {
            "status": parsed["status"],
            "degraded": parsed["degraded"],
            "backends_present": parsed["backends_present"],
            "gpu_targets_present": parsed["gpu_targets_present"],
            "facade_mentioned": parsed["facade_mentioned"],
            "kernelbackend_kda_mentioned": parsed["kernelbackend_kda_mentioned"],
            "table_row_count": len(parsed["table_rows"]),
            "table_families": [r["family"] for r in parsed["table_rows"]],
            "implementation_files": parsed["implementation_files"],
            "signature_clue": parsed["signature_clue"],
            "signature_note": parsed["signature_note"],
            "dir_listing": dir_listing,
        },
        "coverage": coverage,
        "expected_entries": EXPECTED_ENTRIES,
        "smoke": smoke,
        "claims_boundary": "清单覆盖只说明「期望维度在上游文本中有据」；冒烟只验框架自一致；AMD 性能与上游正确率均未测，待 Mentor 定版 commit/仓与 AMD 算力。",
    }

    out = REPO_ROOT / "results" / "demo.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(demo, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    print(f"coverage={coverage.get('coverage_ratio')} smoke_all_pass={smoke['all_pass']} "
          f"({smoke['passed']}/{smoke['op_count']}) source={source}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
