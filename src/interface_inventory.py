"""上游 kda_kernels 接口清单解析器（课题 1.1 最小原型）。

只做一件事：把上游 README 文本（与可选的目录清单 JSON）解析为结构化清单，
并与本仓定义的「期望清单」逐项对齐算覆盖率。铁律：

- 后端枚举、算子族、实现文件名一律以原文出现为准；原文没有的不写、不猜函数签名。
- 取不到上游文本时走降级路径：返回模板 + ``degraded=True``，覆盖率记 ``None``
  （未知，不是 0），并逐项标 ``unverified_no_upstream_text``，不编造符号名。
- 本模块只用标准库。落盘快照见 ``data/upstream/``（含 PROVENANCE.json）。
"""

from __future__ import annotations

import re
from typing import Any

# 解析时只认这些后端词在原文中实际出现才登记（词表是「可登记集合」，不是「必出现承诺」）。
KNOWN_BACKEND_TOKENS = ["CUDA", "Triton", "CuTe DSL", "CUTLASS"]

# 本仓期望清单：由本仓按课题维度定义（后端枚举 / 运行时门面 / 算子族），每条标注来源。
# 匹配词为原文子串（大小写不敏感、全词项 AND）；命中只代表「该维度在上游文本中有据」，
# 不代表该符号是稳定公开 API。
EXPECTED_ENTRIES: list[dict[str, Any]] = [
    {"id": "backend.cuda", "label": "CUDA 后端枚举", "source": "上游 README 正文「may use CUDA, Triton, or CuTe DSL」", "all_of": ["CUDA"]},
    {"id": "backend.triton", "label": "Triton 后端枚举", "source": "同上，正文后端枚举句", "all_of": ["Triton"]},
    {"id": "backend.cutedsl", "label": "CuTe DSL 后端枚举", "source": "同上，正文后端枚举句", "all_of": ["CuTe DSL"]},
    {"id": "facade.sglang_kernels_ops", "label": "运行时门面 sglang.kernels.ops", "source": "上游 README 正文运行时导入约束句", "all_of": ["sglang.kernels.ops"]},
    {"id": "provenance.kernelbackend_kda", "label": "KernelBackend.KDA 来源标记", "source": "上游 README 正文首段来源标记句", "all_of": ["KernelBackend.KDA"]},
    {"id": "family.gemm", "label": "GEMM 算子族", "source": "本仓课题维度：矩阵乘类算子；上游表格 GEMM 行", "all_of": ["GEMM"]},
    {"id": "family.fp8_dispatch", "label": "FP8 小批量分发算子族", "source": "本仓课题维度：低精度分发；上游表格 FP8 行", "all_of": ["FP8"]},
    {"id": "family.norm_scale_shift", "label": "norm / residual-norm scale-shift 算子族", "source": "本仓课题维度：归一化类；上游表格 norm scale-shift 行", "all_of": ["scale-shift"]},
    {"id": "family.conv3d", "label": "Conv3D 算子族", "source": "本仓课题维度：卷积类；上游表格 Conv3D 行", "all_of": ["Conv3D"]},
    {"id": "family.residual_gate_add", "label": "residual-gate add 算子族", "source": "本仓课题维度：门控融合类；上游表格 residual-gate 行", "all_of": ["residual-gate"]},
    {"id": "family.qk_norm_split_rope", "label": "QK-norm split-RoPE 算子族", "source": "本仓课题维度：注意力前处理；上游表格 split-RoPE 行", "all_of": ["split-RoPE"]},
    {"id": "family.attention_decode", "label": "注意力 decode 算子族", "source": "本仓课题维度：注意力解码；上游表格 decode 行", "all_of": ["decode"]},
    {"id": "family.attention_prefill", "label": "注意力 prefill 算子族", "source": "本仓课题维度：注意力预填充；上游表格 prefill 行", "all_of": ["prefill"]},
]

_IMPL_TOKEN_RE = re.compile(r"`([^`]+)`")
_GPU_TARGET_RE = re.compile(r"\bSM\d{2,3}[a-zA-Z]*\b|\bgfx\d+[a-zA-Z]*\b")
_TABLE_ROW_RE = re.compile(r"^\|(.+)\|\s*$")


def _is_separator_row(cells: list[str]) -> bool:
    return all(re.fullmatch(r"[\s:\-]+", c or "-") for c in cells)


def parse_markdown_table(text: str) -> list[dict[str, str]]:
    """解析 README 中的 markdown 表格行（跳过表头与分隔行），返回单元格列表。"""
    rows: list[dict[str, str]] = []
    for line in text.splitlines():
        m = _TABLE_ROW_RE.match(line.strip())
        if not m:
            continue
        cells = [c.strip() for c in m.group(1).split("|")]
        if _is_separator_row(cells):
            continue
        if cells and cells[0].lower() in ("kernel family", "family", "算子族"):
            continue  # 表头
        if len(cells) >= 3:
            rows.append({"family": cells[0], "implementation": cells[1], "provenance": cells[2]})
        elif cells:
            rows.append({"family": cells[0], "implementation": "", "provenance": ""})
    return rows


def extract_implementation_files(text: str) -> list[str]:
    """从反引号 token 中抽实现文件名/目录（.py/.cu/.cuh 结尾或以 / 结尾的目录）。"""
    found: set[str] = set()
    for tok in _IMPL_TOKEN_RE.findall(text):
        tok = tok.strip()
        if tok.endswith((".py", ".cu", ".cuh")) or (tok.endswith("/") and "/" in tok):
            found.add(tok)
    return sorted(found)


def parse_kda_readme(text: str | None) -> dict[str, Any]:
    """把上游 README 文本解析为结构化清单；text 为空走降级模板。"""
    if not text or not text.strip():
        return {
            "degraded": True,
            "status": "unverified_no_upstream_text",
            "backends_present": [],
            "gpu_targets_present": [],
            "table_rows": [],
            "implementation_files": [],
            "facade_mentioned": False,
            "kernelbackend_kda_mentioned": False,
            "signature_clue": None,
            "signature_note": "未取到上游文本：签名一律不登记，留待定版后按原文补录。",
        }
    lowered = text.lower()
    return {
        "degraded": False,
        "status": "parsed_from_upstream_text",
        "backends_present": [t for t in KNOWN_BACKEND_TOKENS if t.lower() in lowered],
        "gpu_targets_present": sorted(set(_GPU_TARGET_RE.findall(text))),
        "table_rows": parse_markdown_table(text),
        "implementation_files": extract_implementation_files(text),
        "facade_mentioned": "sglang.kernels.ops" in text,
        "kernelbackend_kda_mentioned": "KernelBackend.KDA" in text,
        # README 表格不给函数签名：如实记 None，不从文件名反推签名。
        "signature_clue": None,
        "signature_note": "上游 README 表格只有算子族/实现文件/来源三列，未给出函数签名；签名线索缺失，待定版源码核对。",
        "text_chars": len(text),
    }


def parse_github_contents_json(text: str | None) -> dict[str, Any]:
    """解析 GitHub contents API 的目录清单 JSON（list of {name,type,...}）；不可得走降级。"""
    import json

    if not text or not text.strip():
        return {"degraded": True, "status": "unverified_no_dir_listing", "entries": []}
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return {"degraded": True, "status": "unverified_no_dir_listing", "entries": []}
    if not isinstance(data, list):
        # API 错误对象（如 rate limit 的 message）不是清单，如实降级。
        return {"degraded": True, "status": "unverified_no_dir_listing", "entries": [],
                "detail": str(data.get("message", ""))[:200] if isinstance(data, dict) else "unexpected_shape"}
    entries = [
        {"name": e.get("name"), "type": e.get("type"), "size": e.get("size")}
        for e in data if isinstance(e, dict) and e.get("name")
    ]
    return {"degraded": False, "status": "parsed_from_dir_listing", "entries": entries}


def compute_coverage(expected: list[dict[str, Any]], upstream_text: str | None) -> dict[str, Any]:
    """期望清单 vs 上游文本对齐：返回逐项命中/缺失与覆盖率。降级时覆盖率 None。"""
    if not upstream_text or not upstream_text.strip():
        return {
            "degraded": True,
            "expected_total": len(expected),
            "matched": [],
            "missing": [{"id": e["id"], "status": "unverified_no_upstream_text"} for e in expected],
            "coverage_ratio": None,
        }
    lowered = upstream_text.lower()
    matched: list[str] = []
    missing: list[dict[str, Any]] = []
    for entry in expected:
        tokens = [str(t).lower() for t in entry.get("all_of", [])]
        if tokens and all(t in lowered for t in tokens):
            matched.append(entry["id"])
        else:
            missing.append({"id": entry["id"], "label": entry.get("label", ""),
                            "needed_tokens": tokens, "status": "not_present_in_upstream_text"})
    total = len(expected)
    return {
        "degraded": False,
        "expected_total": total,
        "matched_count": len(matched),
        "matched": matched,
        "missing": missing,
        "coverage_ratio": (len(matched) / total) if total else None,
    }
