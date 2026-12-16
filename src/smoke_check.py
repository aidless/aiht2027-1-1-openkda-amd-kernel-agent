"""非 AMD 环境的离线冒烟框架（课题 1.1）：numpy 参考实现复算误差并落盘。

边界（写死在输出里，防误读）：
- 这里比较的是「候选复算 vs 参考实现」的自一致性，验证框架本身；
- 不调用任何上游 kernel，不判 AMD 性能、不判上游正确率；
- 输入由固定种子生成，重复运行误差记录逐位可复现。

每个冒烟算子标注 inventory_entry_id（与 interface_inventory 期望清单条目对应）：
无上游对应条目者 inventory_entry_id=None 并注明仅框架冒烟。
"""

from __future__ import annotations

import json
import numpy as np

SEED = 20261216
TOL = 1e-9  # float64 不同计算路径的绝对误差容差


def _inputs(rng: np.random.Generator) -> dict[str, np.ndarray]:
    return {
        "a": rng.standard_normal((6, 8)),
        "b": rng.standard_normal((8, 5)),
        "x": rng.standard_normal((4, 16)),
        "w": rng.standard_normal((16,)),
        "bias": rng.standard_normal((16,)),
    }


# ---- 参考实现（ref）与独立复算路径（cand）----


def ref_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a @ b


def cand_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """逐元三重循环复算（与 BLAS 路径不同的累加顺序）。"""
    out = np.zeros((a.shape[0], b.shape[1]))
    for i in range(a.shape[0]):
        for j in range(b.shape[1]):
            s = 0.0
            for k in range(a.shape[1]):
                s += a[i, k] * b[k, j]
            out[i, j] = s
    return out


def ref_softmax(x: np.ndarray) -> np.ndarray:
    return np.exp(x) / np.exp(x).sum(axis=-1, keepdims=True)


def cand_softmax(x: np.ndarray) -> np.ndarray:
    """减最大值后计算（数值稳定路径）。"""
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def ref_rmsnorm(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps) * w


def cand_rmsnorm(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    out = np.empty_like(x)
    for i in range(x.shape[0]):
        ss = 0.0
        for v in x[i]:
            ss += float(v) * float(v)
        scale = 1.0 / np.sqrt(ss / x.shape[1] + eps)
        for j in range(x.shape[1]):
            out[i, j] = x[i, j] * scale * w[j]
    return out


def ref_layernorm(x: np.ndarray, w: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + bias


def cand_layernorm(x: np.ndarray, w: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    out = np.empty_like(x)
    for i in range(x.shape[0]):
        mu = float(x[i].sum()) / x.shape[1]
        var = float(((x[i] - mu) ** 2).sum()) / x.shape[1]
        inv = 1.0 / np.sqrt(var + eps)
        for j in range(x.shape[1]):
            out[i, j] = (x[i, j] - mu) * inv * w[j] + bias[j]
    return out


def run_smoke(seed: int = SEED, tol: float = TOL) -> list[dict]:
    """跑全部冒烟算子，返回误差表（确定性：同种子逐位可复现）。"""
    rng = np.random.default_rng(seed)
    inp = _inputs(rng)
    cases = [
        ("matmul", "family.gemm", "matmul(A[6x8], B[8x5]) -> [6x5]",
         ref_matmul(inp["a"], inp["b"]), cand_matmul(inp["a"], inp["b"])),
        ("softmax", None, "softmax(X[4x16], axis=-1) -> [4x16]",
         ref_softmax(inp["x"]), cand_softmax(inp["x"])),
        ("rmsnorm", "family.norm_scale_shift", "rmsnorm(X[4x16], W[16], eps=1e-6) -> [4x16]",
         ref_rmsnorm(inp["x"], inp["w"]), cand_rmsnorm(inp["x"], inp["w"])),
        ("layernorm", "family.norm_scale_shift", "layernorm(X[4x16], W[16], B[16], eps=1e-5) -> [4x16]",
         ref_layernorm(inp["x"], inp["w"], inp["bias"]), cand_layernorm(inp["x"], inp["w"], inp["bias"])),
    ]
    results: list[dict] = []
    for op_id, inv_ref, signature, ref, cand in cases:
        diff = np.abs(ref - cand)
        max_diff = float(diff.max())
        results.append({
            "op_id": op_id,
            "inventory_entry_id": inv_ref,
            "inventory_note": ("与期望清单条目对应" if inv_ref else "仅框架冒烟，无上游对应条目主张"),
            "signature": signature,
            "output_shape": list(ref.shape),
            "max_abs_diff": max_diff,
            "mean_abs_diff": float(diff.mean()),
            "ref_max_abs": float(np.abs(ref).max()),
            "tol": tol,
            "pass": bool(max_diff <= tol),
        })
    return results


def smoke_summary(seed: int = SEED) -> dict:
    results = run_smoke(seed)
    return {
        "scope": "framework_self_consistency_ref_vs_recount_not_upstream_kernel_not_amd_perf",
        "seed": seed,
        "op_count": len(results),
        "passed": sum(1 for r in results if r["pass"]),
        "all_pass": all(r["pass"] for r in results),
        "results": results,
    }


if __name__ == "__main__":
    print(json.dumps(smoke_summary(), ensure_ascii=False, indent=2))
