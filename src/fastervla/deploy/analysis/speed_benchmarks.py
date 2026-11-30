"""Speed benchmarks for daily/detail gap columns.

训练最优：采集训练标杆（ep174，见 daily-2026-11-27）。
实测最优：明细 manifest 里一次成功率够高的跑次中，周期 p50 最短者；
若尚无合格跑次，回落到已知成功工作点。
"""

from __future__ import annotations

from typing import Any

# 采集训练最好数据（松→夹 / 夹→放 / 松→松，秒）
TRAIN_BEST: dict[str, Any] = {
    "name": "训练 ep174",
    "seek": 1.77,
    "carry": 2.07,
    "cycle": 3.97,
    "bpm": 11.9,
    "note": "采集训练标杆",
}

# 尚无合格实测时的回落（2026-11-28 grip3 进桶成功 · cycle 最短）
DEPLOY_BEST_FALLBACK: dict[str, Any] = {
    "name": "实测 123814 grip3",
    "run": "20261128-123814-6947c9-Murdf05g_k10_grip3",
    "seek": 2.37,
    "carry": 1.46,
    "cycle": 3.64,
    "bpm": 10.8,
    "first": 1.0,
    "note": "进桶成功 · 周期最短工作点",
}

# 计入「实测最优」的门槛（n≥4 避免短场偶然；first≥90%）
_MIN_FIRST = 0.9
_MIN_N = 4


def pick_deploy_best(manifest_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Pick deploy-best row: min cycle among high first-try runs."""
    cands: list[dict[str, Any]] = []
    for r in manifest_rows:
        cycle = r.get("cycle")
        first = r.get("first")
        n = r.get("n")
        if cycle is None or first is None or n is None:
            continue
        try:
            cycle_f = float(cycle)
            first_f = float(first)
            n_i = int(n)
        except (TypeError, ValueError):
            continue
        if first_f < _MIN_FIRST or n_i < _MIN_N:
            continue
        if r.get("trace") == "残缺":
            continue
        cands.append(
            {
                "name": f"实测 {str(r.get('run') or '')[9:15]} {r.get('tag') or ''}".strip(),
                "run": r.get("run"),
                "seek": r.get("seek"),
                "carry": r.get("carry"),
                "cycle": cycle_f,
                "bpm": r.get("bpm"),
                "first": first_f,
                "note": "manifest 一次成功率≥90% · 周期最短",
            }
        )
    if not cands:
        return dict(DEPLOY_BEST_FALLBACK)
    return min(cands, key=lambda x: float(x["cycle"]))


def gap_s(current: float | None, ref: float | None) -> dict[str, Any] | None:
    """Return absolute and relative gap (current − ref); None if missing."""
    if current is None or ref is None:
        return None
    try:
        cur_f = float(current)
        ref_f = float(ref)
    except (TypeError, ValueError):
        return None
    if ref_f == 0:
        return None
    d = cur_f - ref_f
    return {"abs": d, "pct": 100.0 * d / ref_f}


def speed_gap_payload(
    *,
    seek: float | None,
    carry: float | None,
    cycle: float | None,
    manifest_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build gap block for one run vs train + deploy best."""
    train = dict(TRAIN_BEST)
    deploy = pick_deploy_best(manifest_rows or [])
    phases = (
        ("seek", "找球", seek),
        ("carry", "搬运", carry),
        ("cycle", "周期", cycle),
    )
    rows = []
    for key, label, cur in phases:
        rows.append(
            {
                "key": key,
                "label": label,
                "current": cur,
                "train": train.get(key),
                "deploy": deploy.get(key),
                "gap_train": gap_s(cur, train.get(key)),  # type: ignore[arg-type]
                "gap_deploy": gap_s(cur, deploy.get(key)),  # type: ignore[arg-type]
            }
        )
    return {"train": train, "deploy": deploy, "rows": rows}
