"""Speed gap benchmarks for daily/detail."""

from __future__ import annotations

from fastervla.deploy.analysis.speed_benchmarks import (
    DEPLOY_BEST_FALLBACK,
    TRAIN_BEST,
    gap_s,
    pick_deploy_best,
    speed_gap_payload,
)


def test_train_best_ep174() -> None:
    assert TRAIN_BEST["seek"] == 1.77
    assert TRAIN_BEST["carry"] == 2.07
    assert TRAIN_BEST["cycle"] == 3.97


def test_gap_slower_and_faster() -> None:
    g = gap_s(2.28, 1.77)
    assert g is not None and g["abs"] > 0 and g["pct"] > 0
    g2 = gap_s(1.48, 2.07)
    assert g2 is not None and g2["abs"] < 0


def test_pick_deploy_best_from_manifest() -> None:
    rows = [
        {
            "run": "20261128-123814-6947c9-Murdf05g_k10_grip3",
            "tag": "Murdf05g_k10_grip3",
            "n": 4,
            "first": 1.0,
            "seek": 2.37,
            "carry": 1.46,
            "cycle": 3.64,
            "bpm": 10.8,
            "trace": "完整",
        },
        {
            "run": "20261128-143038-8f8a00-Murdf05g_k11_grip",
            "tag": "Murdf05g_k11_grip",
            "n": 3,  # below n threshold
            "first": 1.0,
            "seek": 2.28,
            "carry": 1.48,
            "cycle": 3.50,
            "bpm": 10.0,
            "trace": "完整",
        },
        {
            "run": "20261128-142756-6214f7-Murdf05g_k11_grip",
            "tag": "Murdf05g_k11_grip",
            "n": 8,
            "first": 0.875,  # below first_try threshold
            "seek": 3.39,
            "carry": 1.59,
            "cycle": 3.50,
            "bpm": 8.5,
            "trace": "完整",
        },
    ]
    best = pick_deploy_best(rows)
    assert best["cycle"] == 3.64
    assert "123814" in str(best["run"])


def test_pick_deploy_best_fallback() -> None:
    best = pick_deploy_best([])
    assert best["cycle"] == DEPLOY_BEST_FALLBACK["cycle"]


def test_speed_gap_payload() -> None:
    p = speed_gap_payload(seek=2.28, carry=1.48, cycle=3.77, manifest_rows=[])
    assert p["train"]["cycle"] == 3.97
    assert p["rows"][0]["gap_train"]["abs"] > 0  # seek slower than train
    assert p["rows"][1]["gap_train"]["abs"] < 0  # carry faster than train
