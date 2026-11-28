"""Unit tests for edge-triggered GripGate with measured-pose brake."""

from __future__ import annotations

import numpy as np

from fastervla.deploy.client.grip_gate import GripGate, GripGateConfig
from fastervla.deploy.client.io.layout import COMMAND_INDICES


def _cmd(arm: float = 0.0, grip_r: float = 0.0, body: float = 0.0) -> np.ndarray:
    q = np.zeros(21, dtype=np.float64)
    q[0:5] = body
    q[5:19] = arm
    q[20] = grip_r
    return q


def _meas(grip_r: float, arm: float = 0.0, body: float = 0.0) -> np.ndarray:
    q = np.zeros(24, dtype=np.float64)
    # body 0..4, arms via COMMAND_INDICES
    q[0:5] = body
    for j, mi in enumerate(COMMAND_INDICES[5:19]):
        q[int(mi)] = arm
    q[int(COMMAND_INDICES[20])] = grip_r
    return q


def test_open_edge_brakes_to_measured_until_ready() -> None:
    gate = GripGate(
        GripGateConfig(
            enable=True,
            protect_open=True,
            protect_close=False,
            open_ready=-0.65,
            min_open_hold_s=0.05,
            max_hold_s=1.0,
            edge_hysteresis=0.06,
        )
    )
    # seed closed
    gate.apply(
        _cmd(arm=0.5, grip_r=-0.10),
        reference21=_cmd(grip_r=-0.10),
        measured24=_meas(-0.05, arm=0.5),
        now=0.0,
    )
    assert not gate.holding

    # closed → firmly open (below thr-hyst=-0.45)
    out = gate.apply(
        _cmd(arm=1.0, grip_r=-0.70),
        reference21=_cmd(grip_r=-0.70),
        measured24=_meas(-0.05, arm=0.55),
        now=0.1,
    )
    assert gate.holding and gate.last.mode == "open"
    # brakes to measured arm 0.55, not cmd 1.0
    assert np.allclose(out[5:19], 0.55)
    assert out[20] == -0.70

    # still holding; track new measured
    out2 = gate.apply(
        _cmd(arm=2.0, grip_r=-0.70),
        reference21=_cmd(grip_r=-0.70),
        measured24=_meas(-0.20, arm=0.56),
        now=0.2,
    )
    assert gate.holding
    assert np.allclose(out2[5:19], 0.56)

    # meas open enough + min hold
    out3 = gate.apply(
        _cmd(arm=2.0, grip_r=-0.70),
        reference21=_cmd(grip_r=-0.70),
        measured24=_meas(-0.70, arm=0.56),
        now=0.25,
    )
    assert not gate.holding
    assert np.allclose(out3[5:19], 2.0)


def test_level_open_during_seek_does_not_hold() -> None:
    gate = GripGate(
        GripGateConfig(enable=True, protect_open=True, protect_close=False)
    )
    out = gate.apply(
        _cmd(arm=1.0, grip_r=-0.70),
        reference21=_cmd(grip_r=-0.70),
        measured24=_meas(-0.40, arm=1.0),
        now=0.0,
    )
    assert not gate.holding
    out2 = gate.apply(
        _cmd(arm=1.5, grip_r=-0.70),
        reference21=_cmd(grip_r=-0.70),
        measured24=_meas(-0.40, arm=1.5),
        now=0.1,
    )
    assert not gate.holding
    assert np.allclose(out2[5:19], 1.5)


def test_hysteresis_ignores_weak_open_blip() -> None:
    """Ref barely crosses thr (-0.40) but not thr-hyst (-0.45) → no edge."""
    gate = GripGate(
        GripGateConfig(
            enable=True, protect_open=True, edge_hysteresis=0.06, closed_threshold=-0.39
        )
    )
    gate.apply(
        _cmd(grip_r=-0.10),
        reference21=_cmd(grip_r=-0.10),
        measured24=_meas(0.0),
        now=0.0,
    )
    out = gate.apply(
        _cmd(arm=1.0, grip_r=-0.42),
        reference21=_cmd(grip_r=-0.42),
        measured24=_meas(0.0, arm=1.0),
        now=0.1,
    )
    assert not gate.holding


def test_timeout_releases_hold() -> None:
    gate = GripGate(
        GripGateConfig(
            enable=True,
            protect_open=True,
            open_ready=-0.65,
            min_open_hold_s=0.0,
            max_hold_s=0.3,
            edge_hysteresis=0.06,
        )
    )
    gate.apply(
        _cmd(grip_r=-0.10),
        reference21=_cmd(grip_r=-0.10),
        measured24=_meas(0.0),
        now=0.0,
    )
    gate.apply(
        _cmd(arm=1.0, grip_r=-0.70),
        reference21=_cmd(grip_r=-0.70),
        measured24=_meas(0.0, arm=1.0),
        now=0.05,
    )
    assert gate.holding
    out = gate.apply(
        _cmd(arm=3.0, grip_r=-0.70),
        reference21=_cmd(grip_r=-0.70),
        measured24=_meas(0.0, arm=1.0),
        now=0.40,
    )
    assert not gate.holding
    assert gate.last.mode == "timeout"
    assert np.allclose(out[5:19], 3.0)


def test_disabled_passthrough() -> None:
    gate = GripGate(GripGateConfig(enable=False))
    cmd = _cmd(arm=2.0, grip_r=-0.70)
    out = gate.apply(cmd, reference21=cmd, measured24=_meas(0.0), now=0.0)
    assert not gate.holding
    assert np.allclose(out, cmd)
