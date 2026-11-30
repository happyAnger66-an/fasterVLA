"""Unit tests for GripSoft anti-crush clamp."""

from __future__ import annotations

import numpy as np

from fastervla.deploy.client.grip_soft import GripSoft, GripSoftConfig
from fastervla.deploy.client.io.layout import COMMAND_INDICES


def _cmd(grip_l: float = 0.0, grip_r: float = -0.7) -> np.ndarray:
    q = np.zeros(21, dtype=np.float64)
    q[19] = grip_l
    q[20] = grip_r
    return q


def _meas(grip_l: float, grip_r: float = -0.7) -> np.ndarray:
    q = np.zeros(24, dtype=np.float64)
    q[int(COMMAND_INDICES[19])] = grip_l
    q[int(COMMAND_INDICES[20])] = grip_r
    return q


def test_soft_clamps_left_crush_against_tube() -> None:
    soft = GripSoft(
        GripSoftConfig(enable=True, close_slack=0.12, contact_threshold=-0.55, left=True)
    )
    out = soft.apply(_cmd(grip_l=0.0), measured24=_meas(-0.387))
    assert abs(float(out[19]) - (-0.267)) < 1e-9
    assert abs(float(out[20]) - (-0.7)) < 1e-9


def test_clamps_when_meas_near_previous_threshold() -> None:
    """Regress: meas≈-0.45 used to skip soft (threshold -0.45) and crush to 0."""
    soft = GripSoft(
        GripSoftConfig(enable=True, close_slack=0.12, contact_threshold=-0.55, left=True)
    )
    out = soft.apply(_cmd(grip_l=0.0), measured24=_meas(-0.452))
    assert abs(float(out[19]) - (-0.332)) < 1e-9


def test_no_clamp_before_contact() -> None:
    soft = GripSoft(GripSoftConfig(enable=True, contact_threshold=-0.55, left=True))
    out = soft.apply(_cmd(grip_l=-0.10), measured24=_meas(-0.60))
    assert abs(float(out[19]) - (-0.10)) < 1e-9


def test_disabled_passthrough() -> None:
    soft = GripSoft(GripSoftConfig(enable=False))
    cmd = _cmd(grip_l=0.0)
    out = soft.apply(cmd, measured24=_meas(-0.387))
    assert np.allclose(out, cmd)
