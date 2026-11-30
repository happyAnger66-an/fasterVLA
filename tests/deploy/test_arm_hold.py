"""Unit tests for ArmHold tube-hold arm freeze."""

from __future__ import annotations

import numpy as np

from fastervla.deploy.client.arm_hold import ArmHold, ArmHoldConfig
from fastervla.deploy.client.io.layout import COMMAND_INDICES


def _cmd(*, arm_l: float = 0.0, arm_r: float = 0.0, grip_l: float = -0.7) -> np.ndarray:
    q = np.zeros(21, dtype=np.float64)
    q[5:12] = arm_l
    q[12:19] = arm_r
    q[19] = grip_l
    return q


def _meas(*, grip_l: float, arm_l: float = 0.0, arm_r: float = 0.0) -> np.ndarray:
    q = np.zeros(24, dtype=np.float64)
    for j, mi in enumerate(COMMAND_INDICES[5:12]):
        q[int(mi)] = arm_l
    for j, mi in enumerate(COMMAND_INDICES[12:19]):
        q[int(mi)] = arm_r
    q[int(COMMAND_INDICES[19])] = grip_l
    return q


def test_left_closed_brakes_left_arm_only() -> None:
    hold = ArmHold(
        ArmHoldConfig(
            enable=True,
            left=True,
            right=False,
            closed_threshold=-0.55,
            open_release=-0.65,
        )
    )
    out = hold.apply(
        _cmd(arm_l=1.0, arm_r=2.0, grip_l=0.0),
        measured24=_meas(grip_l=-0.40, arm_l=0.3, arm_r=0.9),
    )
    assert hold.holding and hold.last.left
    assert np.allclose(out[5:12], 0.3)
    assert np.allclose(out[12:19], 2.0)  # right free


def test_hysteresis_stays_until_open_release() -> None:
    hold = ArmHold(
        ArmHoldConfig(
            enable=True,
            closed_threshold=-0.55,
            open_release=-0.65,
            left=True,
        )
    )
    hold.apply(_cmd(arm_l=1.0), measured24=_meas(grip_l=-0.40, arm_l=0.2))
    assert hold.holding
    # Between thresholds: stay locked
    out = hold.apply(
        _cmd(arm_l=1.5),
        measured24=_meas(grip_l=-0.60, arm_l=0.25),
    )
    assert hold.holding
    assert np.allclose(out[5:12], 0.25)
    # Firmly open → release
    out2 = hold.apply(
        _cmd(arm_l=1.5),
        measured24=_meas(grip_l=-0.72, arm_l=0.25),
    )
    assert not hold.holding
    assert np.allclose(out2[5:12], 1.5)


def test_disabled_passthrough() -> None:
    hold = ArmHold(ArmHoldConfig(enable=False, left=True))
    out = hold.apply(
        _cmd(arm_l=1.0),
        measured24=_meas(grip_l=-0.10, arm_l=0.0),
    )
    assert not hold.holding
    assert np.allclose(out[5:12], 1.0)


def test_hold_grip_refuses_policy_open() -> None:
    hold = ArmHold(
        ArmHoldConfig(
            enable=True,
            left=True,
            freeze_arm=True,
            hold_grip=True,
            closed_threshold=-0.55,
            open_release=-0.65,
            hold_grip_latch_max=-0.30,
        )
    )
    # Engage on tube contact
    out = hold.apply(
        _cmd(arm_l=1.0, grip_l=-0.30),
        measured24=_meas(grip_l=-0.48, arm_l=0.2),
        now=1.0,
    )
    assert hold.holding
    assert abs(out[19] - (-0.48)) < 1e-6
    # Policy opens hard — pin stays on latch
    out2 = hold.apply(
        _cmd(arm_l=1.5, grip_l=-0.78),
        measured24=_meas(grip_l=-0.50, arm_l=0.2),
        now=1.1,
    )
    assert hold.holding
    assert abs(out2[19] - (-0.48)) < 1e-6


def test_hold_grip_does_not_crush_past_latch_max() -> None:
    hold = ArmHold(
        ArmHoldConfig(
            enable=True,
            left=True,
            freeze_arm=False,
            freeze_arm_settle_s=0.5,
            hold_grip=True,
            closed_threshold=-0.55,
            open_release=-0.65,
            hold_grip_latch_max=-0.30,
        )
    )
    hold.apply(
        _cmd(arm_l=1.0, grip_l=0.0),
        measured24=_meas(grip_l=-0.50, arm_l=0.2),
        now=1.0,
    )
    # Empty crush meas→0 must not raise latch past latch_max
    out = hold.apply(
        _cmd(arm_l=1.0, grip_l=0.0),
        measured24=_meas(grip_l=0.0, arm_l=0.2),
        now=1.2,
    )
    assert out[19] <= -0.30 + 1e-6
    assert out[19] >= -0.50 - 1e-6


def test_hold_grip_without_freeze_arm_keeps_motion() -> None:
    hold = ArmHold(
        ArmHoldConfig(
            enable=True,
            left=True,
            freeze_arm=False,
            hold_grip=True,
            closed_threshold=-0.55,
            open_release=-0.65,
        )
    )
    out = hold.apply(
        _cmd(arm_l=1.0, grip_l=-0.78),
        measured24=_meas(grip_l=-0.45, arm_l=0.2),
        now=1.0,
    )
    assert hold.holding
    assert np.allclose(out[5:12], 1.0)  # arm follows policy
    assert out[19] >= -0.45  # grip latched


def test_engage_delay_then_freezes_arm() -> None:
    """freeze_arm + delay: free during standup, then pin for rest of hold."""
    hold = ArmHold(
        ArmHoldConfig(
            enable=True,
            left=True,
            freeze_arm=True,
            freeze_arm_engage_delay_s=0.80,
            freeze_arm_still_rad_s=0.0,
            hold_grip=False,
            closed_threshold=-0.55,
            open_release=-0.65,
            hold_body=False,
        )
    )
    out0 = hold.apply(
        _cmd(arm_l=1.0, arm_r=2.0, grip_l=-0.78),
        measured24=_meas(grip_l=-0.45, arm_l=0.2, arm_r=0.9),
        now=10.0,
    )
    assert hold.holding
    assert np.allclose(out0[5:12], 1.0)  # still free during delay
    assert np.allclose(out0[12:19], 2.0)
    out1 = hold.apply(
        _cmd(arm_l=1.2, arm_r=2.1, grip_l=-0.78),
        measured24=_meas(grip_l=-0.45, arm_l=0.25, arm_r=0.95),
        now=10.90,
    )
    assert hold.holding
    assert np.allclose(out1[5:12], 0.25)  # pinned after delay
    assert np.allclose(out1[12:19], 2.1)  # right still free


def test_still_gate_waits_until_arm_stops() -> None:
    hold = ArmHold(
        ArmHoldConfig(
            enable=True,
            left=True,
            freeze_arm=True,
            freeze_arm_engage_delay_s=0.20,
            freeze_arm_still_rad_s=0.30,
            freeze_arm_still_s=0.20,
            hold_grip=False,
            closed_threshold=-0.55,
            open_release=-0.65,
        )
    )
    # t=0 engage
    hold.apply(
        _cmd(arm_l=1.0),
        measured24=_meas(grip_l=-0.45, arm_l=0.0),
        now=0.0,
    )
    # t=0.3 past delay but arm moving fast (~2 rad/s)
    out_move = hold.apply(
        _cmd(arm_l=1.0),
        measured24=_meas(grip_l=-0.45, arm_l=0.20),
        now=0.30,
    )
    assert np.allclose(out_move[5:12], 1.0)
    assert not hold.last.frozen_l
    # t=0.5 arm nearly still
    hold.apply(
        _cmd(arm_l=1.0),
        measured24=_meas(grip_l=-0.45, arm_l=0.21),
        now=0.50,
    )
    # t=0.75 still long enough → pin
    out_pin = hold.apply(
        _cmd(arm_l=1.0),
        measured24=_meas(grip_l=-0.45, arm_l=0.22),
        now=0.75,
    )
    assert hold.last.frozen_l
    assert np.allclose(out_pin[5:12], 0.22)


def test_settle_freezes_then_releases_arm() -> None:
    hold = ArmHold(
        ArmHoldConfig(
            enable=True,
            left=True,
            freeze_arm=False,
            freeze_arm_settle_s=0.40,
            hold_grip=True,
            closed_threshold=-0.55,
            open_release=-0.65,
        )
    )
    out0 = hold.apply(
        _cmd(arm_l=1.0, grip_l=-0.78),
        measured24=_meas(grip_l=-0.45, arm_l=0.2),
        now=10.0,
    )
    assert hold.holding
    assert np.allclose(out0[5:12], 0.2)  # settling freeze
    out1 = hold.apply(
        _cmd(arm_l=1.0, grip_l=-0.78),
        measured24=_meas(grip_l=-0.45, arm_l=0.25),
        now=10.50,
    )
    assert hold.holding
    assert np.allclose(out1[5:12], 1.0)  # settle done, arm free
    assert out1[19] >= -0.45
