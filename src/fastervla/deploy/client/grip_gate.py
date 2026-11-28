"""Edge-triggered arm hold until measured gripper catches ref open/close.

Place failure on accelerated policies: ref opens and withdraws together, while
the physical gripper needs ~0.3–0.5 s → ball is flung.

Design:
- Trigger only on closed→open / open→close *edges* (not level) so seek is free.
- While holding open, command body+arm to **measured** each tick (active brake);
  a frozen command snapshot still allows ~20 mm inertial overshoot into leave.
- Default: ``protect_open=True``, ``protect_close=False``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fastervla.deploy.client.io.layout import COMMAND_INDICES


@dataclass
class GripGateConfig:
    enable: bool = False
    # command21[..., 20] > threshold ⇒ closed (matches ball_cycles.GRIP_CLOSED).
    closed_threshold: float = -0.39
    # After open edge: release once measured grip ≤ this (more open).
    # -0.65 ≈ mostly open (full open ~-0.785); -0.55 was still early for drop.
    open_ready: float = -0.65
    close_ready: float = -0.20
    max_hold_s: float = 0.80
    # Minimum hold after open edge even if meas already ready (settle).
    min_open_hold_s: float = 0.12
    protect_open: bool = True
    protect_close: bool = False
    # Ref must cross threshold by this margin to count as an edge (anti-chatter).
    edge_hysteresis: float = 0.06
    right_only: bool = True


@dataclass
class GripGateStatus:
    holding: bool = False
    mode: str = "none"  # none | open | close | timeout
    hold_s: float = 0.0


class GripGate:
    """Post-tracker arm hold gated on right-gripper *edges*."""

    ARM_SLICE = slice(5, 19)
    BODY_SLICE = slice(0, 5)
    GRIP_R = 20

    def __init__(self, config: GripGateConfig | None = None) -> None:
        self.config = config or GripGateConfig()
        self._mode: str | None = None
        self._t0: float | None = None
        self._prev_ref_closed: bool | None = None
        self.last = GripGateStatus()

    @property
    def holding(self) -> bool:
        return bool(self.last.holding)

    def reset(self) -> None:
        self._mode = None
        self._t0 = None
        self.last = GripGateStatus()

    def apply(
        self,
        command21: np.ndarray,
        *,
        reference21: np.ndarray,
        measured24: np.ndarray,
        now: float,
    ) -> np.ndarray:
        """Return command21 with body+arm possibly held; grippers follow cmd."""
        out = np.asarray(command21, dtype=np.float64).reshape(-1).copy()
        if out.shape[0] != 21:
            raise ValueError(f"command21 must be length 21, got {out.shape}")
        cfg = self.config
        if not cfg.enable:
            self._mode = None
            self._t0 = None
            self._prev_ref_closed = None
            self.last = GripGateStatus()
            return out

        ref = np.asarray(reference21, dtype=np.float64).reshape(-1)
        meas = np.asarray(measured24, dtype=np.float64).reshape(-1)
        if ref.shape[0] != 21:
            raise ValueError(f"reference21 must be length 21, got {ref.shape}")
        if meas.shape[0] < 24:
            raise ValueError(f"measured24 too short: {meas.shape}")

        thr = float(cfg.closed_threshold)
        hyst = max(0.0, float(cfg.edge_hysteresis))
        g_ref = float(ref[self.GRIP_R])
        g_meas = float(meas[int(COMMAND_INDICES[self.GRIP_R])])
        # Hysteresis bands for edge classification of *current* ref.
        ref_closed = g_ref > thr
        ref_open_edge_ok = g_ref < (thr - hyst)  # firmly open
        ref_close_edge_ok = g_ref > (thr + hyst)  # firmly closed
        open_ready = g_meas <= float(cfg.open_ready)
        close_ready = g_meas >= float(cfg.close_ready)
        meas21 = meas[COMMAND_INDICES]

        edge: str | None = None
        if self._prev_ref_closed is not None:
            if (
                cfg.protect_open
                and self._prev_ref_closed
                and ref_open_edge_ok
            ):
                edge = "open"
            elif (
                cfg.protect_close
                and (not self._prev_ref_closed)
                and ref_close_edge_ok
            ):
                edge = "close"
        # Update prev with hysteretic state to avoid chatter around thr.
        if ref_open_edge_ok:
            self._prev_ref_closed = False
        elif ref_close_edge_ok:
            self._prev_ref_closed = True
        elif self._prev_ref_closed is None:
            self._prev_ref_closed = ref_closed

        if self._mode is None and edge is not None:
            self._mode = edge
            self._t0 = float(now)

        if self._mode is None:
            self.last = GripGateStatus()
            return out

        t0 = float(now) if self._t0 is None else float(self._t0)
        hold_s = float(now) - t0
        mode = self._mode
        abandoned = (mode == "open" and ref_close_edge_ok) or (
            mode == "close" and ref_open_edge_ok
        )
        if mode == "open":
            ready = open_ready and hold_s >= float(cfg.min_open_hold_s)
        else:
            ready = close_ready

        if ready or abandoned:
            self._clear_hold()
            self.last = GripGateStatus()
            return out

        if hold_s >= float(cfg.max_hold_s):
            self._clear_hold()
            self.last = GripGateStatus(holding=False, mode="timeout", hold_s=hold_s)
            return out

        # Active brake: track measured body+arm so inertia cannot walk away.
        out[self.BODY_SLICE] = np.asarray(meas21[self.BODY_SLICE], dtype=np.float64)
        out[self.ARM_SLICE] = np.asarray(meas21[self.ARM_SLICE], dtype=np.float64)
        self.last = GripGateStatus(holding=True, mode=mode, hold_s=hold_s)
        return out

    def _clear_hold(self) -> None:
        self._mode = None
        self._t0 = None
