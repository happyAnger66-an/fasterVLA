"""Soft-close clamp: stop crushing when measured gripper saturates against an object.

Tube-hold symptom: policy commands grip≈0 (full close) while measured sticks at
≈-0.39 (tube thickness) → ~0.4 rad continuous crush → audible rattle / force.
When ``cmd`` wants more closed than ``meas + slack``, clamp toward measured.
Default off; enable per-side via config (task usually left=tube, right=pick).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fastervla.deploy.client.io.layout import COMMAND_INDICES


@dataclass
class GripSoftConfig:
    enable: bool = False
    # How far cmd may lead measured toward more-closed (rad).
    # Larger → firmer bite; 0.05 felt loose on tube, ~0.12–0.15 preferred.
    close_slack: float = 0.12
    # Engage when measured is already this closed (or more closed). Use a
    # slightly-open threshold so borderline tube contact (−0.45-ish) still clamps.
    contact_threshold: float = -0.55
    # Which command21 grip indices to soften.
    left: bool = True
    right: bool = False


class GripSoft:
    """Post-tracker soft close on selected grippers."""

    GRIP_L = 19
    GRIP_R = 20

    def __init__(self, config: GripSoftConfig | None = None) -> None:
        self.config = config or GripSoftConfig()

    def apply(self, command21: np.ndarray, *, measured24: np.ndarray) -> np.ndarray:
        out = np.asarray(command21, dtype=np.float64).reshape(-1).copy()
        if out.shape[0] != 21:
            raise ValueError(f"command21 must be length 21, got {out.shape}")
        cfg = self.config
        if not cfg.enable:
            return out
        meas = np.asarray(measured24, dtype=np.float64).reshape(-1)
        if meas.shape[0] < 24:
            raise ValueError(f"measured24 too short: {meas.shape}")
        slack = max(0.0, float(cfg.close_slack))
        contact = float(cfg.contact_threshold)
        sides: list[int] = []
        if cfg.left:
            sides.append(self.GRIP_L)
        if cfg.right:
            sides.append(self.GRIP_R)
        for gi in sides:
            g_cmd = float(out[gi])
            g_meas = float(meas[int(COMMAND_INDICES[gi])])
            if g_meas < contact:
                continue  # not in contact yet; allow free close
            # More closed = larger algebraic value. Cap cmd ≤ meas + slack.
            cap = g_meas + slack
            if g_cmd > cap:
                out[gi] = cap
        return out
