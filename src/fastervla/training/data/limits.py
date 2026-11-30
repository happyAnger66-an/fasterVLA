"""Load per-joint velocity limits from YAML for training-time frame skip."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Any

import numpy as np
import yaml


@dataclass
class GripperNoSkip:
    """Dense-sample around gripper events; do not velocity-skip through them."""

    dims: list[int] = field(default_factory=lambda: [22, 23])
    delta: float = 0.02
    # Preferred: ±window_frames around each event (deploy contact_window style).
    window_frames: int | None = 8
    # Legacy half-width in seconds; used only when window_frames is None.
    window_s: float | None = None
    # Optional per-event overrides (None → window_frames).
    close_window_frames: int | None = None
    open_window_frames: int | None = None
    # Asymmetric open (None → open_window_frames / window_frames). Larger pre
    # decelerates the arm before release (anti-throw).
    open_pre_frames: int | None = None
    open_post_frames: int | None = None
    # any = deploy contact_mask (close+open); close; open.
    mode: str = "any"
    enabled: bool = True

@dataclass
class JointVelocityLimits:
    joint_names: list[str]
    v_max: np.ndarray
    velocity_scale: float
    ignore_velocity_dims: list[int] = field(default_factory=list)
    gripper_no_skip: GripperNoSkip = field(default_factory=GripperNoSkip)


def load_joint_velocity_limits(path: str | Path) -> JointVelocityLimits:
    path = Path(path)
    with path.open("r", encoding="utf-8") as fp:
        data: dict[str, Any] = yaml.safe_load(fp) or {}

    required = ("joint_names", "v_max", "velocity_scale")
    missing = [key for key in required if key not in data]
    if missing:
        raise KeyError(f"Missing config keys: {missing}")

    joint_names = list(data["joint_names"])
    v_max = np.asarray(data["v_max"], dtype=np.float64).reshape(-1)
    if len(joint_names) != v_max.shape[0]:
        raise ValueError(
            f"joint_names length ({len(joint_names)}) != v_max length ({v_max.shape[0]})"
        )

    ignore = list(data.get("ignore_velocity_dims") or [])
    grip_raw = data.get("gripper_no_skip") or {}
    if not isinstance(grip_raw, dict):
        raise TypeError("gripper_no_skip must be a mapping when present")
    window_frames_raw = grip_raw.get("window_frames", None)
    window_s_raw = grip_raw.get("window_s", None)
    if window_frames_raw is None and window_s_raw is None:
        window_frames_raw = 8
    def _opt_int(key: str) -> int | None:
        raw = grip_raw.get(key, None)
        return None if raw is None else int(raw)

    gripper_no_skip = GripperNoSkip(
        dims=[int(d) for d in grip_raw.get("dims", [22, 23])],
        delta=float(grip_raw.get("delta", 0.02)),
        window_frames=None if window_frames_raw is None else int(window_frames_raw),
        window_s=None if window_s_raw is None else float(window_s_raw),
        close_window_frames=_opt_int("close_window_frames"),
        open_window_frames=_opt_int("open_window_frames"),
        open_pre_frames=_opt_int("open_pre_frames"),
        open_post_frames=_opt_int("open_post_frames"),
        mode=str(grip_raw.get("mode", "any")),
        enabled=bool(grip_raw.get("enabled", True)),
    )
    return JointVelocityLimits(
        joint_names=joint_names,
        v_max=v_max,
        velocity_scale=float(data["velocity_scale"]),
        ignore_velocity_dims=ignore,
        gripper_no_skip=gripper_no_skip,
    )


def effective_v_max(limits: JointVelocityLimits) -> np.ndarray:
    out = np.asarray(limits.v_max, dtype=np.float64) * float(limits.velocity_scale)
    out = out.copy()
    for dim in limits.ignore_velocity_dims:
        out[int(dim)] = np.inf
    return out
