"""Level-triggered arm freeze while measured gripper stays closed (tube hold).

Soft clamp only limits crush; policy can still swing the holding arm and tip
the tube. While measured grip is closed, optionally brake arm joints to measured.

``hold_grip``: refuse to *open* the held gripper (latch closed floor).
``freeze_arm_settle_s``: freeze arm only for a short window after engage so the
tube can seat, then free the arm for lift while grip stays latched.
``freeze_arm_engage_delay_s`` + still gate: wait after close, then pin only once
the arm has been nearly still (avoids freezing mid tube-standup).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fastervla.deploy.client.io.layout import COMMAND_INDICES


@dataclass
class ArmHoldConfig:
    enable: bool = False
    # Engage when measured grip > closed_threshold (more closed = larger value).
    # Use soft-contact-ish threshold so tube meas≈-0.45 still locks.
    closed_threshold: float = -0.55
    # Release only after meas < open_release (hysteresis vs engage).
    open_release: float = -0.65
    left: bool = True
    right: bool = False
    # Usually False: freezing waist would stall whole torso while seeking.
    hold_body: bool = False
    # Freeze arm joints to measured for the whole hold (can stall mid-lift).
    freeze_arm: bool = True
    # If >0 and freeze_arm is False: freeze arm only this long after engage.
    freeze_arm_settle_s: float = 0.0
    # If >0 and freeze_arm is True: wait this long after engage before freezing
    # (lets tube standup finish), then pin arm for the rest of the hold.
    freeze_arm_engage_delay_s: float = 0.0
    # With freeze_arm: also require measured arm speed below this (rad/s, max
    # joint) for ``freeze_arm_still_s`` before the pin latches. 0 disables.
    freeze_arm_still_rad_s: float = 0.0
    freeze_arm_still_s: float = 0.30
    # While holding: pin grip cmd to latch (no open, no further squeeze-out).
    hold_grip: bool = False
    # During settle, latch may follow more-closed meas up to this (avoid empty crush≈0).
    hold_grip_latch_max: float = -0.30


@dataclass
class ArmHoldStatus:
    holding: bool = False
    left: bool = False
    right: bool = False
    frozen_l: bool = False
    frozen_r: bool = False


class ArmHold:
    """Post-tracker: freeze selected arm(s) / latch grip while grip closed."""

    BODY_SLICE = slice(0, 5)
    ARM_L = slice(5, 12)
    ARM_R = slice(12, 19)
    GRIP_L = 19
    GRIP_R = 20

    def __init__(self, config: ArmHoldConfig | None = None) -> None:
        self.config = config or ArmHoldConfig()
        self._holding_l = False
        self._holding_r = False
        self._frozen_l = False
        self._frozen_r = False
        self._grip_latch_l: float | None = None
        self._grip_latch_r: float | None = None
        self._engage_t_l: float | None = None
        self._engage_t_r: float | None = None
        self._still_t_l: float | None = None
        self._still_t_r: float | None = None
        self._prev_t: float | None = None
        self._prev_meas_l: np.ndarray | None = None
        self._prev_meas_r: np.ndarray | None = None
        self.last = ArmHoldStatus()

    @property
    def holding(self) -> bool:
        return bool(self.last.holding)

    def reset(self) -> None:
        self._holding_l = False
        self._holding_r = False
        self._frozen_l = False
        self._frozen_r = False
        self._grip_latch_l = None
        self._grip_latch_r = None
        self._engage_t_l = None
        self._engage_t_r = None
        self._still_t_l = None
        self._still_t_r = None
        self._prev_t = None
        self._prev_meas_l = None
        self._prev_meas_r = None
        self.last = ArmHoldStatus()

    def apply(
        self,
        command21: np.ndarray,
        *,
        measured24: np.ndarray,
        now: float | None = None,
    ) -> np.ndarray:
        out = np.asarray(command21, dtype=np.float64).reshape(-1).copy()
        if out.shape[0] != 21:
            raise ValueError(f"command21 must be length 21, got {out.shape}")
        cfg = self.config
        if not cfg.enable:
            self.reset()
            return out
        meas = np.asarray(measured24, dtype=np.float64).reshape(-1)
        if meas.shape[0] < 24:
            raise ValueError(f"measured24 too short: {meas.shape}")
        meas21 = meas[COMMAND_INDICES]
        closed_thr = float(cfg.closed_threshold)
        open_rel = float(cfg.open_release)
        if open_rel >= closed_thr:
            raise ValueError("open_release must be < closed_threshold")
        t_now = float(now) if now is not None else 0.0
        settle = max(0.0, float(cfg.freeze_arm_settle_s))
        engage_delay = max(0.0, float(cfg.freeze_arm_engage_delay_s))
        still_rad = max(0.0, float(cfg.freeze_arm_still_rad_s))
        still_need = max(0.0, float(cfg.freeze_arm_still_s))

        dt = None
        if self._prev_t is not None:
            dt = max(1e-3, min(0.2, t_now - float(self._prev_t)))
        speed_l = self._arm_speed(meas21[self.ARM_L], self._prev_meas_l, dt)
        speed_r = self._arm_speed(meas21[self.ARM_R], self._prev_meas_r, dt)

        hold_l = False
        hold_r = False
        if cfg.left:
            was = self._holding_l
            hold_l = self._update_side(
                float(meas[int(COMMAND_INDICES[self.GRIP_L])]),
                was_holding=was,
                closed_thr=closed_thr,
                open_rel=open_rel,
            )
            self._holding_l = hold_l
            if hold_l:
                if not was:
                    self._engage_t_l = t_now
                    self._frozen_l = False
                    self._still_t_l = None
                elapsed = (
                    t_now - float(self._engage_t_l)
                    if self._engage_t_l is not None
                    else 0.0
                )
                in_settle = settle > 0.0 and elapsed < settle
                freeze_now = self._freeze_arm_now(
                    freeze_arm=bool(cfg.freeze_arm),
                    in_settle=in_settle,
                    elapsed=elapsed,
                    engage_delay=engage_delay,
                    already_frozen=self._frozen_l,
                    speed=speed_l,
                    still_rad=still_rad,
                    still_need=still_need,
                    still_t=self._still_t_l,
                    now=t_now,
                    side="l",
                )
                if freeze_now:
                    out[self.ARM_L] = np.asarray(meas21[self.ARM_L], dtype=np.float64)
                    self._frozen_l = True
                if cfg.hold_grip:
                    out[self.GRIP_L] = self._pin_grip(
                        float(meas21[self.GRIP_L]),
                        latch=self._grip_latch_l,
                        closed_thr=closed_thr,
                        latch_max=float(cfg.hold_grip_latch_max),
                        allow_follow=in_settle or bool(cfg.freeze_arm),
                        side="l",
                    )
            else:
                self._grip_latch_l = None
                self._engage_t_l = None
                self._frozen_l = False
                self._still_t_l = None
        else:
            self._holding_l = False
            self._grip_latch_l = None
            self._engage_t_l = None
            self._frozen_l = False
            self._still_t_l = None

        if cfg.right:
            was = self._holding_r
            hold_r = self._update_side(
                float(meas[int(COMMAND_INDICES[self.GRIP_R])]),
                was_holding=was,
                closed_thr=closed_thr,
                open_rel=open_rel,
            )
            self._holding_r = hold_r
            if hold_r:
                if not was:
                    self._engage_t_r = t_now
                    self._frozen_r = False
                    self._still_t_r = None
                elapsed = (
                    t_now - float(self._engage_t_r)
                    if self._engage_t_r is not None
                    else 0.0
                )
                in_settle = settle > 0.0 and elapsed < settle
                freeze_now = self._freeze_arm_now(
                    freeze_arm=bool(cfg.freeze_arm),
                    in_settle=in_settle,
                    elapsed=elapsed,
                    engage_delay=engage_delay,
                    already_frozen=self._frozen_r,
                    speed=speed_r,
                    still_rad=still_rad,
                    still_need=still_need,
                    still_t=self._still_t_r,
                    now=t_now,
                    side="r",
                )
                if freeze_now:
                    out[self.ARM_R] = np.asarray(meas21[self.ARM_R], dtype=np.float64)
                    self._frozen_r = True
                if cfg.hold_grip:
                    out[self.GRIP_R] = self._pin_grip(
                        float(meas21[self.GRIP_R]),
                        latch=self._grip_latch_r,
                        closed_thr=closed_thr,
                        latch_max=float(cfg.hold_grip_latch_max),
                        allow_follow=in_settle or bool(cfg.freeze_arm),
                        side="r",
                    )
            else:
                self._grip_latch_r = None
                self._engage_t_r = None
                self._frozen_r = False
                self._still_t_r = None
        else:
            self._holding_r = False
            self._grip_latch_r = None
            self._engage_t_r = None
            self._frozen_r = False
            self._still_t_r = None

        any_hold = hold_l or hold_r
        freeze_body = bool(cfg.hold_body) and (
            (hold_l and self._frozen_l)
            or (hold_r and self._frozen_r)
            or (
                settle > 0.0
                and not bool(cfg.freeze_arm)
                and (
                    (
                        hold_l
                        and self._engage_t_l is not None
                        and (t_now - float(self._engage_t_l)) < settle
                    )
                    or (
                        hold_r
                        and self._engage_t_r is not None
                        and (t_now - float(self._engage_t_r)) < settle
                    )
                )
            )
        )
        if any_hold and freeze_body:
            out[self.BODY_SLICE] = np.asarray(
                meas21[self.BODY_SLICE], dtype=np.float64
            )

        self._prev_t = t_now
        self._prev_meas_l = np.asarray(meas21[self.ARM_L], dtype=np.float64).copy()
        self._prev_meas_r = np.asarray(meas21[self.ARM_R], dtype=np.float64).copy()
        self.last = ArmHoldStatus(
            holding=any_hold,
            left=hold_l,
            right=hold_r,
            frozen_l=self._frozen_l,
            frozen_r=self._frozen_r,
        )
        return out

    def _freeze_arm_now(
        self,
        *,
        freeze_arm: bool,
        in_settle: bool,
        elapsed: float,
        engage_delay: float,
        already_frozen: bool,
        speed: float | None,
        still_rad: float,
        still_need: float,
        still_t: float | None,
        now: float,
        side: str,
    ) -> bool:
        """Decide whether to pin arm joints this tick."""
        if not freeze_arm:
            return bool(in_settle)
        if already_frozen:
            return True
        if float(elapsed) < float(engage_delay):
            self._set_still_t(side, None)
            return False
        if still_rad > 0.0:
            spd = float("inf") if speed is None else float(speed)
            if spd > still_rad:
                self._set_still_t(side, None)
                return False
            if still_t is None:
                self._set_still_t(side, now)
                return False
            if (now - float(still_t)) < still_need:
                return False
        return True

    def _set_still_t(self, side: str, value: float | None) -> None:
        if side == "l":
            self._still_t_l = value
        else:
            self._still_t_r = value

    @staticmethod
    def _arm_speed(
        meas_arm: np.ndarray,
        prev: np.ndarray | None,
        dt: float | None,
    ) -> float | None:
        if prev is None or dt is None or dt <= 0:
            return None
        return float(np.max(np.abs(np.asarray(meas_arm) - np.asarray(prev)) / dt))

    def _pin_grip(
        self,
        g_meas: float,
        *,
        latch: float | None,
        closed_thr: float,
        latch_max: float,
        allow_follow: bool,
        side: str,
    ) -> float:
        """Pin grip to latch: refuse open; optionally follow seat, never empty-crush."""
        if latch is None:
            latch = max(g_meas, closed_thr)
        elif allow_follow and g_meas > latch and g_meas <= latch_max:
            latch = g_meas
        latch = min(latch, latch_max)
        if side == "l":
            self._grip_latch_l = latch
        else:
            self._grip_latch_r = latch
        return float(latch)

    @staticmethod
    def _update_side(
        g_meas: float,
        *,
        was_holding: bool,
        closed_thr: float,
        open_rel: float,
    ) -> bool:
        if was_holding:
            return g_meas >= open_rel  # stay until firmly open
        return g_meas > closed_thr
