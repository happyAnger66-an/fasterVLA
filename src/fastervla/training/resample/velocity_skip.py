"""Velocity-constrained frame skip for action/state chunks.

The trajectory passed in must be the same field used as the supervision target
(train-time ``BADMINTON651_CHUNK_SOURCE=action|state``): skip on what you learn.

Algorithms:
- ``greedy``: successive farthest velocity-legal jump (legacy).
- ``dp``: discrete DP on original frames — maximize reach, then minimize
  chord error (+ optional accel cost), with optional hard ε / a_lim / max_jump.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

_INF = 1.0e30


def is_legal_jump(
    q_a: np.ndarray,
    q_b: np.ndarray,
    dt: float,
    v_lim: np.ndarray,
) -> bool:
    if dt <= 0.0:
        raise ValueError(f"dt must be positive, got {dt}")
    vel = np.abs(np.asarray(q_b, dtype=np.float64) - np.asarray(q_a, dtype=np.float64)) / dt
    lim = np.asarray(v_lim, dtype=np.float64)
    return bool(np.all(vel <= lim))


def _dilate_events(
    mask: np.ndarray,
    events: np.ndarray,
    *,
    pre: int,
    post: int,
) -> None:
    h = int(mask.shape[0])
    pre_i = max(0, int(pre))
    post_i = max(0, int(post))
    for e in events:
        e_i = int(e)
        mask[max(0, e_i - pre_i) : min(h, e_i + post_i + 1)] = True


def gripper_no_skip_mask(
    q_traj: np.ndarray,
    *,
    grip_dims: Sequence[int],
    delta: float,
    window_frames: int,
    mode: str = "any",
    close_window_frames: int | None = None,
    open_window_frames: int | None = None,
    open_pre_frames: int | None = None,
    open_post_frames: int | None = None,
) -> np.ndarray:
    """Protect frames near gripper events (train-time contact window).

    Aligns with deploy ``contact_mask``: slow / dense around gripper changes so
    grasp and **release** are not velocity-skipped. Badminton convention:
    closed≈0, open≈−0.785 → close when Δg > +delta, open when Δg < −delta.

    ``mode``:
      - ``any`` (default, deploy-style): protect close and open
      - ``close``: grasp only
      - ``open``: release only

    Windows (frames): shared ``window_frames`` is the fallback. Optional
    ``close_window_frames`` / ``open_window_frames`` override per event type.
    Open can be asymmetric via ``open_pre_frames`` / ``open_post_frames``
    (defaults = open window) — use a larger pre-window to decelerate the arm
    before release and avoid throwing the ball.
    """
    q_traj = np.asarray(q_traj, dtype=np.float64)
    if q_traj.ndim == 1:
        q_traj = q_traj[:, None]
    h = int(q_traj.shape[0])
    dims = [int(d) for d in grip_dims if 0 <= int(d) < q_traj.shape[1]]
    if not dims or h < 2 or int(window_frames) < 0:
        return np.zeros(h, dtype=bool)

    g = q_traj[:, dims]
    dg = np.diff(g, axis=0)
    close_step = np.max(dg, axis=1)
    open_step = np.max(-dg, axis=1)
    close_events = np.flatnonzero(close_step > float(delta)) + 1
    open_events = np.flatnonzero(open_step > float(delta)) + 1

    close_w = int(window_frames if close_window_frames is None else close_window_frames)
    open_w = int(window_frames if open_window_frames is None else open_window_frames)
    open_pre = int(open_w if open_pre_frames is None else open_pre_frames)
    open_post = int(open_w if open_post_frames is None else open_post_frames)
    if min(close_w, open_w, open_pre, open_post) < 0:
        raise ValueError("gripper no-skip windows must be >= 0")

    mode_l = str(mode).strip().lower()
    mask = np.zeros(h, dtype=bool)
    if mode_l in ("close", "any"):
        _dilate_events(mask, close_events, pre=close_w, post=close_w)
    if mode_l in ("open", "any"):
        _dilate_events(mask, open_events, pre=open_pre, post=open_post)
    if mode_l not in ("close", "open", "any"):
        raise ValueError(f"gripper no-skip mode must be close|open|any, got {mode!r}")
    return mask


def chord_error(
    q_traj: np.ndarray,
    a: int,
    b: int,
) -> float:
    """Max ∞-norm deviation of interior frames from the a→b chord (frame-linear)."""
    q_traj = np.asarray(q_traj, dtype=np.float64)
    a = int(a)
    b = int(b)
    if b <= a + 1:
        return 0.0
    qa = q_traj[a]
    qb = q_traj[b]
    m = np.arange(a + 1, b, dtype=np.int64)
    alpha = ((m - a) / float(b - a))[:, None]
    diff = q_traj[m] - (qa + alpha * (qb - qa))
    return float(np.max(np.abs(diff)))


def path_metrics(
    q_traj: np.ndarray,
    indices: np.ndarray,
    *,
    h0: int,
    dt: float,
) -> dict[str, float]:
    """Evaluate a skip path: span, chord errs, jump lengths, accel peaks."""
    q_traj = np.asarray(q_traj, dtype=np.float64)
    idx = np.asarray(indices, dtype=np.int64)
    if idx.size == 0:
        return {
            "span": 0.0,
            "err_max": 0.0,
            "err_mean": 0.0,
            "jump_max": 0.0,
            "jump_mean": 0.0,
            "acc_peak": 0.0,
        }
    prev = int(h0)
    errs: list[float] = []
    jumps: list[int] = []
    dqs: list[np.ndarray] = []
    for b in idx.tolist():
        b = int(b)
        errs.append(chord_error(q_traj, prev, b))
        jumps.append(b - prev)
        dqs.append(q_traj[b] - q_traj[prev])
        prev = b
    acc_peak = 0.0
    if len(dqs) >= 2 and dt > 0.0:
        for k in range(1, len(dqs)):
            acc = np.abs(dqs[k] - dqs[k - 1]) / (dt * dt)
            acc_peak = max(acc_peak, float(np.max(acc)))
    return {
        "span": float(int(idx[-1]) - int(h0)),
        "err_max": float(max(errs) if errs else 0.0),
        "err_mean": float(np.mean(errs) if errs else 0.0),
        "jump_max": float(max(jumps) if jumps else 0.0),
        "jump_mean": float(np.mean(jumps) if jumps else 0.0),
        "acc_peak": acc_peak,
    }


def farthest_legal_index(
    q_traj: np.ndarray,
    a: int,
    v_lim: np.ndarray,
    dt: float,
    end: int | None = None,
    no_skip_mask: np.ndarray | None = None,
    max_jump: int | None = None,
) -> int:
    """Return farthest index b > a that is velocity-legal; else min(a+1, end)."""
    q_traj = np.asarray(q_traj, dtype=np.float64)
    if q_traj.ndim == 1:
        q_traj = q_traj[:, None]
    last = int(q_traj.shape[0] - 1) if end is None else int(end)
    a = int(a)
    if a >= last:
        return last

    mask = None if no_skip_mask is None else np.asarray(no_skip_mask, dtype=bool)
    if mask is not None and mask.shape[0] != q_traj.shape[0]:
        raise ValueError(
            f"no_skip_mask length {mask.shape[0]} != traj length {q_traj.shape[0]}"
        )

    far = last if max_jump is None else min(last, a + int(max_jump))
    q_a = q_traj[a]
    for b in range(far, a, -1):
        if mask is not None and b > a + 1 and bool(np.any(mask[a + 1 : b])):
            continue
        if is_legal_jump(q_a, q_traj[b], dt=dt, v_lim=v_lim):
            return b
    return min(a + 1, last)


def _precompute_edges(
    q_traj: np.ndarray,
    *,
    v_lim: np.ndarray,
    dt: float,
    max_jump: int,
    eps: float,
    no_skip_mask: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (legal[W, J+1], err[W, J+1]) for jumps of length L=1..max_jump.

    ``legal[a, L]`` is True if jump a → a+L is allowed (within bounds).
    ``err[a, L]`` is chord error for that jump (inf if illegal / OOB).

    Vectorized over starts for each fixed jump length L (training hot path).
    """
    q = np.asarray(q_traj, dtype=np.float64)
    if q.ndim == 1:
        q = q[:, None]
    w = int(q.shape[0])
    jmax = int(max_jump)
    lim = np.asarray(v_lim, dtype=np.float64)
    eps_f = float(eps)

    legal = np.zeros((w, jmax + 1), dtype=bool)
    err = np.full((w, jmax + 1), _INF, dtype=np.float64)
    legal[:, 0] = True
    err[:, 0] = 0.0
    if w >= 2 and jmax >= 1:
        # L=1 dense fallback: always legal, zero chord error.
        legal[: w - 1, 1] = True
        err[: w - 1, 1] = 0.0

    mask_cum: np.ndarray | None = None
    if no_skip_mask is not None:
        mask = np.asarray(no_skip_mask, dtype=bool).reshape(-1)
        if mask.shape[0] != w:
            raise ValueError(f"no_skip_mask length {mask.shape[0]} != traj length {w}")
        mask_cum = np.cumsum(mask.astype(np.int32))

    for L in range(2, jmax + 1):
        n = w - L
        if n <= 0:
            break
        A = np.arange(n, dtype=np.int64)
        B = A + L
        vel_ok = np.all(np.abs(q[B] - q[A]) <= (lim * dt), axis=1)
        if mask_cum is not None:
            # any(mask[a+1:b]) ↔ cum[b-1] - cum[a] > 0
            vel_ok &= (mask_cum[B - 1] - mask_cum[A]) == 0
        if not bool(np.any(vel_ok)):
            continue
        sel = np.flatnonzero(vel_ok)
        A_s = A[sel]
        B_s = B[sel]
        qa = q[A_s]
        qb = q[B_s]
        ks = np.arange(1, L, dtype=np.int64)
        # interiors (L-1, n_sel, D)
        qm = q[A_s[None, :] + ks[:, None]]
        alpha = (ks.astype(np.float64) / float(L))[:, None, None]
        diff = qm - (qa[None, :, :] + alpha * (qb - qa)[None, :, :])
        e = np.max(np.abs(diff), axis=(0, 2))
        if np.isfinite(eps_f):
            keep = e <= eps_f
            A_s = A_s[keep]
            e = e[keep]
            if A_s.size == 0:
                continue
        legal[A_s, L] = True
        err[A_s, L] = e
    return legal, err


def build_skip_chunk_indices_dp(
    q_traj: np.ndarray,
    h0: int,
    horizon: int,
    v_lim: np.ndarray,
    dt: float | None = None,
    no_skip_mask: np.ndarray | None = None,
    *,
    max_jump: int | None = None,
    eps: float = np.inf,
    a_lim: np.ndarray | float | None = None,
    mu_acc: float = 0.0,
) -> np.ndarray:
    """DP on original frames: max reach, then min Σerr + μ Σ||acc||².

    Without accel terms (``a_lim is None`` and ``mu_acc==0``), state is (step, frame)
    with complexity O(H·W·J). With accel, state keeps last jump length L.
    """
    if horizon <= 0:
        raise ValueError(f"horizon must be positive, got {horizon}")
    q = np.asarray(q_traj, dtype=np.float64)
    if q.ndim == 1:
        q = q[:, None]
    w = int(q.shape[0])
    h0 = int(h0)
    last = w - 1
    if h0 >= last:
        return np.full(horizon, last, dtype=np.int64)
    if dt is None:
        dt = 1.0 / float(horizon)
    dt = float(dt)
    if max_jump is None:
        max_jump = min(32, last - h0)  # practical cap; override via arg/env
    max_jump = max(1, int(max_jump))
    H = int(horizon)
    J = int(max_jump)

    legal, err_tbl = _precompute_edges(
        q, v_lim=v_lim, dt=dt, max_jump=max_jump, eps=eps, no_skip_mask=no_skip_mask
    )

    need_L = a_lim is not None or float(mu_acc) > 0.0
    a_lim_arr: np.ndarray | None = None
    if a_lim is not None:
        a_lim_arr = np.asarray(a_lim, dtype=np.float64)
        if a_lim_arr.ndim == 0:
            a_lim_arr = np.full(q.shape[1], float(a_lim_arr), dtype=np.float64)

    # Two-pass lex DP: (1) max reachable frame after H jumps
    # (2) among paths ending there, min Σerr (+ optional accel cost).
    if not need_L:
        reach = np.zeros((H, w), dtype=bool)
        for L in range(1, J + 1):
            b = h0 + L
            if b > last:
                break
            if legal[h0, L]:
                reach[0, b] = True

        def _expand(prev: np.ndarray) -> np.ndarray:
            cur = np.zeros(w, dtype=bool)
            src = np.flatnonzero(prev)
            if src.size == 0:
                return cur
            for L in range(1, J + 1):
                ok = legal[src, L]
                if not bool(np.any(ok)):
                    continue
                dst = src[ok] + L
                keep = dst <= last
                if bool(np.any(keep)):
                    cur[dst[keep]] = True
            return cur

        for k in range(1, H):
            reach[k] = _expand(reach[k - 1])

        best_i = -1
        for i in range(last, h0, -1):
            if reach[H - 1, i]:
                best_i = i
                break
        if best_i < 0:
            return np.clip(np.arange(h0 + 1, h0 + 1 + H, dtype=np.int64), 0, last)

        can = np.zeros((H, w), dtype=bool)
        can[H - 1, best_i] = True
        for k in range(H - 2, -1, -1):
            nxt = can[k + 1]
            src = np.flatnonzero(reach[k])
            for L in range(1, J + 1):
                ok = legal[src, L]
                if not bool(np.any(ok)):
                    continue
                s2 = src[ok]
                dst = s2 + L
                keep = dst <= last
                if not bool(np.any(keep)):
                    continue
                s2 = s2[keep]
                dst = dst[keep]
                hit = nxt[dst]
                if bool(np.any(hit)):
                    can[k, s2[hit]] = True

        can0 = np.zeros(w, dtype=bool)
        for L in range(1, J + 1):
            b = h0 + L
            if b > last:
                break
            if legal[h0, L] and ((H == 1 and b == best_i) or (H > 1 and can[0, b])):
                can0[b] = True

        cost = np.full((H, w), _INF, dtype=np.float64)
        parent = np.full((H, w), -1, dtype=np.int32)
        for L in range(1, J + 1):
            b = h0 + L
            if b > last:
                break
            if not legal[h0, L] or not can0[b]:
                continue
            if err_tbl[h0, L] < cost[0, b]:
                cost[0, b] = err_tbl[h0, L]
                parent[0, b] = h0
        for k in range(1, H):
            src = np.flatnonzero(cost[k - 1] < _INF)
            for i in src.tolist():
                cprev = float(cost[k - 1, i])
                for L in range(1, J + 1):
                    j = i + L
                    if j > last:
                        break
                    if not legal[i, L] or not can[k, j]:
                        continue
                    cnew = cprev + float(err_tbl[i, L])
                    if cnew < cost[k, j]:
                        cost[k, j] = cnew
                        parent[k, j] = i
        if cost[H - 1, best_i] >= _INF:
            return np.clip(np.arange(h0 + 1, h0 + 1 + H, dtype=np.int64), 0, last)
        indices = np.empty(H, dtype=np.int64)
        i = best_i
        for k in range(H - 1, -1, -1):
            indices[k] = i
            i = int(parent[k, i])
        return indices

    # Accel-aware: state includes last jump length L.
    reach = np.zeros((H, w, J + 1), dtype=bool)
    for L in range(1, J + 1):
        b = h0 + L
        if b > last:
            break
        if legal[h0, L]:
            reach[0, b, L] = True
    inv_dt2 = 1.0 / (dt * dt)
    for k in range(1, H):
        for i in range(h0 + 1, last + 1):
            for Lprev in range(1, J + 1):
                if not reach[k - 1, i, Lprev]:
                    continue
                i_prev = i - Lprev
                dq_old = q[i] - q[i_prev]
                for L in range(1, J + 1):
                    j = i + L
                    if j > last:
                        break
                    if not legal[i, L]:
                        continue
                    dq_new = q[j] - q[i]
                    acc = np.abs(dq_new - dq_old) * inv_dt2
                    if a_lim_arr is not None and bool(np.any(acc > a_lim_arr)):
                        continue
                    reach[k, j, L] = True

    best_i = -1
    for i in range(last, h0, -1):
        if bool(np.any(reach[H - 1, i, 1:])):
            best_i = i
            break
    if best_i < 0:
        return np.clip(np.arange(h0 + 1, h0 + 1 + H, dtype=np.int64), 0, last)

    can = np.zeros((H, w, J + 1), dtype=bool)
    can[H - 1, best_i, :] = reach[H - 1, best_i, :]
    for k in range(H - 2, -1, -1):
        for i in range(h0 + 1, last + 1):
            for Lprev in range(1, J + 1):
                if not reach[k, i, Lprev]:
                    continue
                i_prev = i - Lprev
                dq_old = q[i] - q[i_prev]
                for L in range(1, J + 1):
                    j = i + L
                    if j > last:
                        break
                    if not legal[i, L] or not can[k + 1, j, L]:
                        continue
                    dq_new = q[j] - q[i]
                    acc = np.abs(dq_new - dq_old) * inv_dt2
                    if a_lim_arr is not None and bool(np.any(acc > a_lim_arr)):
                        continue
                    can[k, i, Lprev] = True
                    break

    cost = np.full((H, w, J + 1), _INF, dtype=np.float64)
    parent_i = np.full((H, w, J + 1), -1, dtype=np.int32)
    parent_L = np.full((H, w, J + 1), -1, dtype=np.int32)
    for L in range(1, J + 1):
        b = h0 + L
        if b > last:
            break
        if not legal[h0, L]:
            continue
        ok = (b == best_i) if H == 1 else bool(can[0, b, L])
        if not ok:
            continue
        cost[0, b, L] = err_tbl[h0, L]
        parent_i[0, b, L] = h0
        parent_L[0, b, L] = 0

    for k in range(1, H):
        for i in range(h0 + 1, last + 1):
            for Lprev in range(1, J + 1):
                cprev = cost[k - 1, i, Lprev]
                if cprev >= _INF:
                    continue
                i_prev = i - Lprev
                dq_old = q[i] - q[i_prev]
                for L in range(1, J + 1):
                    j = i + L
                    if j > last:
                        break
                    if not legal[i, L] or not can[k, j, L]:
                        continue
                    dq_new = q[j] - q[i]
                    acc = np.abs(dq_new - dq_old) * inv_dt2
                    if a_lim_arr is not None and bool(np.any(acc > a_lim_arr)):
                        continue
                    acc_cost = float(mu_acc) * float(np.sum(acc * acc)) if mu_acc > 0.0 else 0.0
                    cnew = cprev + err_tbl[i, L] + acc_cost
                    if cnew < cost[k, j, L]:
                        cost[k, j, L] = cnew
                        parent_i[k, j, L] = i
                        parent_L[k, j, L] = Lprev

    best_L = -1
    best_c = _INF
    for L in range(1, J + 1):
        c = cost[H - 1, best_i, L]
        if c < best_c:
            best_c = c
            best_L = L
    if best_L < 0:
        return np.clip(np.arange(h0 + 1, h0 + 1 + H, dtype=np.int64), 0, last)

    indices = np.empty(H, dtype=np.int64)
    i = best_i
    L = best_L
    for k in range(H - 1, -1, -1):
        indices[k] = i
        pi = int(parent_i[k, i, L])
        pL = int(parent_L[k, i, L])
        i, L = pi, pL
    return indices


def build_skip_chunk_indices(
    q_traj: np.ndarray,
    h0: int,
    horizon: int,
    v_lim: np.ndarray,
    dt: float | None = None,
    skip_frames: bool = True,
    no_skip_mask: np.ndarray | None = None,
    *,
    algo: str = "greedy",
    max_jump: int | None = None,
    eps: float = np.inf,
    a_lim: np.ndarray | float | None = None,
    mu_acc: float = 0.0,
) -> np.ndarray:
    """Build H future frame indices via greedy or DP skip."""
    if horizon <= 0:
        raise ValueError(f"horizon must be positive, got {horizon}")
    q_traj = np.asarray(q_traj, dtype=np.float64)
    if q_traj.ndim == 1:
        q_traj = q_traj[:, None]

    if not skip_frames:
        return np.arange(h0 + 1, h0 + 1 + horizon, dtype=np.int64)

    if dt is None:
        dt = 1.0 / float(horizon)

    algo_l = str(algo).strip().lower()
    if algo_l == "dp":
        return build_skip_chunk_indices_dp(
            q_traj,
            h0=h0,
            horizon=horizon,
            v_lim=v_lim,
            dt=dt,
            no_skip_mask=no_skip_mask,
            max_jump=max_jump,
            eps=eps,
            a_lim=a_lim,
            mu_acc=mu_acc,
        )
    if algo_l != "greedy":
        raise ValueError(f"algo must be greedy|dp, got {algo!r}")

    indices = np.empty(horizon, dtype=np.int64)
    a = int(h0)
    last = int(q_traj.shape[0] - 1)
    for k in range(horizon):
        hx = farthest_legal_index(
            q_traj,
            a=a,
            v_lim=v_lim,
            dt=dt,
            end=last,
            no_skip_mask=no_skip_mask,
            max_jump=max_jump,
        )
        indices[k] = hx
        a = hx
    return indices


def build_skip_chunk(
    q_traj: np.ndarray,
    h0: int,
    horizon: int,
    v_lim: np.ndarray,
    dt: float | None = None,
    skip_frames: bool = True,
    no_skip_mask: np.ndarray | None = None,
    *,
    algo: str = "greedy",
    max_jump: int | None = None,
    eps: float = np.inf,
    a_lim: np.ndarray | float | None = None,
    mu_acc: float = 0.0,
) -> np.ndarray:
    """Gather joint rows for the skipped chunk; shape [H, D]."""
    q_traj = np.asarray(q_traj, dtype=np.float64)
    if q_traj.ndim == 1:
        q_traj = q_traj[:, None]
    indices = build_skip_chunk_indices(
        q_traj,
        h0=h0,
        horizon=horizon,
        v_lim=v_lim,
        dt=dt,
        skip_frames=skip_frames,
        no_skip_mask=no_skip_mask,
        algo=algo,
        max_jump=max_jump,
        eps=eps,
        a_lim=a_lim,
        mu_acc=mu_acc,
    )
    return q_traj[indices]
