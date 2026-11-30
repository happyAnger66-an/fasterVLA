"""模块: fastervla.training.resample.velocity_skip
功能: 按 Δt=1/H 与关节速度上限，连续 H 次单步最远合法跳，组出未来 action chunk 下标。
"""

from __future__ import annotations

import numpy as np
import pytest

from fastervla.training.resample.velocity_skip import (
    build_skip_chunk,
    build_skip_chunk_indices,
    chord_error,
    farthest_legal_index,
    gripper_no_skip_mask,
    is_legal_jump,
    path_metrics,
)


# 用例: Δt 缺省为 1/H
# 参数: H 是 horizon；用恒速轨迹验证默认 dt 与显式 1/H 得到同一组下标
@pytest.mark.parametrize("horizon", [5, 10, 30])
def test_default_dt_is_one_over_horizon(
    constant_speed_traj: np.ndarray, horizon: int
) -> None:
    v_lim = np.asarray([3.0, 3.0, 3.0], dtype=np.float64)
    h0 = 0
    with_default = build_skip_chunk_indices(
        constant_speed_traj, h0=h0, horizon=horizon, v_lim=v_lim
    )
    with_explicit = build_skip_chunk_indices(
        constant_speed_traj,
        h0=h0,
        horizon=horizon,
        v_lim=v_lim,
        dt=1.0 / horizon,
    )
    np.testing.assert_array_equal(with_default, with_explicit)


# 用例: 单关节上，最远合法跳刚好卡在 v_lim * dt 允许的最大跨度
# 参数: 无；q[i]=i，dt=0.1，v_lim=20 → |Δq|/dt=k/0.1≤20 → 最大跨度 k=2
def test_farthest_legal_index_respects_single_joint_limit() -> None:
    q = np.arange(20, dtype=np.float64)[:, None]
    dt = 0.1
    v_lim = np.asarray([20.0], dtype=np.float64)
    assert farthest_legal_index(q, a=0, v_lim=v_lim, dt=dt) == 2
    assert is_legal_jump(q[0], q[2], dt=dt, v_lim=v_lim)
    assert not is_legal_jump(q[0], q[3], dt=dt, v_lim=v_lim)


# 用例: 多关节必须全部满足；瓶颈关节决定最远跳
# 参数: 无；j0/j1 很松，j2 只允许跨 2 帧
def test_all_joints_must_satisfy_for_jump_to_be_legal() -> None:
    t = 30
    delta = np.asarray([0.10, 0.05, 0.02], dtype=np.float64)
    q = np.arange(t, dtype=np.float64)[:, None] * delta
    dt = 0.1
    # k 帧速度 = k * delta / dt；k=2 → [2.0, 1.0, 0.4]，k=3 → [3.0, 1.5, 0.6]
    v_lim = np.asarray([10.0, 10.0, 0.4], dtype=np.float64)
    assert farthest_legal_index(q, a=0, v_lim=v_lim, dt=dt) == 2
    assert is_legal_jump(q[0], q[2], dt=dt, v_lim=v_lim)
    assert not is_legal_jump(q[0], q[3], dt=dt, v_lim=v_lim)


# 用例: 连续 H 次最远跳，返回长度 H 且在未贴末尾时严格递增
# 参数: 紧 v_lim 使每跳跨 1 帧，避免撞上轨迹终点
def test_build_skip_chunk_indices_length_and_monotonic(
    constant_speed_traj: np.ndarray,
) -> None:
    horizon = 5
    dt = 1.0 / horizon
    # 每帧 delta=[0.1,0.05,0.02]；跨 1 帧速度 = delta/dt
    # 设 v_lim 刚好只允许 k=1
    one_step_vel = np.asarray([0.1, 0.05, 0.02], dtype=np.float64) / dt
    v_lim = one_step_vel.copy()
    indices = build_skip_chunk_indices(
        constant_speed_traj, h0=0, horizon=horizon, v_lim=v_lim, dt=dt
    )
    assert indices.shape == (horizon,)
    assert indices.dtype.kind in "iu"
    np.testing.assert_array_equal(indices, np.asarray([1, 2, 3, 4, 5]))


# 用例: hx(=最后一跳下标) 是约束下本 chunk 能到的最远点
# 参数: 无；每跳固定跨 2 帧，H=5 → hx=10
def test_hx_is_farthest_under_constraint() -> None:
    q = np.arange(40, dtype=np.float64)[:, None]
    horizon = 5
    dt = 1.0 / horizon
    # k/dt <= v，要 max k=2 → v = 2/dt = 2*horizon
    v_lim = np.asarray([2.0 * horizon], dtype=np.float64)
    indices = build_skip_chunk_indices(q, h0=0, horizon=horizon, v_lim=v_lim, dt=dt)
    np.testing.assert_array_equal(indices, np.asarray([2, 4, 6, 8, 10]))
    assert int(indices[-1]) == 10


# 用例: 收紧 v_lim 后平均跨度不增
# 参数: constant_speed_traj；比较宽松与收紧上限
def test_lower_velocity_limit_reduces_average_span(
    constant_speed_traj: np.ndarray,
) -> None:
    horizon = 10
    dt = 1.0 / horizon
    base = np.asarray([2.0, 2.0, 2.0], dtype=np.float64)
    wide = build_skip_chunk_indices(
        constant_speed_traj, h0=0, horizon=horizon, v_lim=base, dt=dt
    )
    tight = build_skip_chunk_indices(
        constant_speed_traj, h0=0, horizon=horizon, v_lim=0.5 * base, dt=dt
    )

    def mean_span(idx: np.ndarray) -> float:
        prev = np.concatenate([[0], idx[:-1].astype(np.float64)])
        return float(np.mean(idx.astype(np.float64) - prev))

    assert mean_span(tight) <= mean_span(wide)


# 用例: 关闭跳帧时下标等于连续未来 H 步
# 参数: skip_frames=False 应得到 h0+1 … h0+H
def test_consecutive_mode_matches_dense_horizon(
    constant_speed_traj: np.ndarray,
) -> None:
    h0 = 3
    horizon = 7
    v_lim = np.asarray([1.0, 1.0, 1.0], dtype=np.float64)
    indices = build_skip_chunk_indices(
        constant_speed_traj,
        h0=h0,
        horizon=horizon,
        v_lim=v_lim,
        skip_frames=False,
    )
    np.testing.assert_array_equal(
        indices, np.arange(h0 + 1, h0 + 1 + horizon, dtype=indices.dtype)
    )


# 用例: 轨迹末尾不够远跳时，下标不超过最后一帧，且可在终点重复
# 参数: 短轨迹；h0 靠近结尾；v_lim 很大
def test_near_episode_end_clamps_to_last_frame() -> None:
    q = np.linspace(0.0, 1.0, 6)[:, None]
    horizon = 5
    h0 = 3
    v_lim = np.asarray([100.0], dtype=np.float64)
    indices = build_skip_chunk_indices(
        q, h0=h0, horizon=horizon, v_lim=v_lim, dt=1.0 / horizon
    )
    assert indices.shape == (horizon,)
    assert int(indices.max()) == len(q) - 1
    assert int(indices[0]) > h0
    assert np.all(indices >= h0)


# 用例: 连相邻帧都超速时仍至少前进 1 帧（fallback），避免卡死
# 参数: 无；v_lim 极小，相邻帧也不合法
def test_fallback_advances_one_frame_when_even_neighbor_illegal() -> None:
    q = np.arange(10, dtype=np.float64)[:, None] * 10.0
    horizon = 3
    dt = 1.0 / horizon
    v_lim = np.asarray([1e-9], dtype=np.float64)
    indices = build_skip_chunk_indices(q, h0=0, horizon=horizon, v_lim=v_lim, dt=dt)
    np.testing.assert_array_equal(indices, np.asarray([1, 2, 3]))


# 用例: build_skip_chunk 按选出的下标取 q 行，形状 [H, D]
# 参数: constant_speed_traj
def test_build_skip_chunk_gathers_joint_rows(
    constant_speed_traj: np.ndarray,
) -> None:
    horizon = 6
    v_lim = np.asarray([3.0, 3.0, 3.0], dtype=np.float64)
    indices = build_skip_chunk_indices(
        constant_speed_traj, h0=0, horizon=horizon, v_lim=v_lim
    )
    chunk = build_skip_chunk(
        constant_speed_traj, h0=0, horizon=horizon, v_lim=v_lim
    )
    assert chunk.shape == (horizon, constant_speed_traj.shape[1])
    np.testing.assert_allclose(chunk, constant_speed_traj[indices])


# 用例: close 只护抓；any/open 护放；open 可非对称加长 pre（防扔飞）
# 参数: 帧 10 处 gripper 0→1（close）；帧 15 处 1→0（open）；window=2
def test_gripper_no_skip_mask_dilates_events() -> None:
    q = np.zeros((20, 2), dtype=np.float64)
    q[10:15, 1] = 1.0
    mask = gripper_no_skip_mask(q, grip_dims=[1], delta=0.02, window_frames=2, mode="close")
    assert not mask[7]
    assert bool(np.all(mask[8:13]))
    assert not mask[15]
    mask_any = gripper_no_skip_mask(q, grip_dims=[1], delta=0.02, window_frames=2, mode="any")
    assert bool(mask_any[15])
    # open_pre=4 → [11,17] around open@15; close still ±2 around 10 → [8,12]
    mask_rel = gripper_no_skip_mask(
        q,
        grip_dims=[1],
        delta=0.02,
        window_frames=2,
        mode="any",
        close_window_frames=2,
        open_pre_frames=4,
        open_post_frames=2,
    )
    assert bool(np.all(mask_rel[8:13]))  # close band
    assert bool(np.all(mask_rel[11:18]))  # open pre+post
    assert not mask_rel[7]
    assert not mask_rel[18]


# 用例: 宽松 v_lim 下，夹爪保护区不可被跨过；无保护时可一步跳过该带
# 参数: 臂关节匀速；帧 8 夹爪闭合；window=2 → [6,10] 保护区
def test_no_skip_mask_forces_dense_through_gripper_window() -> None:
    t = 40
    q = np.zeros((t, 2), dtype=np.float64)
    q[:, 0] = np.arange(t, dtype=np.float64) * 0.01
    q[8:, 1] = 1.0  # gripper close event at frame 8
    horizon = 8
    dt = 1.0 / horizon
    # Very loose arm limit → without mask would jump far each step.
    v_lim = np.asarray([100.0, np.inf], dtype=np.float64)
    mask = gripper_no_skip_mask(q, grip_dims=[1], delta=0.02, window_frames=2)
    assert bool(np.any(mask))

    free = build_skip_chunk_indices(q, h0=0, horizon=horizon, v_lim=v_lim, dt=dt)
    protected = build_skip_chunk_indices(
        q, h0=0, horizon=horizon, v_lim=v_lim, dt=dt, no_skip_mask=mask
    )

    def skips_over_protect(indices: np.ndarray) -> bool:
        prev = 0
        for b in indices.tolist():
            if int(b) > prev + 1 and bool(np.any(mask[prev + 1 : int(b)])):
                return True
            prev = int(b)
        return False

    assert skips_over_protect(free)
    assert not skips_over_protect(protected)
    # Protected path must actually enter the band (dense walk), not stop before it.
    assert any(mask[int(i)] for i in protected.tolist())


# 用例: 弦误差在直线轨迹上为 0，在折线中间点远离弦时 > 0
def test_chord_error_zero_on_line_positive_on_corner() -> None:
    q = np.zeros((5, 1), dtype=np.float64)
    q[:, 0] = [0.0, 1.0, 2.0, 3.0, 4.0]
    assert chord_error(q, 0, 4) == 0.0
    q2 = q.copy()
    q2[2, 0] = 10.0
    assert chord_error(q2, 0, 4) > 1.0


# 用例: 恒速下 DP 与 greedy 到达同一最远点（无误差/加速度约束）
def test_dp_matches_greedy_span_on_constant_speed() -> None:
    q = np.arange(40, dtype=np.float64)[:, None]
    horizon = 5
    dt = 1.0 / horizon
    v_lim = np.asarray([2.0 * horizon], dtype=np.float64)
    g = build_skip_chunk_indices(q, h0=0, horizon=horizon, v_lim=v_lim, dt=dt, algo="greedy")
    d = build_skip_chunk_indices(
        q, h0=0, horizon=horizon, v_lim=v_lim, dt=dt, algo="dp", max_jump=8
    )
    assert int(d[-1]) >= int(g[-1])
    np.testing.assert_array_equal(g, np.asarray([2, 4, 6, 8, 10]))


# 用例: 紧 ε 禁止大切弦；DP 不会选误差超限的跳
def test_dp_respects_chord_eps() -> None:
    q = np.zeros((20, 1), dtype=np.float64)
    q[:, 0] = np.arange(20, dtype=np.float64)
    q[5, 0] = 50.0  # spike → long chord over it has huge err
    horizon = 4
    dt = 1.0 / horizon
    v_lim = np.asarray([100.0], dtype=np.float64)
    idx = build_skip_chunk_indices(
        q, h0=0, horizon=horizon, v_lim=v_lim, dt=dt, algo="dp", max_jump=10, eps=0.5
    )
    prev = 0
    for b in idx.tolist():
        assert chord_error(q, prev, int(b)) <= 0.5 + 1e-9
        prev = int(b)
    m = path_metrics(q, idx, h0=0, dt=dt)
    assert m["err_max"] <= 0.5 + 1e-9
