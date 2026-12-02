# AGENTS.md — fasterVLA

给编码 Agent 的仓库约定。人类向用法见 [README.md](README.md)；架构见 [docs/design.md](docs/design.md)；G2 部署分期见 [docs/deploy-g2-plan.md](docs/deploy-g2-plan.md)；**κ / 约束配置**见 [docs/deploy-config.md](docs/deploy-config.md)；执行栈实现见 [docs/fastervla-exec-impl.html](docs/fastervla-exec-impl.html)；Trace / Metric 见 [docs/trace-design.md](docs/trace-design.md)；机位步骤见 [scripts/h7/README.md](scripts/h7/README.md)。

## 边界

- **训练（可写）**：`src/fastervla/training/**`、`configs/training/**`、`tests/training/**`、本文件与 README。
- **部署（h7 真机已跑通；改栈先测后码）**：
  - **F0–F3（已完成）**：协议 / GDK / openpi_ws / `PlanBuffer` / `UniformRetimer` / `TimeAxisQP` / Lead；h7 execute 常用。
  - **F3 关节限速**：`retimer.v_max_rad_s` / `v_max_scale` 已接线。口径是运控 MC（J1–2=3.3，J3–7=5.0），**不是** identify URDF 的 3.05/3.76/3.35。常量 `G2_ARM_*_V_MAX_RAD_S` 在 `deploy/postprocess/retime.py`。
  - **Trace + 离线分析（本仓闭环）**：`recorder.py`；`deploy/analysis/`；`fastervla-deploy shadow|run|analyze|report|detail`。见 [docs/trace-design.md](docs/trace-design.md)。
  - **F4（已完成；实验路径）**：`LagStateEstimator` + Acados SQP-RTI；默认仍是 Lead。缺 acados → 回退 Lead。见 [docs/acados-mpc-tracker.html](docs/acados-mpc-tracker.html)。
  - **F5（未做）**：在线 `ContactMonitor`；当前接触护栏靠夹爪命令预知窗（L2 κ_c + L3 收 lead）。
  - **当前工作点（2026-11-30）**：模型 `urdf05_all` @ `:8013`；静态常用 κ1.4 smooth / κ1.8 soft18；动态定稿 κ1.8 damp2（`v_max_scale=0.85`）。配方在 `configs/deploy/h7_*.yaml`。
- **禁止改动**：`r-infra/g2_tools/h7_deploy/**`；推理服务只通过机上 `pi05-apex` serve 脚本切换模型，不改 5090 / 不 vendor openpi。
- **不 vendor openpi / 老栈**：训练走 `openpi_jax_backend`；部署算法按新接口重写，可对照老栈行为单测。
- **SSH**：h7 用 `agi@192.168.247.7`（本机 `h7` DNS 可能指错地址）。**不要**远程代启 `--mode execute`（须人在现场）。

## 训练数据流（必须保持）

```text
TrainRecipe YAML
  → load_train_recipe / build_dataset_plan
  → delta_timestamps 长度 = window（名义 k/fps）
  → create_dataset_from_plan 或 FakeDataset
  → VelocitySkipActions（H 次最远合法跳，Δt=1/H）
  → openpi transform + train_step
```

- `skip_frames: false` → 连续 `window[:H]`，与标准 pi05 一致。
- `repo_id: fake` 且 `window > horizon` → **必须**在进 openpi 前 `validate_dataset_plan_for_openpi_fake` 失败。
- 真 LeRobot：`window > horizon`，`limits` 维数 = action 维。

## 开发约定

1. **先测试后编码**（新功能 / 每期 F*）：只提交 `tests/` → 等人 review → 再写实现。
2. **修 bug** 必须带能复现原失败路径的回归测试。
3. 对话可用中文；**提交信息 / PR / 面向上游的说明用英文**（若无上游要求则与现有 commit 风格一致）。
4. 一刀一功能一 commit；不要把无关改动捆进同一笔。
5. 用户可见 CLI / 配方字段变更时，同步改 README（本文件只写 Agent 约束）。

## 常用命令

```bash
# 训练单测（无 GPU）
PYTHONPATH=src python -m pytest tests/training -m "not openpi"

# 部署 / core 单测（应全绿；osqp 未装时相关用例 skip）
PYTHONPATH=src python -m pytest tests/core tests/deploy -q

# dry-run
PYTHONPATH=src python -m fastervla.training.cli train \
  --recipe configs/training/pi05_velocity_skip_debug.yaml \
  --checkpoint-dir /tmp/ckpt --dry-run

# debug 真训（需 openpi venv）
JAX_PLATFORMS=cpu PYTHONPATH=src \
  /path/to/openpi/.venv/bin/python -m fastervla.training.cli train \
  --recipe configs/training/pi05_velocity_skip_debug.yaml \
  --checkpoint-dir /tmp/ckpt
```

入口：`fastervla-train`（训练）、`fastervla-deploy`（部署）。

## 关键文件

| 路径 | 角色 |
|------|------|
| `training/resample/velocity_skip.py` | 跳帧核心 |
| `training/data/limits.py` | 训练侧 YAML `v_max` |
| `training/policy/openpi_bridge.py` | `VelocitySkipConfig` / Actions / 单步协议 |
| `training/cli.py` | 训练 CLI |
| `deploy/recipe.py` | 部署 YAML → CLI 映射（未知键拒绝） |
| `deploy/postprocess/retime.py` | TimeAxisQP + MC `G2_ARM_*_V_MAX` |
| `deploy/client/inference_loop.py` | 异步环 / RTC / 合块门 |
| `configs/deploy/h7_*.yaml` | h7 真机配方 |
| `docs/deploy-config.md` | κ / 约束字段 |
| `docs/fastervla-exec-impl.html` | 执行栈架构 |
| `docs/deploy-g2-plan.md` | G2 硬约束与 F0–F5 |
| `scripts/h7/README.md` | 机位 serve / 跑法 |

## 不要做

- 不要在默认 CI 环境硬依赖 openpi/JAX；烟测标 `@pytest.mark.openpi`。
- 不要把 FakeDataset 当成能提供 `window > H` 的数据源。
- 不要复制一份 openpi 前向/优化器到本仓库。
- 不要改 `g2_tools/h7_deploy` 或 5090 推理服务来「省事对齐」。
- 不要跳过当期测试 review 直接铺 F1+ 实现。
