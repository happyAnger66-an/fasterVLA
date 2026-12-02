# fasterVLA · h7 部署

目录：`/data/project_r/fastervla`（与老栈 `agibotg2_pi0.5_deploy` **并列**，互不修改）。

机地址：`agi@192.168.247.7`（若本机 Host `h7` 解析不对，直接用该 IP）。

## 共用 / 不共用

| 项 | 说明 |
|---|---|
| 推理服务 | 共用机上 apex websocket **`:8013`（RTC）**；换模型用下方 serve 命令重启，不改 serve 代码 |
| GDK | **共用** `/home/agi/app/gdk`（只读环境变量） |
| Python venv | **本树独立** `.venv`，不碰老栈 `.venv` |
| openpi-client | 首次 bootstrap **复制**到本树 `vendor/openpi-client`（只读源） |

## 一次安装

```bash
cd /data/project_r/fastervla
bash scripts/h7/bootstrap_venv.sh
source scripts/h7/env.sh
```

## 推理（urdf05_all）

```bash
cd /data/project_r/pi05-apex/serve
MODEL=/work/model/urdf05_all PORT=8013 RTC=1 IMAGE_DECODE=gpu \
  bash run_apexinfer_h7.sh
# 等到日志 MODEL_LOADED / SERVER_LISTEN
ss -lntp | grep 8013
```

## 运行（配方 YAML）

```bash
source scripts/h7/env.sh

# 静态 κ1.4 smooth · buffer 6（常用对照）
fastervla-deploy run \
  --config configs/deploy/h7_k1p4_qp_phase_lead2_ctrl_0x4_cw8_b6_grip_smooth.yaml \
  --mode execute --duration-s 90 --tag Murdf05all_k14_smooth

# 静态 κ1.4 smooth · buffer 8（demo 10 球全一次代表）
fastervla-deploy run \
  --config configs/deploy/h7_k1p4_qp_phase_lead2_ctrl_0x4_cw8_b8_grip_smooth.yaml \
  --mode execute --duration-s 90 --tag Murdf05all_k14_smooth_b8

# 静态 κ1.8 soft18
fastervla-deploy run \
  --config configs/deploy/h7_k1p8_qp_phase_lead2_ctrl_0x4_cw8_b6_grip_smooth_soft18.yaml \
  --mode execute --duration-s 90 --tag Murdf05all_k18_soft18

# 动态 κ1.8 damp2（0.85×MC 关节盒）
fastervla-deploy run \
  --config configs/deploy/h7_k1p8_qp_phase_lead2_ctrl_0x4_cw5_b6_grip_smooth_dyn_v3_damp.yaml \
  --mode execute --duration-s 90 --tag Murdf05all_k18_dynv3_damp2
```

`execute` 需 TTY / 现场确认；可用 `CONFIG=... bash scripts/h7/run_execute_example.sh`。

裸连通性冒烟（无 RTC）仍可用 `bash scripts/h7/run_shadow_example.sh`。

h7 默认机参（可用环境变量 / CLI / 配方覆盖）：

- `host=127.0.0.1` `port=8013`
- `robot_aid=G2A0205C800352`
- `sdk_source_ip=192.168.112.212`
- `discovery_uri=http://192.168.112.212:2379`

关节限速：运控 MC（3.3 / 5.0）；动态 damp 用 `retimer.v_max_scale: 0.85`。详见 `docs/deploy-config.md`、`docs/fastervla-exec-impl.html`。

## 从开发机同步代码

```bash
rsync -az --delete \
  --exclude '.venv' --exclude 'results' --exclude '__pycache__' \
  --exclude '.pytest_cache' --exclude 'vendor' \
  ./ agi@192.168.247.7:/data/project_r/fastervla/
```

同步后若只改了 Python，一般不用重跑 bootstrap；依赖变更时再 `bash scripts/h7/bootstrap_venv.sh`。
