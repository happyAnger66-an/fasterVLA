"""Per-run detail site: speed / accuracy / stability + joint & EE curves + 3D EE paths.

``build_detail_site`` writes ``<out>/index.html`` (dropdown over runs) and one
``<out>/runs/<run>.json`` + ``.js`` per run (``.js`` for file:// open; no fetch/CDN).
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from fastervla.deploy.analysis.control_quality import GRIP_CLOSED, _phase_labels, _policy24
from fastervla.deploy.analysis.report import report_run
from fastervla.deploy.client.io.layout import COMMAND_INDICES

# Bundled next to index.html (no CDN). Copied by build_detail_site from repo/docs assets.
PLOTLY_NAME = "plotly-2.35.2.min.js"
PLOTLY_SRC = PLOTLY_NAME

# command21 column → display name (body 0..4 skipped in plots: held at baseline).
_ACTION_COLS: tuple[tuple[int, str], ...] = (
    *[(5 + i, f"arm_l_j{i + 1}") for i in range(7)],
    *[(12 + i, f"arm_r_j{i + 1}") for i in range(7)],
    (19, "grip_l"),
    (20, "grip_r"),
)
_EE_LINKS = ("arm_l_end_link", "arm_r_end_link")
_TRACKER_NAMES = {0: "passthrough", 1: "lead", 2: "mpc", 3: "fallback"}


def _r(a: np.ndarray, nd: int) -> list:
    arr = np.round(np.asarray(a, dtype=np.float64), nd)
    return [None if not np.isfinite(v) else float(v) for v in arr.reshape(-1)]


def _pct(a: np.ndarray, q: float) -> float | None:
    a = np.asarray(a, dtype=np.float64)
    a = a[np.isfinite(a)]
    return float(np.percentile(a, q)) if a.size else None


def _load_ctl(run_dir: Path) -> dict[str, np.ndarray]:
    z = np.load(run_dir / "control_trace.npz", allow_pickle=True)
    return {k: np.asarray(z[k]) for k in z.files}


def _run_log(run_dir: Path) -> list[dict[str, Any]]:
    p = run_dir / "run.log"
    if not p.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def _stability(run_dir: Path, ctl: dict[str, np.ndarray], t: np.ndarray) -> dict[str, Any]:
    bridge_p = run_dir / "robot_bridge_report.json"
    bridge = json.loads(bridge_p.read_text()) if bridge_p.is_file() else {}
    logs = _run_log(run_dir)
    start = next((x for x in logs if x.get("run_start")), {})
    interrupted = any(x.get("interrupted") for x in logs)
    closed = any(x.get("trace_closed") for x in logs)

    stage = ctl.get("stage")
    names = [str(s) for s in ctl.get("stage_names", [])]
    empty_frac = None
    if stage is not None and "buffer_empty_hold" in names:
        empty_frac = float(np.mean(stage == names.index("buffer_empty_hold")))

    trk = ctl.get("tracker_status")
    trk_frac: dict[str, float] = {}
    if trk is not None and trk.size:
        u, c = np.unique(trk, return_counts=True)
        trk_frac = {_TRACKER_NAMES.get(int(k), str(k)): float(v / trk.size) for k, v in zip(u, c)}

    arm = np.asarray(ctl["command21"], dtype=np.float64)[:, 5:19]
    dcmd = np.linalg.norm(np.diff(arm, axis=0), axis=1) if arm.shape[0] > 1 else np.zeros(0)
    imax = int(np.argmax(dcmd)) if dcmd.size else 0

    dur = float(t[-1] - t[0]) if t.size else 0.0
    planned = start.get("duration_s")
    leftovers = sorted(
        p.name for p in run_dir.iterdir() if ".tmp" in p.name or p.name.endswith(".corrupt")
    )
    if any(name.startswith("control_trace") for name in leftovers):
        state = "残缺"
    elif interrupted and not closed and (planned is None or dur < 0.9 * float(planned)):
        state = "手动停止"
    else:
        state = "完整"
    return {
        "empty_cycles": bridge.get("buffer_empty_cycles"),
        "empty_frac": empty_frac,
        "starved_events": bridge.get("starved_events"),
        "trace_drops": bridge.get("trace_drops"),
        "r2r_p50_ms": bridge.get("r2r_p50_ms"),
        "r2r_p95_ms": bridge.get("r2r_p95_ms"),
        "servo_tick_p95_ms": _pct(ctl.get("servo_tick_ms", np.zeros(0)), 95),
        "solve_p50_ms": _pct(ctl.get("tracker_solve_ms", np.zeros(0)), 50),
        "solve_p95_ms": _pct(ctl.get("tracker_solve_ms", np.zeros(0)), 95),
        "tracker_frac": trk_frac,
        "dcmd_p95_rad": _pct(dcmd, 95),
        "dcmd_max_rad": float(dcmd.max()) if dcmd.size else None,
        "dcmd_max_t_s": float(t[imax + 1] - t[0]) if dcmd.size else None,
        "trace_dur_s": dur,
        "planned_dur_s": planned,
        "interrupted": interrupted,
        "trace_state": state,
        "trace_leftovers": leftovers,
    }


def _ee_series(
    meas24: np.ndarray, ref21: np.ndarray, idx: np.ndarray, urdf: str | Path | None
) -> dict[str, Any] | None:
    from fastervla.deploy.analysis.ee_kinematics import load_urdf_fk

    loaded = load_urdf_fk(urdf)
    if loaded is None:
        return None
    fk, names = loaded
    from urdf_fk import fk_batch  # type: ignore

    q_meas = meas24[idx]
    q_ref = _policy24(meas24, ref21)[idx]
    fm = fk_batch(fk, names, q_meas, _EE_LINKS)
    fr = fk_batch(fk, names, q_ref, _EE_LINKS)
    out: dict[str, Any] = {}
    for ee in _EE_LINKS:
        key = "L" if ee.startswith("arm_l") else "R"
        xm = fm[ee]["xyz"] * 1000.0
        xr = fr[ee]["xyz"] * 1000.0
        err = np.linalg.norm(xm - xr, axis=1)
        out[key] = {
            "meas": [_r(xm[:, k], 1) for k in range(3)],
            "ref": [_r(xr[:, k], 1) for k in range(3)],
            "err_mm": _r(err, 1),
            "err_p50_mm": _pct(err, 50),
            "err_p95_mm": _pct(err, 95),
        }
    return out


def export_run_detail(
    run_dir: str | Path,
    *,
    hz: float = 25.0,
    urdf: str | Path | None = None,
) -> dict[str, Any]:
    d = Path(run_dir)
    rep = report_run(d, control=True, urdf=urdf)
    ctl = _load_ctl(d)
    t = np.asarray(ctl["monotonic_s"], dtype=np.float64)
    meas = np.asarray(ctl["measured_state24"], dtype=np.float64)
    ref = np.asarray(ctl["reference21"], dtype=np.float64)
    cmd = np.asarray(ctl["command21"], dtype=np.float64)

    fps = float((t.size - 1) / (t[-1] - t[0])) if t.size > 1 and t[-1] > t[0] else 100.0
    stride = max(1, int(round(fps / float(hz))))
    idx = np.arange(0, t.size, stride)
    ts = t[idx] - t[0]

    phase = _phase_labels(cmd[:, 20], t)[idx]
    actions = []
    for col, name in _ACTION_COLS:
        mcol = int(COMMAND_INDICES[col])
        err = cmd[:, col] - meas[:, mcol]
        actions.append(
            {
                "name": name,
                "ref": _r(ref[idx, col], 4),
                "cmd": _r(cmd[idx, col], 4),
                "meas": _r(meas[idx, mcol], 4),
                "track_p95": _pct(np.abs(err), 95),
                "ref_meas_p95": _pct(np.abs(ref[:, col] - meas[:, mcol]), 95),
            }
        )

    bd = rep.get("ball_detail") or {}
    events = []
    for b in bd.get("per_ball") or []:
        events.append(
            {
                "i": b.get("i"),
                "t_grasp": b.get("t_grasp"),
                "t_release": b.get("t_release"),
                "n_attempts": b.get("n_attempts"),
            }
        )

    return {
        "run": rep.get("run"),
        "tag": rep.get("tag"),
        "experiment": rep.get("experiment"),
        "speed": {
            "balls": rep.get("balls"),
            "grasp_to_place": bd.get("grasp_to_place"),
            "release_to_grasp": bd.get("release_to_grasp"),
            "release_to_release": bd.get("release_to_release"),
            "attempts": bd.get("attempts"),
            "per_ball": bd.get("per_ball"),
            "seek_motion": (bd.get("seek_motion") or {}).get("per_ball"),
        },
        "accuracy": {"control": rep.get("control"), "phases_ee": rep.get("phases_ee")},
        "stability": _stability(d, ctl, t),
        "series": {
            "hz": float(fps / stride),
            "t": _r(ts, 3),
            "phase": [str(p) for p in phase],
            "grip_closed": GRIP_CLOSED,
            "actions": actions,
            "events": events,
            "ee": _ee_series(meas, ref, idx, urdf),
        },
    }


def _row(detail: dict[str, Any]) -> dict[str, Any]:
    b = (detail.get("speed") or {}).get("balls") or {}
    c = (detail.get("accuracy") or {}).get("control") or {}
    s = detail.get("stability") or {}
    exp = detail.get("experiment") or {}
    return {
        "run": detail.get("run"),
        "tag": detail.get("tag"),
        "kappa": exp.get("kappa"),
        "tracker": exp.get("tracker"),
        "n": b.get("n_balls"),
        "bpm": b.get("balls_per_min"),
        "first": b.get("first_try"),
        "seek": b.get("release_to_grasp_p50"),
        "carry": b.get("grasp_to_place_p50"),
        "cycle": b.get("release_to_release_p50"),
        "lag": c.get("lag_ref_p50_ms"),
        "contour": c.get("ee_contour_ref_p95_mm"),
        "grip": c.get("grip_close_err_p50_mm"),
        "empty": s.get("empty_cycles"),
        "trace": s.get("trace_state"),
    }


def build_detail_site(
    run_dirs: list[str | Path],
    out_dir: str | Path,
    *,
    title: str = "fasterVLA 每轮明细",
    hz: float = 25.0,
    urdf: str | Path | None = None,
) -> Path:
    out = Path(out_dir)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    manifest_p = out / "manifest.json"
    manifest: dict[str, dict[str, Any]] = {}
    if manifest_p.is_file():
        manifest = {r["run"]: r for r in json.loads(manifest_p.read_text())}
    for rd in run_dirs:
        try:
            detail = export_run_detail(rd, hz=hz, urdf=urdf)
        except (FileNotFoundError, ValueError) as exc:
            print(f"skip {Path(rd).name}: {exc}", flush=True)
            continue
        payload = json.dumps(detail, ensure_ascii=False, separators=(",", ":"), default=str)
        run_id = detail["run"]
        (out / "runs" / f"{run_id}.json").write_text(payload, encoding="utf-8")
        # Script form works under file:// (fetch of local JSON is blocked by browsers).
        (out / "runs" / f"{run_id}.js").write_text(
            "window.__DETAIL_CACHE__=window.__DETAIL_CACHE__||{};"
            f"window.__DETAIL_CACHE__[{json.dumps(run_id)}]={payload};\n",
            encoding="utf-8",
        )
        manifest[run_id] = _row(detail)
        print(f"detail {run_id}", flush=True)
    rows = sorted(manifest.values(), key=lambda r: r["run"])
    manifest_p.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    _ensure_plotly_asset(out)
    html = (
        _TEMPLATE.replace("__TITLE__", title)
        .replace("__PLOTLY__", PLOTLY_SRC)
        .replace("__MANIFEST__", json.dumps(rows, ensure_ascii=False))
        .replace("__BUILT__", datetime.now().strftime("%Y-%m-%d %H:%M"))
    )
    (out / "index.html").write_text(html, encoding="utf-8")
    return out


def _plotly_candidates() -> list[Path]:
    here = Path(__file__).resolve()
    env = __import__("os").environ.get("FASTERVLA_PLOTLY_JS")
    cands: list[Path] = []
    if env:
        cands.append(Path(env))
    # repo: robot/fasterVLA/docs/assets/...
    for parent in here.parents:
        cands.append(parent / "docs" / "assets" / PLOTLY_NAME)
        cands.append(parent / "assets" / PLOTLY_NAME)
    cands.append(Path("/tmp/plotly/package/plotly.min.js"))
    return cands


def _ensure_plotly_asset(out: Path) -> Path:
    """Copy plotly.min.js next to index.html if missing."""
    dest = out / PLOTLY_NAME
    if dest.is_file() and dest.stat().st_size > 1_000_000:
        return dest
    src = next((p for p in _plotly_candidates() if p.is_file()), None)
    if src is None:
        raise FileNotFoundError(
            f"local {PLOTLY_NAME} not found; place it under docs/assets/ "
            "or set FASTERVLA_PLOTLY_JS="
        )
    dest.write_bytes(src.read_bytes())
    return dest


_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>__TITLE__</title>
<script src="__PLOTLY__"></script>
<style>
:root { --bg:#f6f4ef; --card:#fffdf8; --ink:#1c1916; --muted:#6b645c; --line:#ddd4c6;
  --accent:#0f6b5c; --warn:#9a3412; --hi:#fff3d6;
  --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  --sans: "IBM Plex Sans","Noto Sans SC","PingFang SC",sans-serif; }
* { box-sizing:border-box; }
body { margin:0; background:linear-gradient(180deg,#efe8dc 0%,var(--bg) 240px); color:var(--ink); font:14px/1.5 var(--sans); }
main { max-width:1320px; margin:0 auto; padding:24px 18px 64px; }
h1 { font-size:1.5rem; margin:0 0 4px; }
h2 { font-size:1.1rem; margin:26px 0 10px; border-bottom:1px solid var(--line); padding-bottom:6px; }
.sub { color:var(--muted); margin:0 0 12px; }
.bar { position:sticky; top:0; z-index:5; background:var(--bg); padding:10px 0; border-bottom:1px solid var(--line); display:flex; gap:12px; align-items:center; flex-wrap:wrap; }
select { font:14px var(--mono); padding:6px 8px; border-radius:8px; border:1px solid var(--line); background:var(--card); min-width:420px; }
.cards { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:8px; margin:12px 0; }
.card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:10px 12px; }
.card b { display:block; font-size:1.15rem; color:var(--accent); }
.card span { color:var(--muted); font-size:0.8rem; }
table { width:100%; border-collapse:collapse; font-size:12.5px; background:var(--card); }
th,td { border:1px solid var(--line); padding:5px 7px; text-align:right; white-space:nowrap; }
th:first-child,td:first-child { text-align:left; }
th { background:#efe7da; }
tr.sel { background:var(--hi); }
tr.click { cursor:pointer; }
.bad { background:#fde8dc; color:var(--warn); font-weight:600; }
.good { background:#d8f3e7; color:var(--accent); font-weight:600; }
.scroll { overflow:auto; border:1px solid var(--line); border-radius:10px; }
.grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(310px,1fr)); gap:8px; }
.plot { background:var(--card); border:1px solid var(--line); border-radius:8px; height:220px; }
.plot.tall { height:520px; }
.plot.mid { height:300px; }
.three { display:grid; grid-template-columns:1fr 1fr; gap:8px; }
@media (max-width:900px) { .three { grid-template-columns:1fr; } select { min-width:0; width:100%; } }
.note { color:var(--muted); font-size:12px; }
code { font-family:var(--mono); font-size:0.92em; }
</style>
</head>
<body>
<main>
<h1>__TITLE__</h1>
<p class="sub">速度 · 精度 · 稳定性 · 每个 action 期望/实际曲线 · 左右夹爪 EE 3D 轨迹（URDF FK）。生成于 __BUILT__。</p>

<h2>全部轮次</h2>
<div class="scroll"><table id="all"></table></div>
<p class="note">点击行或用下拉框切换。找球=松→夹，搬运=夹→放，周期=松→松（p50，秒）；lag ms；轮廓/合爪 EE mm。</p>

<div class="bar"><b>当前轮次</b><select id="sel"></select><span id="status" class="note"></span></div>

<div id="cards" class="cards"></div>

<h2>1. 速度</h2>
<div class="scroll"><table id="speed"></table></div>
<h3>逐球</h3>
<div class="scroll"><table id="balls"></table></div>

<h2>2. 精度</h2>
<div class="scroll"><table id="acc"></table></div>
<h3>各阶段 EE</h3>
<div class="scroll"><table id="phase"></table></div>

<h2>3. 稳定性</h2>
<div class="scroll"><table id="stab"></table></div>

<h2>4. 每个 action：期望 vs 实际</h2>
<p class="note">灰虚线=期望（reference，策略插值后）· 蓝=下发（command，tracker 后）· 橙=实测（measured）· 绿/红竖线=合爪/松爪。单位 rad（夹爪为原始量纲，实测与指令量纲可能不同）。</p>
<div id="joints" class="grid"></div>

<h2>5. EE 位置：期望 vs 实际（FK）</h2>
<p class="note">右臂为主操作臂。误差 = |实测 EE − 期望 EE|（mm）。</p>
<div id="eeR" class="grid"></div>
<div id="eeL" class="grid" style="margin-top:8px"></div>

<h2>6. 左右夹爪 3D 轨迹</h2>
<p class="note">实线=实测（按阶段着色：找球/夹取/搬运/放球）· 虚线=期望 · ▲合爪 ▼松爪。可拖动旋转、滚轮缩放。</p>
<div class="three"><div id="p3R" class="plot tall"></div><div id="p3L" class="plot tall"></div></div>
</main>

<script>
const MANIFEST = __MANIFEST__;
const PHASE_COLOR = {seek:"#2563eb", grasp:"#16a34a", carry:"#ea580c", place:"#9333ea"};
const PHASE_CN = {seek:"找球", grasp:"夹取", carry:"搬运", place:"放球"};
const f = (v, nd=2) => (v===null||v===undefined||Number.isNaN(v)) ? "—" : Number(v).toFixed(nd);
const pc = (v) => (v===null||v===undefined) ? "—" : (100*v).toFixed(0)+"%";
const cache = {};

function tableHTML(head, rows) {
  return "<thead><tr>"+head.map(h=>"<th>"+h+"</th>").join("")+"</tr></thead><tbody>"+
    rows.map(r=>"<tr"+(r.cls?' class="'+r.cls+'"':"")+(r.attr||"")+">"+r.c.map(x=>{
      if (x && typeof x==="object") return '<td class="'+(x.cls||"")+'">'+x.v+"</td>";
      return "<td>"+x+"</td>";}).join("")+"</tr>").join("")+"</tbody>";
}

function renderAll(cur) {
  const head = ["run","tag","tracker","κ","n","bpm","first","找球","搬运","周期","lag","轮廓","合爪","empty","trace"];
  const rows = MANIFEST.map(r => ({
    cls: "click"+(r.run===cur?" sel":""), attr: ' data-run="'+r.run+'"',
    c: [r.run, r.tag||"", r.tracker||"", f(r.kappa,2), r.n??"—", f(r.bpm,1),
        {v:pc(r.first), cls: r.first!=null && r.first<0.9 ? "bad":""},
        f(r.seek), f(r.carry), f(r.cycle), f(r.lag,0), f(r.contour,1), f(r.grip,1),
        {v:r.empty??"—", cls: r.empty>0?"bad":""},
        {v:r.trace||"—", cls: r.trace==="残缺"?"bad":""}]}));
  const el = document.getElementById("all");
  el.innerHTML = tableHTML(head, rows);
  el.querySelectorAll("tr.click").forEach(tr => tr.onclick = () => select(tr.dataset.run));
}

function dist(d) { return d && d.n ? [f(d.p50), f(d.mean), f(d.p90), f(d.min), f(d.max), d.n] : ["—","—","—","—","—","0"]; }

function renderTables(D) {
  const b = D.speed.balls||{}, c = D.accuracy.control||{}, s = D.stability||{};
  const exp = D.experiment||{};
  document.getElementById("cards").innerHTML = [
    ["bpm", f(b.balls_per_min,1)], ["球数", b.n_balls??"—"], ["一次成功", pc(b.first_try)],
    ["周期 p50", f(b.release_to_release_p50)+"s"], ["找球 p50", f(b.release_to_grasp_p50)+"s"],
    ["搬运 p50", f(b.grasp_to_place_p50)+"s"], ["lag", f(c.lag_ref_p50_ms,0)+"ms"],
    ["合爪 EE", f(c.grip_close_err_p50_mm,1)+"mm"],
    ["κ / tracker", f(exp.kappa,2)+" / "+(exp.tracker||"—")],
    ["trace", s.trace_state||"—"],
  ].map(([k,v])=>'<div class="card"><b>'+v+"</b><span>"+k+"</span></div>").join("");

  document.getElementById("speed").innerHTML = tableHTML(
    ["阶段","p50","mean","p90","min","max","n"],
    [{c:["找球（松→夹）", ...dist(D.speed.release_to_grasp)]},
     {c:["搬运（夹→放）", ...dist(D.speed.grasp_to_place)]},
     {c:["周期（松→松）", ...dist(D.speed.release_to_release)]}]);

  const seekM = {};
  (D.speed.seek_motion||[]).forEach(m => seekM[m.ball_i] = m);
  const seeks = (D.speed.per_ball||[]).map(p=>p.release_to_grasp_s).filter(x=>x!=null);
  const seekP50 = seeks.length ? seeks.slice().sort((a,b)=>a-b)[Math.floor(seeks.length/2)] : null;
  document.getElementById("balls").innerHTML = tableHTML(
    ["#","夹住 t","松开 t","搬运","找球","周期","尝试","找球慢速占比","找球停顿 s"],
    (D.speed.per_ball||[]).map(p => { const m = seekM[p.i]||{}; return {c:[
      p.i, f(p.t_grasp), f(p.t_release), f(p.grasp_to_place_s),
      {v:f(p.release_to_grasp_s), cls: (seekP50 && p.release_to_grasp_s > 2*seekP50) ? "bad":""},
      f(p.release_to_release_s),
      {v:p.n_attempts, cls: p.n_attempts>1?"bad":""},
      pc(m.slow_frac), f(m.dwell_s)]}; }));

  document.getElementById("acc").innerHTML = tableHTML(
    ["lag p50","lag p95","xcorr p50","EE 轮廓 p95","合爪 EE p50","找球限速 util p50/p95","搬运限速 util p50/p95"],
    [{c:[f(c.lag_ref_p50_ms,0)+" ms", f(c.lag_ref_p95_ms,0)+" ms", f(c.xcorr_ref_p50_ms,0)+" ms",
         f(c.ee_contour_ref_p95_mm,1)+" mm", f(c.grip_close_err_p50_mm,1)+" mm",
         pc(c.seek_vel_util_p50)+" / "+pc(c.seek_vel_util_p95), pc(c.carry_vel_util_p50)+" / "+pc(c.carry_vel_util_p95)]}]);

  const pe = D.accuracy.phases_ee||{};
  document.getElementById("phase").innerHTML = tableHTML(
    ["阶段","时间占比","EE 总误差 p95 mm","轮廓 p95 mm","lag p50 ms"],
    ["seek","grasp","carry","place"].map(k => { const x = pe[k]||{}; return {c:[
      PHASE_CN[k], pc(x.frac), f(x.ee_total_p95_mm,1), f(x.ee_contour_p95_mm,1), f(x.ee_lag_p50_ms,0)]}; }));

  const tf = s.tracker_frac||{};
  document.getElementById("stab").innerHTML = tableHTML(
    ["empty","empty 占比","starved","drops","r2r p50/p95","servo p95","solve p50/p95","tracker 占比","|Δcmd| p95/max","trace"],
    [{c:[{v:s.empty_cycles??"—", cls:s.empty_cycles>0?"bad":""}, pc(s.empty_frac), s.starved_events??"—", s.trace_drops??"—",
         f(s.r2r_p50_ms,0)+" / "+f(s.r2r_p95_ms,0)+" ms", f(s.servo_tick_p95_ms,1)+" ms",
         f(s.solve_p50_ms,2)+" / "+f(s.solve_p95_ms,2)+" ms",
         Object.entries(tf).map(([k,v])=>k+" "+pc(v)).join(" · "),
         {v:f(s.dcmd_p95_rad,3)+" / "+f(s.dcmd_max_rad,3)+(s.dcmd_max_t_s!=null?" @"+f(s.dcmd_max_t_s,1)+"s":""),
          cls: s.dcmd_max_rad>0.1?"bad":""},
         {v:(s.trace_state||"—")+" "+f(s.trace_dur_s,1)+"/"+(s.planned_dur_s??"—")+"s"+
            (s.trace_leftovers&&s.trace_leftovers.length?" · "+s.trace_leftovers.join(","):""),
          cls: s.trace_state==="残缺"?"bad":""}]}]);
}

function eventShapes(S) {
  const sh = [];
  (S.events||[]).forEach(e => {
    if (e.t_grasp!=null) sh.push({type:"line", xref:"x", yref:"paper", x0:e.t_grasp, x1:e.t_grasp, y0:0, y1:1, line:{color:"#16a34a", width:1}});
    if (e.t_release!=null) sh.push({type:"line", xref:"x", yref:"paper", x0:e.t_release, x1:e.t_release, y0:0, y1:1, line:{color:"#dc2626", width:1}});
  });
  return sh;
}

const LAYOUT = (title, extra) => Object.assign({
  title:{text:title, font:{size:12}, x:0.02}, margin:{l:44,r:8,t:26,b:26},
  showlegend:false, paper_bgcolor:"#fffdf8", plot_bgcolor:"#fffdf8",
  xaxis:{tickfont:{size:9}}, yaxis:{tickfont:{size:9}},
}, extra||{});
const CFG = {displaylogo:false, responsive:true, modeBarButtonsToRemove:["lasso2d","select2d"]};

function renderJoints(S) {
  const host = document.getElementById("joints");
  host.innerHTML = "";
  const shapes = eventShapes(S);
  const divs = [];
  S.actions.forEach((a, k) => {
    const div = document.createElement("div"); div.className = "plot"; host.appendChild(div); divs.push(div);
    Plotly.newPlot(div, [
      {x:S.t, y:a.ref, name:"期望", mode:"lines", line:{color:"#9ca3af", width:1.2, dash:"dot"}},
      {x:S.t, y:a.cmd, name:"下发", mode:"lines", line:{color:"#2563eb", width:1}},
      {x:S.t, y:a.meas, name:"实测", mode:"lines", line:{color:"#ea580c", width:1}},
    ], LAYOUT(a.name+"  |ref−meas|p95="+f(a.ref_meas_p95,3)+" · |cmd−meas|p95="+f(a.track_p95,3), {shapes, showlegend:k===0, legend:{orientation:"h", y:1.18, font:{size:9}}}), CFG);
  });
  linkX(divs);
}

function linkX(divs) {
  let busy = false;
  divs.forEach(d => d.on("plotly_relayout", ev => {
    if (busy) return;
    const r0 = ev["xaxis.range[0]"], r1 = ev["xaxis.range[1]"], auto = ev["xaxis.autorange"];
    if (r0===undefined && !auto) return;
    busy = true;
    const upd = auto ? {"xaxis.autorange":true} : {"xaxis.range":[r0, r1]};
    Promise.all(divs.filter(o=>o!==d).map(o=>Plotly.relayout(o, upd))).then(()=>{busy=false;});
  }));
}

function renderEE(S) {
  ["R","L"].forEach(side => {
    const host = document.getElementById("ee"+side);
    host.innerHTML = "";
    const E = S.ee && S.ee[side];
    if (!E) { host.innerHTML = '<p class="note">FK 不可用（缺 URDF / urdf_fk）。</p>'; return; }
    const shapes = eventShapes(S);
    const divs = [];
    ["x","y","z"].forEach((ax, k) => {
      const div = document.createElement("div"); div.className = "plot"; host.appendChild(div); divs.push(div);
      Plotly.newPlot(div, [
        {x:S.t, y:E.ref[k], mode:"lines", line:{color:"#9ca3af", width:1.2, dash:"dot"}, name:"期望"},
        {x:S.t, y:E.meas[k], mode:"lines", line:{color:"#ea580c", width:1}, name:"实测"},
      ], LAYOUT((side==="R"?"右":"左")+"臂 EE "+ax+" (mm)", {shapes}), CFG);
    });
    const div = document.createElement("div"); div.className = "plot"; host.appendChild(div); divs.push(div);
    Plotly.newPlot(div, [{x:S.t, y:E.err_mm, mode:"lines", line:{color:"#dc2626", width:1}}],
      LAYOUT((side==="R"?"右":"左")+"臂 |EE 误差| mm  p50="+f(E.err_p50_mm,1)+" p95="+f(E.err_p95_mm,1), {shapes}), CFG);
    linkX(divs);
  });
}

function render3D(S) {
  ["R","L"].forEach(side => {
    const div = document.getElementById("p3"+side);
    const E = S.ee && S.ee[side];
    if (!E) { div.innerHTML = '<p class="note" style="padding:12px">FK 不可用。</p>'; return; }
    const traces = [];
    Object.keys(PHASE_COLOR).forEach(ph => {
      const X=[],Y=[],Z=[];
      for (let i=0;i<S.t.length;i++) {
        const on = S.phase[i]===ph || (i>0 && S.phase[i-1]===ph);
        X.push(on?E.meas[0][i]:null); Y.push(on?E.meas[1][i]:null); Z.push(on?E.meas[2][i]:null);
      }
      traces.push({type:"scatter3d", mode:"lines", x:X, y:Y, z:Z, name:"实测·"+PHASE_CN[ph], line:{color:PHASE_COLOR[ph], width:4}});
    });
    traces.push({type:"scatter3d", mode:"lines", x:E.ref[0], y:E.ref[1], z:E.ref[2], name:"期望", line:{color:"#9ca3af", width:2, dash:"dash"}});
    const at = (tq) => { let i = S.t.findIndex(v=>v>=tq); return i<0 ? S.t.length-1 : i; };
    ["t_grasp","t_release"].forEach((key, k) => {
      const X=[],Y=[],Z=[],T=[];
      (S.events||[]).forEach(e => { if (e[key]==null) return; const i = at(e[key]);
        X.push(E.meas[0][i]); Y.push(E.meas[1][i]); Z.push(E.meas[2][i]); T.push("#"+e.i+" "+(k?"松":"夹")+" t="+f(e[key],1)); });
      traces.push({type:"scatter3d", mode:"markers", x:X, y:Y, z:Z, text:T, hoverinfo:"text", name:k?"松爪":"合爪",
        marker:{size:5, symbol:k?"diamond":"circle", color:k?"#dc2626":"#16a34a"}});
    });
    Plotly.newPlot(div, traces, {
      title:{text:(side==="R"?"右":"左")+"夹爪 EE 3D 轨迹 (mm)", font:{size:13}},
      margin:{l:0,r:0,t:30,b:0}, paper_bgcolor:"#fffdf8",
      legend:{font:{size:10}, orientation:"h", y:-0.02},
      scene:{aspectmode:"data", xaxis:{title:"x"}, yaxis:{title:"y"}, zaxis:{title:"z"}},
    }, CFG);
  });
}

function loadRun(run) {
  // Prefer in-memory / previously injected script (file:// friendly). Prefer
  // fetch when served over http(s).
  if (cache[run]) return Promise.resolve(cache[run]);
  if (window.__DETAIL_CACHE__ && window.__DETAIL_CACHE__[run]) {
    cache[run] = window.__DETAIL_CACHE__[run];
    return Promise.resolve(cache[run]);
  }
  const viaScript = () => new Promise((resolve, reject) => {
    const s = document.createElement("script");
    s.src = "runs/"+run+".js";
    s.onload = () => {
      const d = window.__DETAIL_CACHE__ && window.__DETAIL_CACHE__[run];
      if (!d) { reject(new Error("empty "+run+".js")); return; }
      cache[run] = d; resolve(d);
    };
    s.onerror = () => reject(new Error("script "+run+".js"));
    document.head.appendChild(s);
  });
  if (location.protocol === "file:") return viaScript();
  return fetch("runs/"+run+".json")
    .then(r => { if (!r.ok) throw new Error("HTTP "+r.status); return r.json(); })
    .then(d => { cache[run] = d; return d; })
    .catch(() => viaScript());
}

async function select(run) {
  document.getElementById("sel").value = run;
  renderAll(run);
  const st = document.getElementById("status");
  st.textContent = "加载中…";
  try {
    const D = await loadRun(run);
    renderTables(D);
    renderJoints(D.series); renderEE(D.series); render3D(D.series);
    st.textContent = "采样 "+f(D.series.hz,0)+" Hz · "+D.series.t.length+" 点";
    history.replaceState(null, "", "#"+run);
  } catch (e) { st.textContent = "加载失败: "+e; }
}

(function init() {
  const sel = document.getElementById("sel");
  sel.innerHTML = MANIFEST.map(r => '<option value="'+r.run+'">'+r.run+"  "+(r.tag||"")+"  κ"+f(r.kappa,2)+"  n="+(r.n??"—")+"</option>").join("");
  sel.onchange = () => select(sel.value);
  const want = location.hash.slice(1);
  const pick = MANIFEST.find(r=>r.run===want) ? want : (MANIFEST.length ? MANIFEST[MANIFEST.length-1].run : null);
  if (pick) select(pick); else renderAll(null);
})();
</script>
</body>
</html>
"""
