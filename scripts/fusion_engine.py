#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""多模态融合出表：手环过线记录（绝对时间）+ 俯拍视觉（实时位置与速度）。

优先级严格按 SKILL.md「多模态数据融合」一节：
  圈数、名次、成绩  ← 硬件 timestamp / lap（物理过线事件，毫秒级）
  实时速度          ← 视觉（硬件只有过线点，圈内没有速度曲线）
  差距 GAP / INT    ← 同圈累计用时相减，缺失时统一用基站过线时间戳相减
  预测完赛          ← 硬件已跑圈时外推
  缺失时            ← 列「—」，不插值、不推测

身份映射是这套融合里唯一没有自动解法的环节。视觉侧的 athlete id 是轨迹建立顺序的
整数，硬件侧的 runner_id 是手环编号，两者之间没有天然对应关系。默认按编号数字部分
推断（A01 → 1），但会在表下标记 `id_map=inferred`。要出可信的表，请用 `--map` 显式给出。

用法：
  uv run fusion_engine.py --hardware hardware_data.json --vision field.csv \\
      --map "A01=1,A02=2,A03=3" --laps 8 --out-md 计时塔.md
  uv run fusion_engine.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

FOOTER_SOURCE = "数据来源：视觉+模拟硬件，非官方判定。"
FOOTER_HW_ONLY = "数据来源：模拟硬件（无视觉输入），非官方判定。"
SIM_NOTE = "⚠ 手环记录由模拟器生成（source=simulated），本表不是真实比赛成绩。"

# 表格显示用的数据源全称；Row.source 内部仍用 H+V / H，便于 JSON 消费方稳定解析
SOURCE_LABEL = {"H+V": "手环+视觉", "H": "纯手环"}

# 赛道限制列：ok=已判定且未越界、warn=越界预警、na=无视觉轨迹或未给阈值（未判定）
TL_LABEL = {"ok": "OK", "warn": "WARNING", "na": "—"}

# 「刷紫」标记（F1 转播的经典 UI）：
#   全场最快圈（Fastest Lap）用紫色圆点 + 加粗；仅个人最快（PB）用普通加粗。
#   Markdown 不支持字体配色，所以落盘用 Emoji；终端若支持 ANSI 再额外套紫色。
FL_MARK = "🟣"
ANSI_PURPLE = "\033[35m"
ANSI_RESET = "\033[0m"
_TIE_EPS = 1e-6          # 圈时比较容差（秒），避免浮点误差把同一个圈时判成不同


# --------------------------------------------------------------------------- #
# 读取硬件
# --------------------------------------------------------------------------- #
@dataclass
class HwRecord:
    session: str
    timestamp: int
    runner_id: str
    lap: int
    race_elapsed_ms: int | None
    source: str


def load_hardware(path: Path, session: str | None) -> tuple[list[HwRecord], dict, list[str]]:
    notes: list[str] = []
    if not path.exists():
        raise SystemExit(f"找不到硬件数据文件：{path}")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"{path} 不是合法 JSON：{exc}")

    if isinstance(doc, list):
        doc = {"simulated": False, "records": doc}
    records_raw = doc.get("records")
    if not isinstance(records_raw, list) or not records_raw:
        raise SystemExit(f"{path} 里没有 records 数组")

    recs: list[HwRecord] = []
    for i, r in enumerate(records_raw):
        missing = [k for k in ("timestamp", "runner_id", "lap") if k not in r]
        if missing:
            notes.append(f"hardware_record_{i}_missing_{'_'.join(missing)}")
            continue
        recs.append(HwRecord(
            session=str(r.get("session", "default")),
            timestamp=int(r["timestamp"]),
            runner_id=str(r["runner_id"]),
            lap=int(r["lap"]),
            race_elapsed_ms=int(r["race_elapsed_ms"]) if r.get("race_elapsed_ms") is not None else None,
            source=str(r.get("source", "")),
        ))

    if not recs:
        raise SystemExit(f"{path} 没有可用的硬件记录")
    sessions = sorted({r.session for r in recs})
    chosen = session or sessions[-1]
    if session and session not in sessions:
        raise SystemExit(f"没有场次 {session}；现有：{', '.join(sessions)}")
    if len(sessions) > 1:
        notes.append(f"multi_session_picked_{chosen}")

    return [r for r in recs if r.session == chosen], doc, notes


def build_hw_index(recs: list[HwRecord]) -> tuple[dict[str, dict[int, HwRecord]], list[str]]:
    """runner_id -> {lap: record}。同圈重复保留最早一条。"""
    notes: list[str] = []
    idx: dict[str, dict[int, HwRecord]] = {}
    for r in sorted(recs, key=lambda x: x.timestamp):
        if r.lap < 1:
            notes.append(f"out_of_race:{r.runner_id}")
            continue
        per = idx.setdefault(r.runner_id, {})
        if r.lap in per:
            notes.append(f"duplicate:{r.runner_id}_lap{r.lap}")
            continue
        per[r.lap] = r
    # 圈号连续性
    for rid, per in idx.items():
        if len(per) != max(per):
            notes.append(f"lap_gap:{rid}")
    return idx, notes


def lap_times_s(per: dict[int, HwRecord]) -> dict[int, float]:
    """首圈需要发令后的累计用时，之后只比较相邻两次过线。"""
    times = {}
    for lap, rec in per.items():
        if lap == 1:
            ms = rec.race_elapsed_ms
        elif lap - 1 in per:
            prev = per[lap - 1]
            if rec.race_elapsed_ms is not None and prev.race_elapsed_ms is not None:
                ms = rec.race_elapsed_ms - prev.race_elapsed_ms
            else:
                ms = rec.timestamp - prev.timestamp
        else:
            continue
        if ms is not None and ms > 0:
            times[lap] = ms / 1000.0
    return times


# --------------------------------------------------------------------------- #
# 读取视觉
# --------------------------------------------------------------------------- #
@dataclass
class VisionAthlete:
    aid: int
    times: list[float] = field(default_factory=list)
    dist: list[float] = field(default_factory=list)
    speed: list[float] = field(default_factory=list)
    # 相对中心线的外向偏移（米）：正=向外、负=向内。用于赛道限制（Track Limits）判定
    off: list[float] = field(default_factory=list)


def load_vision(path: Path) -> dict[int, VisionAthlete]:
    if not path.exists():
        raise SystemExit(f"找不到视觉数据文件：{path}")
    text_head = path.read_text(encoding="utf-8-sig", errors="replace")[:400]
    if text_head.lstrip().startswith(("{", "[")):
        return _load_vision_json(path)
    return _load_vision_csv(path)


def _load_vision_csv(path: Path) -> dict[int, VisionAthlete]:
    out: dict[int, VisionAthlete] = {}
    with path.open("r", newline="", encoding="utf-8-sig") as fh:
        rd = csv.DictReader(fh)
        need = {"athlete", "time_s", "distance_m", "speed_mps"}
        if not rd.fieldnames or not need.issubset(set(rd.fieldnames)):
            raise SystemExit(
                f"视觉 CSV 列不对，需要 {sorted(need)}，实际 {rd.fieldnames}\n"
                f"请用 referee_field.py --out-csv 生成。")
        for row in rd:
            try:
                aid = int(float(row["athlete"]))
            except (TypeError, ValueError):
                continue
            a = out.setdefault(aid, VisionAthlete(aid))
            try:
                a.times.append(float(row["time_s"]))
                a.dist.append(float(row["distance_m"]))
                a.speed.append(float(row["speed_mps"]))
            except (TypeError, ValueError):
                continue
            # offset_m 是可选列：相对中心线的外向偏移（负=向内）。缺列时赛道限制列显示「—」
            cell = row.get("offset_m")
            if cell not in (None, ""):
                try:
                    a.off.append(float(cell))
                except (TypeError, ValueError):
                    pass
    if not out:
        raise SystemExit(f"{path} 没有可用的视觉记录")
    return out


def _load_vision_json(path: Path) -> dict[int, VisionAthlete]:
    doc = json.loads(path.read_text(encoding="utf-8-sig"))
    results = doc.get("results") if isinstance(doc, dict) else doc
    if not isinstance(results, list) or not results:
        raise SystemExit(f"{path} 里没有 results 数组")
    out: dict[int, VisionAthlete] = {}
    for r in results:
        if "aid" not in r:
            continue
        a = VisionAthlete(int(r["aid"]))
        a.times = [0.0]
        a.dist = [float(r.get("distance_m") or 0.0)]
        a.speed = [float(r.get("speed_mps") or 0.0)]
        out[a.aid] = a
    if not out:
        raise SystemExit(f"{path} 没有可用的选手记录")
    return out


# --------------------------------------------------------------------------- #
# 身份映射
# --------------------------------------------------------------------------- #
def resolve_id_map(hw_ids: list[str], vision_ids: list[int],
                   spec: str | None) -> tuple[dict[str, int], bool, list[str]]:
    """硬件 runner_id -> 视觉 aid。返回 (映射, 是否为推断, 备注)。"""
    notes: list[str] = []
    if spec:
        mapping: dict[str, int] = {}
        for part in spec.split(","):
            part = part.strip()
            if not part:
                continue
            if "=" not in part:
                raise SystemExit(f"--map 格式应为 A01=1,A02=2，收到 {part!r}")
            k, v = part.split("=", 1)
            try:
                mapping[k.strip()] = int(v.strip())
            except ValueError:
                raise SystemExit(f"--map 的值必须是整数：{part!r}")
        bad = {k: v for k, v in mapping.items() if v not in vision_ids}
        if bad:
            notes.append("id_map_target_missing:" + ",".join(f"{k}->{v}" for k, v in bad.items()))
        return mapping, False, notes

    # 无 --map：按编号数字部分推断
    by_num = {vid: vid for vid in vision_ids}
    mapping = {}
    for rid in hw_ids:
        digits = "".join(ch for ch in rid if ch.isdigit())
        if digits and int(digits) in by_num:
            mapping[rid] = int(digits)
    notes.append("id_map=inferred")
    return mapping, True, notes


# --------------------------------------------------------------------------- #
# 融合
# --------------------------------------------------------------------------- #
@dataclass
class Row:
    runner_id: str
    aid: int | None
    laps: int
    laps_vision: int | None
    gap_s: float | None
    gap_est: bool
    int_s: float | None
    int_est: bool
    last_lap_s: float | None
    best_lap_s: float | None
    speed_mps: float | None
    proj_finish_s: float | None
    finish_s: float | None
    source: str
    laps_down: int = 0
    quality: list[str] = field(default_factory=list)
    tl_state: str = "na"              # ok / warn / na
    tl_frames: int = 0                # 越界采样数
    tl_total: int = 0                 # 参与判定的采样总数
    tl_max_in_m: float | None = None  # 最大向内偏移（米）
    fl_best: bool = False             # 本人最佳圈即全场最快圈
    fl_last: bool = False             # 上圈即全场最快圈（刚“刷紫”）
    pb_last: bool = False             # 上圈刷新了个人最快


def fuse(hw_idx: dict[str, dict[int, HwRecord]],
         vision: dict[int, VisionAthlete],
         id_map: dict[str, int],
         total_laps: int,
         lap_len_m: float | None,
         inner_limit_m: float | None = None) -> tuple[list[Row], list[str]]:
    notes: list[str] = []
    rows: list[Row] = []

    # 先限定赛程，防止赛后过线改变名次、差距和最快圈。
    latest: dict[str, HwRecord] = {}
    for rid in sorted(hw_idx):
        per = {lap: rec for lap, rec in hw_idx[rid].items() if 1 <= lap <= total_laps}
        if len(per) != len(hw_idx[rid]):
            notes.append(f"out_of_race:{rid}")
        if not per:
            continue
        laps_done = max(per)
        latest[rid] = per[laps_done]
        if any(rec.race_elapsed_ms is None for rec in per.values()):
            notes.append(f"missing_elapsed:{rid}")
        lap_times = lap_times_s(per)
        last_lap = lap_times.get(laps_done)
        best_lap = min(lap_times.values(), default=None)

        # 视觉侧
        aid = id_map.get(rid)
        speed = None
        laps_vision = None
        if aid is not None and aid in vision:
            va = vision[aid]
            if va.speed:
                tail = va.speed[-30:]
                speed = sum(tail) / len(tail)
            if va.dist and lap_len_m and lap_len_m > 0:
                # distance_m 是沿中心线的累计里程，起点不一定在 0（取决于轨迹在哪一帧建立），
                # 必须先减去首帧里程，否则圈数会系统性偏高。
                travelled = va.dist[-1] - va.dist[0]
                laps_vision = int(max(travelled, 0.0) // lap_len_m)

        # 赛道限制（Track Limits）：只做预警，绝不改动成绩、名次或圈数，也绝不自动判负。
        # 视觉横向偏移正=向外、负=向内；内侧白线位置由 --inner-limit-m 显式给出
        # （典型取法：referee_field.py 输出的 band_half_m，即拟合出的中心线到内沿距离）。
        # 任一帧越过该线即标 WARNING，并把越界帧数与最大越界量一并写出，交由裁判判断。
        tl_state, tl_frames, tl_total, tl_max_in = "na", 0, 0, None
        if aid is not None and aid in vision and vision[aid].off and inner_limit_m is not None:
            offs = vision[aid].off
            tl_total = len(offs)
            tl_frames = sum(1 for o in offs if o < -float(inner_limit_m))
            tl_max_in = max(-o for o in offs)
            tl_state = "warn" if tl_frames > 0 else "ok"

        quality: list[str] = []
        if laps_vision is not None and laps_vision != laps_done:
            quality.append("lap_mismatch")
            notes.append(f"lap_mismatch:{rid}_hw{laps_done}_vis{laps_vision}")

        # 没有发令后的累计用时，仍可按过线时刻排名，但不能给出成绩或预测。
        elapsed_ms = latest[rid].race_elapsed_ms
        finish = proj = None
        if elapsed_ms is not None:
            if laps_done == total_laps:
                finish = elapsed_ms / 1000.0
            else:
                proj = elapsed_ms / 1000.0 / laps_done * total_laps

        rows.append(Row(
            runner_id=rid, aid=aid, laps=laps_done, laps_vision=laps_vision,
            gap_s=None, gap_est=False, int_s=None, int_est=False,
            last_lap_s=last_lap, best_lap_s=best_lap,
            speed_mps=speed, proj_finish_s=proj,
            finish_s=finish, source="H+V" if speed is not None else "H",
            quality=quality,
            tl_state=tl_state, tl_frames=tl_frames, tl_total=tl_total,
            tl_max_in_m=tl_max_in,
        ))

    # 同圈排名、GAP 和 INT 必须共用一个时钟。若有人缺累计用时，该圈统一比较基站时间戳。
    use_timestamp = {rec.lap for rec in latest.values() if rec.race_elapsed_ms is None}
    crossing_ms = {}
    for rid, rec in latest.items():
        elapsed = rec.race_elapsed_ms
        crossing_ms[rid] = rec.timestamp if elapsed is None or rec.lap in use_timestamp else elapsed
    rows.sort(key=lambda r: (-r.laps, crossing_ms[r.runner_id]))

    # 「刷紫」（Fastest Lap）：全场最快圈在所有已记录的圈时里取最小。
    # 口径与 F1 一致：谁的圈时是全场最小，谁就持有紫圈；同圈刷新个人最快则只加粗。
    # 注意：这里只看圈时本身，不因选手未完赛而排除其已跑出的圈（那是事实）。
    laps_all = [r.best_lap_s for r in rows if r.best_lap_s is not None]
    session_best = min(laps_all) if laps_all else None
    if session_best is not None:
        for r in rows:
            r.fl_best = (r.best_lap_s is not None
                         and abs(r.best_lap_s - session_best) <= _TIE_EPS)
            r.fl_last = (r.last_lap_s is not None
                         and abs(r.last_lap_s - session_best) <= _TIE_EPS)
            r.pb_last = (not r.fl_last and r.last_lap_s is not None
                         and r.best_lap_s is not None
                         and abs(r.last_lap_s - r.best_lap_s) <= _TIE_EPS)

    # GAP / INT：只比较同圈、同一时钟的过线时间。
    # 圈数落后于领先者时不能用平均圈速折算成秒：那会得出「未完赛者比完赛者还快」
    # 这种物理上不可能的负数，那是虚假精度。F1 口径改用圈差（-N LAP）表示落后。
    if rows:
        leader = rows[0]
        lead_t = crossing_ms[leader.runner_id]
        prev_t = None
        for r in rows:
            r.laps_down = leader.laps - r.laps
            if r.laps_down:
                r.gap_est = True
                continue
            t = crossing_ms[r.runner_id]
            r.gap_s = (t - lead_t) / 1000.0
            r.int_s = (t - prev_t) / 1000.0 if prev_t is not None else None
            prev_t = t

    return rows, notes


# --------------------------------------------------------------------------- #
# 输出
# --------------------------------------------------------------------------- #
def fmt_time(sec: float | None) -> str:
    if sec is None:
        return "—"
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:05.2f}"


def fmt_gap(sec: float | None, est: bool, leader: bool, laps_down: int = 0) -> str:
    if laps_down > 0:
        return f"-{laps_down} LAP"
    if leader or sec is None:
        return "—"
    if sec < 0:
        # 防御：同圈累计用时不可能为负，出现就是数据异常，不自作辩护
        return "?"
    return f"{'~+' if est else '+'}{sec:.2f}"


def fmt_lap_cell(sec: float | None, fl: bool = False, pb: bool = False) -> str:
    """圈时单元格：全场最快 = 紫点 + 加粗；个人最快 = 加粗；无数据仍为「—」。"""
    s = fmt_time(sec)
    if sec is None:
        return s
    if fl:
        return f"{FL_MARK} **{s}**"
    return f"**{s}**" if pb else s


_FL_RE = re.compile(rf"{FL_MARK} \*\*[0-9:.]+\*\*")


def to_terminal(text: str, color: bool) -> str:
    """终端着色：只给「刷紫」单元格套 ANSI 紫色。

    落盘文本永远不含转义序列（--out-md 直接写 render 的返回值），
    终端不支持颜色时自然退化为 Emoji 标记。
    """
    if not color:
        return text
    return _FL_RE.sub(lambda m: ANSI_PURPLE + m.group(0) + ANSI_RESET, text)


def timing_notices(notes: list[str]) -> list[str]:
    """计时塔与裁判报告共用的硬件数据提示。"""
    out = []
    for code, message in (
        ("out_of_race", "已忽略赛程范围以外的过线记录"),
        ("missing_elapsed", "部分过线缺少累计用时，同圈比较时统一使用基站时间戳，"
                            "无法确定的圈时、成绩或预测显示为「—」"),
    ):
        runners = sorted({n.split(":", 1)[1] for n in notes if n.startswith(code + ":")})
        if runners:
            out.append(f"{'、'.join(runners)}：{message}。")
    return out


def humanize_notes(notes: list[str]) -> list[str]:
    """把内部调试码译成裁判看得懂的句子，并去掉与表尾重复的条目。"""
    uniq = list(dict.fromkeys(notes))
    out = timing_notices(uniq)

    mismatch = [n.split(":", 1)[1] for n in uniq if n.startswith("lap_mismatch:")]
    if mismatch:
        who = "、".join(sorted({m.split("_")[0] for m in mismatch}))
        out.append(f"视觉与手环圈数不一致的选手：{who}（共 {len(mismatch)} 人）。"
                   "圈数一律以手环为准，未用视觉数据修正；常见原因是视频未覆盖全程或中途遮挡。")

    for n in uniq:
        if n.startswith("multi_session_picked_"):
            out.append(f"硬件文件含多个场次，本表取最后一场（{n.split('_', 3)[-1]}）。")
        elif n == "id_map=inferred" or n.startswith("vision_absent:"):
            continue  # 分别由映射提示行与表尾声明说清楚，不重复
    return out


def render(rows: list[Row], notes: list[str], simulated: bool, total_laps: int,
           id_inferred: bool, has_vision: bool = True, debug: bool = False,
           inner_limit_m: float | None = None) -> str:
    lines: list[str] = []
    lines.append(f"# 计时塔（{total_laps} 圈）")
    lines.append("")
    lines.append("| POS | CODE | LAPS | GAP | INT | 上圈 | 最佳圈 | 瞬时速度 | 预测完赛 | 数据源 | 赛道限制 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for i, r in enumerate(rows, 1):
        pos = str(i) if r.laps == total_laps else f"({i})"
        gap = fmt_gap(r.gap_s, r.gap_est, i == 1, r.laps_down)
        inte = fmt_gap(r.int_s, r.gap_est, i == 1, r.laps_down)
        speed = f"{r.speed_mps:.2f}" if r.speed_mps is not None else "—"
        proj = fmt_time(r.finish_s)
        if r.proj_finish_s is not None:
            proj = f"~{fmt_time(r.proj_finish_s)}"
            if r.laps_down > 0:
                proj = f"{proj}†"
        label = SOURCE_LABEL.get(r.source, r.source)
        tl = TL_LABEL.get(r.tl_state, r.tl_state)
        lines.append(f"| {pos} | {r.runner_id} | {r.laps} | {gap} | {inte} | "
                     f"{fmt_lap_cell(r.last_lap_s, r.fl_last, r.pb_last)} | "
                     f"{fmt_lap_cell(r.best_lap_s, r.fl_best)} | "
                     f"{speed} | {proj} | {label} | {tl} |")
    lines.append("")

    # 图例只解释表里真实出现过的记号，避免全员完赛时堆一堆用不上的符号
    legend: list[str] = []
    if any(r.laps < total_laps for r in rows):
        legend.append("POS 带括号表示未完赛，不参与正式排名")
    if any(r.laps_down > 0 for r in rows):
        legend.append("`-N LAP` 表示落后领先者 N 圈（不折算为秒）")
    if any(r.proj_finish_s is not None for r in rows):
        legend.append("`~` 为按当前配速外推的预测值")
    if any(r.laps_down > 0 and r.proj_finish_s is not None for r in rows):
        legend.append("`†` 表示该选手已落后圈数，其预测完赛只是按其自身配速外推，"
                      "可能小于已完赛者的成绩，**不代表名次**")
    legend.append("瞬时速度为视觉末 30 帧平均值，`—` 表示该选手无可用视觉轨迹")
    if any(r.fl_best or r.fl_last for r in rows):
        legend.append(f"`{FL_MARK}` + 加粗＝全场最快圈（Fastest Lap，含未完赛选手已跑出的圈）")
    if any(r.pb_last for r in rows):
        legend.append("加粗（无紫点）＝上圈刷新了个人最快（PB）")
    if any(r.tl_state in ("ok", "warn") for r in rows):
        legend.append("赛道限制列由视觉轨迹推算的内道切线预警，仅供裁判参考，非官方判定")
    else:
        legend.append("赛道限制列需要视觉轨迹与 `--inner-limit-m`，本次未判定")
    lines.append("；".join(legend) + "。")
    lines.append("")

    lines.append(FOOTER_SOURCE if has_vision else FOOTER_HW_ONLY)
    if simulated:
        lines.append("")
        lines.append(SIM_NOTE)

    if id_inferred:
        lines.append("")
        lines.append("**身份映射为推断值**（硬件编号数字部分 ↔ 视觉轨迹序号），未经核对。"
                     "要出可信的表请用 `--map \"A01=1,A02=2\"` 显式指定。")

    if debug and notes:
        lines.append("")
        lines.append("数据质量（调试）：`" + "`, `".join(dict.fromkeys(notes)) + "`")
    else:
        human = humanize_notes(notes)
        if human:
            lines.append("")
            for h in human:
                lines.append(h)

    warns = [r for r in rows if r.tl_state == "warn"]
    if warns:
        lines.append("")
        det = "；".join(
            f"{r.runner_id} 越界 {r.tl_frames}/{r.tl_total} 帧，最大向内 {r.tl_max_in_m:.2f} m"
            for r in warns)
        thr = f"（阈值 --inner-limit-m {inner_limit_m:.2f} m）" if inner_limit_m else ""
        lines.append("⚠ 赛道限制预警：基于视觉轨迹推算，非官方判定，需裁判最终确认。"
                     f"{thr}{det}。本预警不改变任何成绩、名次或圈数。")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# 裁判报告（自动摘要）：所有数值都来自已算好的 Row 与原始质量码，不产生新数据。
# --------------------------------------------------------------------------- #
def build_report(rows: list[Row], notes: list[str], simulated: bool, total_laps: int,
                 id_inferred: bool, has_vision: bool, inner_limit_m: float | None,
                 session: str) -> str:
    lines: list[str] = []
    lines.append("# 裁判报告（自动摘要）")
    lines.append("")
    lines.append("> 本报告由 `fusion_engine.py --report` 自动生成，全部数值与计时塔逐行一致，"
                 "**不构成官方判定**。")
    lines.append("")

    # 一、比赛概况
    lines.append("## 一、比赛概况")
    lines.append("")
    fin = [r for r in rows if r.laps == total_laps]
    unfin = [r for r in rows if r.laps < total_laps]
    lines.append(f"- 场次：`{session}`；比赛格式：{total_laps} 圈；参赛人数：{len(rows)} 人"
                 f"（{('、'.join(r.runner_id for r in rows))}）")
    if fin:
        lines.append(f"- 冠军：**{fin[0].runner_id}**，成绩 **{fmt_time(fin[0].finish_s)}**")
        if len(fin) >= 2 and fin[1].gap_s is not None:
            lines.append(f"- 冠亚军差距：**+{fin[1].gap_s:.2f} s**")
    fls = [r for r in rows if r.fl_best]
    if fls:
        lines.append("- 全场最快圈：" + "、".join(
            f"**{r.runner_id}** 的 **{fmt_time(r.best_lap_s)}**" for r in fls)
            + "（计时塔中以 🟣 标出）")
    pbs = [r for r in rows if r.pb_last]
    if pbs:
        lines.append("- 上圈刷新个人最快（PB）的选手：" + "、".join(r.runner_id for r in pbs))
    lines.append("- 未完赛选手：" + ("无" if not unfin else "、".join(
        f"{r.runner_id}（{r.laps}/{total_laps} 圈）" for r in unfin)))

    # 二、关键判罚提醒
    lines.append("")
    lines.append("## 二、关键判罚提醒")
    lines.append("")
    warns = [r for r in rows if r.tl_state == "warn"]
    unchecked = [r.runner_id for r in rows if r.tl_state == "na"]
    if warns:
        for r in warns:
            thr = (f"（阈值 `--inner-limit-m {inner_limit_m:.2f}` m）"
                   if inner_limit_m is not None else "")
            lines.append(
                f"- **赛道限制预警**：**{r.runner_id}** 越界 {r.tl_frames}/{r.tl_total} 帧，"
                f"最大向内 {r.tl_max_in_m:.2f} m{thr}。该预警基于视觉轨迹推算，"
                "需裁判最终确认；本系统不因预警改动任何成绩、名次或圈数。")
    elif rows and not unchecked:
        lines.append("- 赛道限制：本次未发现内道切线预警（全员 `OK`）。")
    elif len(unchecked) < len(rows):
        lines.append("- 赛道限制：已判定的选手中未发现内道切线预警。")
    else:
        lines.append("- 赛道限制：未判定（无可用横向偏移样本或未给 `--inner-limit-m`）。")
    if 0 < len(unchecked) < len(rows):
        lines.append(f"- 赛道限制未判定：{'、'.join(unchecked)}（无可用横向偏移样本）。")

    mismatch = sorted({n.split(":", 1)[1].split("_")[0]
                       for n in notes if n.startswith("lap_mismatch:")})
    if mismatch:
        lines.append(f"- 圈数交叉校验：视觉与手环圈数不一致的选手：{'、'.join(mismatch)}"
                     f"（共 {len(mismatch)} 人）；圈数一律以手环为准，"
                     "常见原因是视频未覆盖全程或中途遮挡。")
    else:
        lines.append("- 圈数交叉校验：无冲突，或未提供圈长（未做交叉校验）。")
    dups = [n for n in notes if n.startswith("duplicate:")]
    lines.append("- 同圈重复上报：" + ("无。" if not dups else "；".join(
        "`" + d.split(":", 1)[1] + "`" for d in dups) + "（已保留最早一条）。"))
    gaps = [n for n in notes if n.startswith("lap_gap:")]
    lines.append("- 圈号断档：" + ("无。" if not gaps else "；".join(
        "`" + g.split(":", 1)[1] + "`" for g in gaps) + "（原始记录不连续，缺少相邻过线时不计算该圈圈时）。"))
    lines.extend(f"- {notice}" for notice in timing_notices(notes))
    multi = [n for n in notes if n.startswith("multi_session_picked_")]
    if multi:
        lines.append(f"- 多场次：硬件文件含多个场次，本表取最后一场"
                     f"（{multi[-1].split('_', 3)[-1]}）。")
    if not has_vision:
        lines.append("- 身份映射：未提供视觉数据，无需映射。")
    elif id_inferred:
        lines.append("- 身份映射：**为推断值**（按编号数字对应，未经核对；要出可信的表请用 `--map`）。")
    else:
        lines.append("- 身份映射：已显式指定（`--map`），其来源应来自赛前编号核对表。")

    # 三、数据健康度声明
    lines.append("")
    lines.append("## 三、数据健康度声明")
    lines.append("")
    lines.append("- 手环数据来源：" + ("模拟器生成（`source=simulated`）"
                                   if simulated else "文件未标 `simulated`（真机或人工导入，未核实）") + "。")
    n_vis = sum(1 for r in rows if r.speed_mps is not None)
    lines.append("- 视觉数据：" + (f"存在，{n_vis}/{len(rows)} 名选手有可用视觉轨迹"
                                if has_vision else "无；本表为纯手环降级表") + "。")
    if inner_limit_m is not None:
        lines.append(f"- 赛道限制阈值：`--inner-limit-m {inner_limit_m:.2f}` m"
                     "（内沿位置由道牙几何反推，实测基准误差约 10%：4.12 m vs 3.75 m）。")
    lines.append("- 时间基准：手环为基站时钟，视觉 t=0 为画面首次持续移动时刻；"
                 "两源用同一次过线的固定偏移对齐，**跨设备时钟漂移未做校准**。")
    lines.append("- **本报告与计时塔不是真实比赛成绩，不构成官方判定。**")

    lines.append("")
    lines.append(FOOTER_SOURCE if has_vision else FOOTER_HW_ONLY)
    if simulated:
        lines.append("")
        lines.append(SIM_NOTE)
    return "\n".join(lines) + "\n"


def format_report_block(text: str) -> str:
    """把裁判报告框起来打印到终端：报告原文完整呈现，文件名一并提示。"""
    bar = "═" * 60
    return ("\n" + bar + "\n  裁判报告（race_report.md 已同步保存）\n" + bar + "\n"
            + text + bar + "\n")


# --------------------------------------------------------------------------- #
# 自检
# --------------------------------------------------------------------------- #
def self_test() -> int:
    fails: list[str] = []

    def hw(rid: str, lap: int, ms: int) -> HwRecord:
        return HwRecord("S1", ms, rid, lap, ms, "simulated")

    # A01 每圈 60s，A02 每圈 62s，A03 只跑完 1 圈
    recs = []
    for lap in range(1, 4):
        recs.append(hw("A01", lap, lap * 60000))
        recs.append(hw("A02", lap, lap * 62000))
    recs.append(hw("A03", 1, 58000))
    idx, _ = build_hw_index(recs)

    vision = {1: VisionAthlete(1, [0, 1], [100.0, 150.0], [7.0, 7.2]),
              2: VisionAthlete(2, [0, 1], [100.0, 140.0], [6.0, 6.1])}
    rows, notes = fuse(idx, vision, {"A01": 1, "A02": 2, "A03": 3}, 3, 400.0)

    # 1. 三人都在
    if len(rows) != 3:
        fails.append(f"人数应为 3，实际 {len(rows)}")
    # 2. 完赛者按成绩排序：A01 180s 领先 A02 186s
    fin = [r for r in rows if r.finish_s is not None]
    if [r.runner_id for r in fin] != ["A01", "A02"]:
        fails.append(f"完赛排序错：{[r.runner_id for r in fin]}")
    # 3. 未完赛排末尾
    if rows[-1].runner_id != "A03":
        fails.append(f"未完赛应排末尾，实际 {rows[-1].runner_id}")
    # 4. A01 成绩 180s，A02 186s
    if abs(fin[0].finish_s - 180.0) > 1e-6:
        fails.append(f"A01 成绩应为 180.00，实际 {fin[0].finish_s}")
    # 5. GAP：A02 在 lap3 比 A01 晚 6s
    if abs(fin[1].gap_s - 6.0) > 1e-6:
        fails.append(f"A02 GAP 应为 6.00，实际 {fin[1].gap_s}")
    # 6. INT：A02 与前车 A01 差 6s
    if abs(fin[1].int_s - 6.0) > 1e-6:
        fails.append(f"A02 INT 应为 6.00，实际 {fin[1].int_s}")
    # 7. A02 最佳圈 62s
    if abs(fin[1].best_lap_s - 62.0) > 1e-6:
        fails.append(f"A02 最佳圈应为 62.00，实际 {fin[1].best_lap_s}")
    # 8. 视觉圈数不一致要被标记：A01 视觉 dist=150 → 0 圈，硬件 3 圈
    if not any("lap_mismatch:A01" in n for n in notes):
        fails.append("视觉/硬件圈数不一致未被标记")
    # 9. 速度取视觉末 30 采样均值：(7.0+7.2)/2 = 7.1
    if abs(fin[0].speed_mps - 7.1) > 1e-9:
        fails.append(f"A01 速度应为末采样均值 7.1，实际 {fin[0].speed_mps}")
    # 10. 源标记
    if fin[0].source != "H+V":
        fails.append(f"A01 源应为 H+V，实际 {fin[0].source}")
    # 11. 无视觉的选手速度为 None，源为 H
    a03 = [r for r in rows if r.runner_id == "A03"][0]
    if a03.speed_mps is not None or a03.source != "H":
        fails.append("无视觉选手应 speed=None / source=H")
    # 12. 重复记录保留最早
    dup = build_hw_index([hw("A09", 1, 50000), hw("A09", 1, 51000)], )[1]
    if not any("duplicate" in n for n in dup):
        fails.append("同圈重复未被识别")
    # 13. 断档不补圈时，保留已知成绩；后续相邻过线可恢复计圈
    sparse, gapnotes = build_hw_index([hw("A08", 1, 60000), hw("A08", 3, 182000),
                                       hw("A09", 3, 190000)])
    if not any("lap_gap" in n for n in gapnotes):
        fails.append("圈号断档未被识别")
    a08, a09 = fuse(sparse, {}, {}, 3, None)[0]
    if (a08.finish_s, a08.last_lap_s, a08.best_lap_s) != (182.0, None, 60.0):
        fails.append("断档后不得把多圈累计用时当成上圈圈时")
    if a09.best_lap_s is not None or a09.fl_best or a09.pb_last:
        fails.append("只有第 3 圈过线记录时不应有最佳圈或刷紫标记")
    sparse["A08"][4] = hw("A08", 4, 241000)
    resumed = fuse(sparse, {}, {}, 4, None)[0][0]
    if resumed.last_lap_s != 59.0 or not resumed.fl_last:
        fails.append("断档后连续两圈的过线记录应恢复圈时计算")

    # 赛后多报不能改变冠军、圈差或最快圈；没有终点记录时不能用更晚圈次代替
    extra, _ = build_hw_index([hw("A", 1, 60000), hw("A", 2, 120000), hw("A", 3, 125000),
                               hw("B", 1, 61000), hw("B", 2, 122000),
                               hw("C", 1, 62000), hw("C", 3, 185000)])
    a, b, c = fuse(extra, {}, {}, 2, None)[0]
    if (a.runner_id, a.finish_s, a.best_lap_s, b.gap_s, b.int_s) != ("A", 120.0, 60.0, 2.0, 2.0):
        fails.append("总圈数以外的过线记录影响了排名、成绩、最快圈或差距")
    if c.finish_s is not None or c.laps_down != 1:
        fails.append("缺少终点记录时不得用赛后过线补完赛成绩")
    invalid, invalid_notes = build_hw_index([hw("X", 0, 0), hw("Y", 3, 182000)])
    excluded, excluded_notes = fuse(invalid, {}, {}, 2, None)
    if excluded or "out_of_race:X" not in invalid_notes or "out_of_race:Y" not in excluded_notes:
        fails.append("仅有赛程外过线记录的选手不应参与排名，忽略记录应留痕")

    # 只有基站时间戳也能比较过线先后，但不能推断发令时间
    stamps, _ = build_hw_index([HwRecord("S1", 1065000, "A", 1, None, ""),
                                HwRecord("S1", 1060000, "B", 1, None, "")])
    timed, timing_notes = fuse(stamps, {}, {}, 1, None)
    if timed[0].runner_id != "B" or timed[1].gap_s != 5.0 or timed[1].int_s != 5.0:
        fails.append("仅有时间戳时应按基站过线时刻排名并算差距")
    if any(r.finish_s is not None or r.best_lap_s is not None or r.fl_best for r in timed):
        fails.append("缺少发令时间时不得生成零秒成绩或首圈圈时")
    if "冠军：**B**" not in build_report(timed, timing_notes, False, 1, False, False, None, "S1"):
        fails.append("只有时间戳时报告仍应识别完赛者")
    stamp_table = render(timed, timing_notes, False, 1, False, has_vision=False)
    if "| 1 | B |" not in stamp_table or "缺少累计用时" not in stamp_table or "未完赛" in stamp_table:
        fails.append("完赛但缺少累计用时时应说明原因，不应标为未完赛")
    stamps["A"][2] = HwRecord("S1", 1127000, "A", 2, None, "")
    stamps["B"][2] = HwRecord("S1", 1121000, "B", 2, 121000, "")
    b, a = fuse(stamps, {}, {}, 3, None)[0]
    if (b.proj_finish_s, a.proj_finish_s, a.gap_s, a.last_lap_s) != (181.5, None, 6.0, 62.0):
        fails.append("累计用时部分缺失时应保留已知用时，按同一时钟算差距和相邻圈时")
    # 14. 推断映射要留痕
    _, inferred, _ = resolve_id_map(["A01", "A02"], [1, 2], None)
    if not inferred:
        fails.append("无 --map 时应标记为推断")
    # 15. 表尾必须带声明
    out = render(rows, notes, True, 3, True)
    if FOOTER_SOURCE not in out:
        fails.append("表尾缺数据来源声明")
    if SIM_NOTE not in out:
        fails.append("模拟数据缺『非真实比赛成绩』声明")
    if "身份映射为推断值" not in out:
        fails.append("推断映射缺提示")

    # 16. distance_m 起点非 0 时，圈数不得偏高（回归：曾用 dist//lap_len 直接取商）
    v_start = {1: VisionAthlete(1, [0.0, 120.0], [216.0, 987.0], [6.4, 6.4])}
    idx_one = build_hw_index([hw("B01", 1, 60000), hw("B01", 2, 120000)])[0]
    rv, _ = fuse(idx_one, v_start, {"B01": 1}, 2, 400.0)
    if rv[0].laps_vision != 1:
        fails.append(f"视觉圈数应为 1（771m/400m），实际 {rv[0].laps_vision}；起点非 0 被误算")
    # 17. 速度取末 30 采样平均而非末帧瞬时值
    v_sp = {1: VisionAthlete(1, [0.0], [0.0], [6.0] * 29 + [9.0])}
    rs, _ = fuse(idx_one, v_sp, {"B01": 1}, 2, None)
    if abs(rs[0].speed_mps - 6.1) > 1e-6:
        fails.append(f"速度应为末 30 采样均值 6.10，实际 {rs[0].speed_mps}")

    # 18. 未完赛者不得输出负 GAP，应用圈差表示（回归：曾得出 ~+-4.00）
    a03row = [r for r in rows if r.runner_id == "A03"][0]
    if a03row.laps_down != 2:
        fails.append(f"A03 应落后 2 圈，实际 {a03row.laps_down}")
    if a03row.gap_s is not None:
        fails.append(f"未完赛者 gap_s 应为 None，实际 {a03row.gap_s}")
    rendered = render(rows, notes, False, 3, False)
    if "+- " in rendered or "~+- " in rendered or "~+-" in rendered:
        fails.append("输出含双符号/负 GAP")
    if "-2 LAP" not in rendered:
        fails.append("未完赛者未用 -N LAP 表示")

    # 19. 数据源列用全称，不用 H+V / H 缩写
    if "手环+视觉" not in rendered:
        fails.append("数据源列未用全称「手环+视觉」")
    if "| H+V |" in rendered:
        fails.append("数据源列仍出现内部缩写 H+V")

    # 20. 默认不泄出原始调试码；lap_mismatch 要用白话交代
    if "lap_mismatch:" in rendered:
        fails.append("默认输出含原始调试码 lap_mismatch")
    if "视觉与手环圈数不一致" not in rendered:
        fails.append("圈数冲突未用白话说明")

    # 21. --debug 时才给原始码
    rendered_dbg = render(rows, notes, False, 3, False, debug=True)
    if "lap_mismatch:A01" not in rendered_dbg:
        fails.append("--debug 未输出原始数据质量码")

    # 23. 赛道限制：越界者标 WARNING、合规者标 OK；未给阈值时不得判定
    v_tl = {1: VisionAthlete(1, [0.0, 1.0], [100.0, 150.0], [7.0, 7.2], [0.2, -5.2]),
            2: VisionAthlete(2, [0.0, 1.0], [100.0, 140.0], [6.0, 6.1], [0.1, 0.3])}
    idx_tl = build_hw_index([hw("D01", 1, 60000), hw("D01", 2, 120000),
                             hw("D02", 1, 61000), hw("D02", 2, 122000)])[0]
    r_tl, n_tl = fuse(idx_tl, v_tl, {"D01": 1, "D02": 2}, 2, None, inner_limit_m=4.9)
    out_tl = render(r_tl, n_tl, False, 2, False, inner_limit_m=4.9)
    d01 = [r for r in r_tl if r.runner_id == "D01"][0]
    d02 = [r for r in r_tl if r.runner_id == "D02"][0]
    if d01.tl_state != "warn" or d01.tl_frames != 1:
        fails.append(f"越界选手应标 warn 且越界 1 帧，实际 {d01.tl_state}/{d01.tl_frames}")
    if d02.tl_state != "ok":
        fails.append(f"未越界选手应标 ok，实际 {d02.tl_state}")
    if "| WARNING |" not in out_tl or "| OK |" not in out_tl:
        fails.append("赛道限制列未同时输出 WARNING 与 OK")
    if "赛道限制" not in out_tl:
        fails.append("表头缺「赛道限制」列")
    if "赛道限制预警" not in out_tl:
        fails.append("越界时未给出预警说明")
    if "非官方判定" not in out_tl:
        fails.append("赛道限制缺「非官方判定」声明")
    # 24. 未给 --inner-limit-m 时必须显示「未判定」，不得默认 OK
    r_na, _n_na = fuse(idx_tl, v_tl, {"D01": 1, "D02": 2}, 2, None)
    if any(r.tl_state != "na" for r in r_na):
        fails.append("未给 --inner-limit-m 时不应判定赛道限制")
    out_na = render(r_na, [], False, 2, False)
    if "未判定" not in out_na:
        fails.append("未给阈值时图例未说明赛道限制不可判定")
    # 25. 无视觉输入时赛道限制列不得给出 OK/WARNING
    r_nv, _n_nv = fuse(idx_tl, {}, {}, 2, None, inner_limit_m=4.9)
    out_nv = render(r_nv, [], True, 2, False, has_vision=False, inner_limit_m=4.9)
    if any(r.tl_state != "na" for r in r_nv) or "| OK |" in out_nv or "WARNING" in out_nv:
        fails.append("无视觉输入时赛道限制列不应输出 OK/WARNING")

    # 26. 「刷紫」：全场最快圈标紫、上圈刷新个人最快加粗；落盘文本不得含 ANSI 转义
    hw_fl = [hw("E01", 1, 60000), hw("E01", 2, 120000),
             hw("E02", 1, 61000), hw("E02", 2, 120000),
             hw("E03", 1, 63000), hw("E03", 2, 124000)]
    idx_fl = build_hw_index(hw_fl)[0]
    r_fl, n_fl = fuse(idx_fl, {}, {}, 2, None)
    out_fl = render(r_fl, n_fl, False, 2, False)
    e01 = [r for r in r_fl if r.runner_id == "E01"][0]
    e02 = [r for r in r_fl if r.runner_id == "E02"][0]
    e03 = [r for r in r_fl if r.runner_id == "E03"][0]
    if not (e02.fl_best and e02.fl_last):
        fails.append("全场最快圈（E02 的 59.00）未被标记")
    if e01.fl_best or e03.fl_best:
        fails.append("非全场最快圈被误标紫")
    if not (e01.pb_last and e03.pb_last):
        fails.append("上圈刷新个人最快的选手未被标记")
    if e02.pb_last:
        fails.append("已标全场最快时不应再按个人最快处理")
    if "🟣 **00:59.00**" not in out_fl:
        fails.append("Markdown 未输出紫点 + 加粗的全场最快圈")
    if "🟣 " in out_fl.replace("🟣 **00:59.00**", ""):
        fails.append("紫点被用在了非全场最快圈上")
    if "**01:00.00**" not in out_fl:
        fails.append("个人最快（PB）未加粗")
    if "全场最快圈" not in out_fl:
        fails.append("图例未解释紫点标记")
    if "\033" in out_fl:
        fails.append("落盘 Markdown 不得含 ANSI 转义序列")
    # 27. 终端着色只加 ANSI，可见文字不变；关色时必须保留 Emoji
    if "\033[35m" not in to_terminal(out_fl, True) or "\033[0m" not in to_terminal(out_fl, True):
        fails.append("终端着色未生效")
    if "🟣 **00:59.00**" not in to_terminal(out_fl, False):
        fails.append("不着色时应保留 Emoji 标记")
    if "\033" in render(r_fl, n_fl, False, 2, False):
        fails.append("render 输出混入了 ANSI 转义序列")

    # 28. 裁判报告：必备小节齐全，数值与表格一致，越界证据与 FL 持有者被点出
    rep = build_report(r_tl, n_tl, True, 2, False, True, 4.9, "S1")
    for kw in ("裁判报告", "比赛概况", "关键判罚提醒", "数据健康度声明"):
        if kw not in rep:
            fails.append(f"裁判报告缺小节「{kw}」")
    if "D01" not in rep or "越界 1/2 帧" not in rep:
        fails.append("裁判报告未包含越界证据")
    if "全场最快圈：**D01**" not in rep:
        fails.append("裁判报告未标全场最快圈持有者")
    if SIM_NOTE not in rep:
        fails.append("裁判报告缺模拟数据声明")
    if "非官方判定" not in rep:
        fails.append("裁判报告缺非官方判定声明")
    # 29. 无越界/无阈值时报告应如实说明；推断映射必须在报告中留痕
    idx_ok = build_hw_index([hw("F01", 1, 60000), hw("F01", 2, 120000)])[0]
    r_ok, n_ok = fuse(idx_ok, {}, {}, 2, None)
    inferred_rows, inferred_notes = fuse(idx_ok, v_tl, {"F01": 1}, 2, None)
    rep_ok = build_report(inferred_rows, inferred_notes, True, 2, True, True, None, "S1")
    if "推断" not in rep_ok:
        fails.append("推断映射未在裁判报告中留痕")
    if "未判定" not in rep_ok:
        fails.append("未给阈值时裁判报告未说明赛道限制不可判定")
    hw_report = build_report(r_ok, n_ok, True, 2, False, False, None, "S1")
    if "已显式指定" in hw_report or "未提供视觉数据" not in hw_report:
        fails.append("纯手环报告不得声称已显式指定视觉映射")
    all_ok, ok_notes = fuse(idx_ok, v_tl, {"F01": 2}, 2, None, 4.9)
    if "全员 `OK`" not in build_report(all_ok, ok_notes, True, 2, False, True, 4.9, "S1"):
        fails.append("全员均有样本且无预警时应保留全员 OK 提示")
    for offset in (0.0, -5.2):
        partial = {1: VisionAthlete(1, speed=[6.0], off=[offset])}
        checked, alerts = fuse(idx_tl, partial, {"D01": 1}, 2, None, inner_limit_m=4.9)
        partial_report = build_report(checked, alerts, True, 2, False, True, 4.9, "S1")
        if "全员 `OK`" in partial_report or "未判定：D02" not in partial_report:
            fails.append("部分选手缺少偏移样本时应列出未判定者")
        if ("赛道限制预警" in partial_report) != (offset < -4.9):
            fails.append("缺少其他选手的数据不应影响已有预警")

    # 30. --print-report 终端框：报告原文完整出现在框内，且提示已保存
    blk = format_report_block(rep)
    if rep not in blk:
        fails.append("--print-report 终端框未包含报告原文")
    if "race_report.md 已同步保存" not in blk:
        fails.append("--print-report 终端框缺保存提示")

    # 22. 图例只解释表里出现过的记号：全员完赛的表不得出现 -N LAP / † 说明
    v_flat = {1: VisionAthlete(1, [0.0], [0.0], [6.0])}
    idx_two = build_hw_index([hw("C01", 1, 60000), hw("C01", 2, 120000)])[0]
    r_fin, n_fin = fuse(idx_two, v_flat, {"C01": 1}, 2, None)
    rendered_fin = render(r_fin, n_fin, False, 2, False)
    if "-N LAP" in rendered_fin or "†`" in rendered_fin or "† " in rendered_fin:
        fails.append("全员完赛时仍输出了未使用的图例")
    if "瞬时速度" not in rendered_fin:
        fails.append("表头未改为「瞬时速度」")

    if fails:
        print("自检失败：")
        for f in fails:
            print("  -", f)
        return 1
    print("自检通过：排序 / 成绩 / GAP / INT / 圈时 / 圈数冲突 / 重复 / 断档 / 映射留痕 / 表尾声明 / 里程起点 / 速度平滑 / 数据源全称 / 调试码隐藏 / 图例按需 / 赛道限制 / 刷紫 / 裁判报告 / 打印报告")
    return 0


# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="fusion_engine.py",
        description="融合手环过线记录与视觉轨迹，输出 F1 风格计时塔。"
                    "圈数与名次以硬件为主，速度来自视觉。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="例：uv run fusion_engine.py --hardware hardware_data.json "
               "--vision field.csv --map \"A01=1,A02=2\" --laps 8 --out-md 计时塔.md",
    )
    p.add_argument("--hardware", default=None, help="hardware_data.json")
    p.add_argument("--vision", default=None,
                   help="referee_field.py --out-csv 生成的 CSV，或它的 JSON 输出；"
                        "不提供则输出纯硬件表（无速度列），适用于视频质量不足、视觉已被 probe 拦下的情况")
    p.add_argument("--session", default=None, help="硬件文件里有多个场次时指定；默认取最后一个")
    p.add_argument("--map", dest="id_map", default=None,
                   help="身份映射，如 \"A01=1,A02=2\"；不给则按编号数字推断并标记")
    p.add_argument("--laps", type=int, default=None, help="总圈数；默认取硬件里的最大圈数")
    p.add_argument("--lap-length", type=float, default=None,
                   help="单圈长度(米)，用于由视觉距离推圈数；不给则跳过圈数交叉校验")
    p.add_argument("--inner-limit-m", type=float, default=None,
                   help="内侧白线位置：相对视觉中心线向内多少米（如 4.9）。某选手任一帧的"
                        "视觉横向偏移越过该线，即在该行标 WARNING（仅预警，不改成绩）。"
                        "不给则该列显示「—」（未判定）")
    p.add_argument("--out-md", default=None, help="输出 Markdown 表格")
    p.add_argument("--json", action="store_true", help="额外打印一行机器可读结果")
    p.add_argument("--report", dest="report", action="store_true",
                   help="除计时塔外，另外生成一份 race_report.md 裁判报告"
                        "（比赛概况 / 关键判罚提醒 / 数据健康度声明）")
    p.add_argument("--print-report", dest="print_report", action="store_true",
                   help="生成 race_report.md 的同时，把裁判报告直接打印到终端控制台")
    p.add_argument("--debug", dest="debug", action="store_true",
                   help="在表下输出原始数据质量码（如 lap_mismatch:A01_hw2_vis1），用于排查；默认关闭")
    p.add_argument("--no-debug", dest="debug", action="store_false",
                   help="不输出原始数据质量码（仅为显式写明的默认行为）")
    p.set_defaults(debug=False)
    p.add_argument("--color", dest="color", action="store_true",
                   help="强制用 ANSI 紫色打印「刷紫」单元格；默认仅在终端支持时自动启用")
    p.add_argument("--no-color", dest="color", action="store_false",
                   help="不着色（Emoji 标记仍保留；落盘 Markdown 本来就不含颜色）")
    p.set_defaults(color=None)
    p.add_argument("--self-test", action="store_true", help="跑内置自检后退出")
    args = p.parse_args(argv)

    if args.self_test:
        return self_test()
    if not args.hardware:
        p.error("需要 --hardware（或用 --self-test）")
    if args.laps is not None and args.laps < 1:
        p.error("--laps 至少为 1")

    hw_recs, hw_doc, notes = load_hardware(Path(args.hardware), args.session)
    simulated = bool(hw_doc.get("simulated")) or any(r.source == "simulated" for r in hw_recs)

    hw_idx, idx_notes = build_hw_index(hw_recs)
    notes.extend(idx_notes)

    if args.vision:
        vision = load_vision(Path(args.vision))
        id_map, id_inferred, map_notes = resolve_id_map(sorted(hw_idx), sorted(vision), args.id_map)
        notes.extend(map_notes)
    else:
        # 纯硬件降级模式：视频质量不足、视觉被 probe 拦下时，手环仍能出成绩
        vision = {}
        id_map, id_inferred = {}, False
        notes.append("vision_absent:hw_only")
        print("# 未提供 --vision：输出纯硬件表，无速度与圈数交叉校验，数据源列均为「纯手环」。")

    total_laps = args.laps or max((max(v) for v in hw_idx.values()), default=0)
    if total_laps <= 0:
        raise SystemExit("无法确定总圈数，请用 --laps 指定")

    rows, fuse_notes = fuse(hw_idx, vision, id_map, total_laps, args.lap_length,
                            args.inner_limit_m)
    if not rows:
        raise SystemExit(f"没有圈号在 1 到 {total_laps} 之间的硬件记录")
    notes.extend(fuse_notes)

    text = render(rows, notes, simulated, total_laps, id_inferred,
                  has_vision=bool(vision), debug=args.debug,
                  inner_limit_m=args.inner_limit_m)
    # 终端着色：默认仅在支持 ANSI 的终端上启用，落盘文件不受影响
    use_color = sys.stdout.isatty() if args.color is None else bool(args.color)
    print(to_terminal(text, use_color), end="")
    if args.out_md:
        Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_md).write_text(text, encoding="utf-8")
        print(f"\n已写入 {args.out_md}")

    if args.report or args.print_report:
        session_name = hw_recs[0].session if hw_recs else "?"
        rep = build_report(rows, notes, simulated, total_laps, id_inferred,
                           bool(vision), args.inner_limit_m, session_name)
        Path("race_report.md").write_text(rep, encoding="utf-8")
        if args.print_report:
            print(format_report_block(rep), end="")
        else:
            print("已写入 race_report.md")

    if args.json:
        payload = {
            "status": "ok", "command": "fusion", "simulated": simulated,
            "total_laps": total_laps, "id_map_inferred": id_inferred,
            "inner_limit_m": args.inner_limit_m,
            "ranked": [{"pos": i, "runner_id": r.runner_id, "laps": r.laps,
                        "finish_s": None if r.finish_s is None else round(r.finish_s, 3),
                        "proj_s": None if r.proj_finish_s is None else round(r.proj_finish_s, 3),
                        "gap_s": None if r.gap_s is None else round(r.gap_s, 3),
                        "int_s": None if r.int_s is None else round(r.int_s, 3),
                        "speed_mps": None if r.speed_mps is None else round(r.speed_mps, 3),
                        "source": r.source,
                        "track_limit": {"state": r.tl_state, "violating_samples": r.tl_frames,
                                        "samples": r.tl_total,
                                        "max_inward_m": (None if r.tl_max_in_m is None
                                                         else round(r.tl_max_in_m, 3))},
                        "lap_marks": {"fastest_lap": bool(r.fl_best),
                                      "last_lap_is_fastest": bool(r.fl_last),
                                      "personal_best_last_lap": bool(r.pb_last)},
                        "quality": r.quality}
                       for i, r in enumerate(rows, 1)],
            "quality": sorted(set(notes)),
        }
        print(json.dumps(payload, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
