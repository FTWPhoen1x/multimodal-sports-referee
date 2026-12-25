#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""UWB 手环基站模拟器：模拟 N 名选手每跑完一圈就往 hardware_data.json 追加一条记录。

这是**模拟器**，不是硬件驱动。它不读任何 UWB 基站、不连任何手环，圈时来自脚本内部的
秒表模型。用途只有一个：在没有真机的时候把「手环数据 → 融合出成绩」这条链路跑通、
写测试、演示数据契约。

每写出的记录都带 `"source": "simulated"`，文件头也带 `"simulated": true`。这是刻意做的
冗余：只要有人把这份 JSON 里的数字当成真实比赛成绩，两层标记里总有一层会撞到他脸上。

字段契约（与 SKILL.md「多模态数据融合」一节一致）：
  session          本场次标识，一次运行一个值；跨批次追加时靠它区分比赛
  timestamp        epoch 毫秒；整个文件内单调递增，跨批次也不倒流
  runner_id        选手编号，默认 A01…A05
  lap              当前圈数，从 1 开始，每跑完一圈 +1
  race_elapsed_ms  相对本场发令的比赛用时（毫秒）；算圈速用这个，别用 timestamp 相减
  source           固定 "simulated"

注意：同一个文件里反复追加会得到多场次数据。同一 runner_id 的 lap 1 会出现多次，
所以**任何下游分析都必须先按 session 切分**，否则会把两场比赛的圈混成一场。

用法：
  uv run hardware_simulator.py --runners 5 --laps 8 --base-pace 88
  uv run hardware_simulator.py --speed 60 --out demo/hardware_data.json --reset
  uv run hardware_simulator.py --paces 85,88,91,84,95 --laps 3 --speed 120
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

SCHEMA_VERSION = 1
SOURCE_TAG = "simulated"
DEFAULT_OUT = "hardware_data.json"


# --------------------------------------------------------------------------- #
# 时间与锁
# --------------------------------------------------------------------------- #
def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


class FileLock:
    """跨进程互斥，防止两个模拟器同时写同一个文件把 JSON 写坏。

    进程崩溃留下的死锁文件会被判为过期后接管，不会永久卡住。
    """

    def __init__(self, path: Path, timeout: float = 10.0, stale: float = 60.0) -> None:
        self.path = path
        self.timeout = timeout
        self.stale = stale
        self._fd: int | None = None

    def __enter__(self) -> "FileLock":
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                self._fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(self._fd, f"{os.getpid()}".encode())
                return self
            except FileExistsError:
                try:
                    age = time.time() - self.path.stat().st_mtime
                except OSError:
                    age = 0.0
                if age > self.stale:
                    try:
                        self.path.unlink()
                    except OSError:
                        pass
                    continue
                if time.monotonic() >= deadline:
                    raise SystemExit(
                        f"等锁超时：{self.path}\n"
                        f"若有另一个模拟器正在写同一个文件，等它结束；确认没有就手动删掉这个锁文件。"
                    )
                time.sleep(0.02)

    def __exit__(self, *exc: object) -> bool:
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None
        try:
            self.path.unlink()
        except OSError:
            pass
        return False


# --------------------------------------------------------------------------- #
# 存取
# --------------------------------------------------------------------------- #
def empty_store() -> dict:
    return {
        "schema": SCHEMA_VERSION,
        "simulated": True,
        "source": SOURCE_TAG,
        "note": "本文件由 hardware_simulator.py 生成，圈时来自模拟模型，不是真实比赛成绩。",
        "created_at": _now_iso(),
        "sessions": [],
        "records": [],
    }


def last_timestamp(path: Path) -> int:
    """文件里已有的最大 timestamp，用于让新场次接在后面而不是倒流。"""
    store = load_store(path)
    return max((int(r.get("timestamp", 0)) for r in store["records"]), default=0)


def load_store(path: Path) -> dict:
    """读回已有文件。也接受裸数组形式，便于和真实基站导出的格式对接。"""
    if not path.exists() or path.stat().st_size == 0:
        return empty_store()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"{path} 不是合法 JSON，先修好或加 --reset 重建：{exc}")
    if isinstance(data, list):
        data = {**empty_store(), "records": data}
    if not isinstance(data, dict) or not isinstance(data.get("records"), list):
        raise SystemExit(f"{path} 结构不对：需要对象且含 records 数组（或直接是数组）")
    return data


def append_records(path: Path, records: list[dict], session: str | None = None) -> int:
    """追加记录并原子落盘。返回追加后的总条数。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_name(path.name + ".lock")
    with FileLock(lock):
        store = load_store(path)
        store["records"].extend(records)
        store["simulated"] = True
        store["source"] = SOURCE_TAG
        store["updated_at"] = _now_iso()
        store["record_count"] = len(store["records"])
        sessions = store.setdefault("sessions", [])
        if session and session not in sessions:
            sessions.append(session)
        if records:
            store["last_session"] = session or store.get("last_session")
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(store, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(str(tmp), str(path))
        return len(store["records"])


# --------------------------------------------------------------------------- #
# 赛程模型
# --------------------------------------------------------------------------- #
def parse_pace(text: str) -> float:
    """接受 `88`、`88.5`、`1:28` 三种写法，统一成秒。"""
    text = text.strip()
    if not text:
        raise ValueError("空的配速")
    if ":" in text:
        mm, ss = text.split(":", 1)
        return float(mm) * 60.0 + float(ss)
    return float(text)


def build_events(args) -> list[tuple[float, str, int]]:
    """生成 (比赛用时秒, 选手号, 圈数) 事件，按时间排序。"""
    rng = random.Random(args.seed)
    paces = [parse_pace(p) for p in args.paces.split(",")] if args.paces else []
    events: list[tuple[float, str, int]] = []
    for i in range(args.runners):
        rid = f"A{i + 1:02d}"
        base = paces[i % len(paces)] if paces else float(args.base_pace)
        t = 0.0
        for lap in range(1, args.laps + 1):
            # 每圈独立抖动：真实选手不会每圈一模一样
            lap_sec = base * (1.0 + rng.gauss(0.0, args.jitter))
            lap_sec = max(0.5, lap_sec)   # 仅防零/负数，不悄悄改写用户给的配速
            t += lap_sec
            events.append((t, rid, lap))
    events.sort(key=lambda e: (e[0], e[1]))
    return events


def make_record(ts: int, rid: str, lap: int, race_ms: int, session: str) -> dict:
    return {
        "session": session,              # 场次，跨批次追加时靠它切分
        "timestamp": ts,                 # epoch 毫秒
        "runner_id": rid,                # A01…
        "lap": lap,                      # 当前圈数
        "race_elapsed_ms": race_ms,      # 相对本场发令的用时
        "source": SOURCE_TAG,            # 模拟数据标记，勿删
    }


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def run(args) -> int:
    out = Path(args.out)
    if args.reset and out.exists():
        backup = out.with_name(out.name + ".bak")
        try:
            os.replace(str(out), str(backup))
            print(f"# 已把旧文件备份为 {backup.name}")
        except OSError:
            out.unlink()
    if args.reset:
        append_records(out, [])          # 建出空骨架

    events = build_events(args)
    if not events:
        print("没有可模拟的赛程", file=sys.stderr)
        return 1

    # 新场次的时间戳必须接在已有记录之后，否则文件里的时间序列会倒流。
    anchor = max(int(round(time.time() * 1000.0)), last_timestamp(out) + 1)
    session = f"S{anchor}"

    total_race = events[-1][0]
    print(f"# UWB 手环模拟器（数据为模拟，非真实成绩）")
    print(f"# 场次 {session}，选手 {args.runners} 名 × {args.laps} 圈，共 {len(events)} 条记录")
    print(f"# 预计比赛时长 {total_race:.1f}s，播放倍速 {args.speed:g}x，"
          f"实际耗时约 {total_race / max(args.speed, 1e-9):.1f}s")
    print(f"# 输出 {out}")
    if args.base_pace < 5.0 or (args.paces and min(parse_pace(p) for p in args.paces.split(",")) < 5.0):
        print("# 注意：配速低于 5 秒/圈，不具备任何比赛意义，仅测试时间推进用。")
    print()

    start_ms = float(anchor)
    prev_race = 0.0
    count = 0
    for race_sec, rid, lap in events:
        if not args.no_wait:
            gap = (race_sec - prev_race) / max(args.speed, 1e-9)
            if gap > 0:
                time.sleep(gap)
        prev_race = race_sec
        race_ms = int(round(race_sec * 1000.0))
        ts = int(start_ms) + race_ms
        rec = make_record(ts, rid, lap, race_ms, session)
        count = append_records(out, [rec], session=session)
        if not args.quiet:
            print(f"  [{race_sec:8.3f}s] {rid}  lap {lap}   ts={ts}   (累计 {count} 条)")

    print()
    print(f"# 完成：{len(events)} 条记录已写入 {out}（场次 {session}）")
    print(f"# 提示：这是模拟数据（source={SOURCE_TAG}），不得作为真实比赛成绩发布。")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="hardware_simulator.py",
        description="模拟 UWB 手环基站：每跑完一圈向 hardware_data.json 追加一条记录。"
                    "输出为模拟数据，不是真实比赛成绩。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="例：uv run hardware_simulator.py --runners 5 --laps 8 --speed 60",
    )
    p.add_argument("--out", default=DEFAULT_OUT, help=f"输出文件，默认 {DEFAULT_OUT}")
    p.add_argument("--runners", type=int, default=5, help="选手数，默认 5")
    p.add_argument("--laps", type=int, default=8, help="每人圈数，默认 8")
    p.add_argument("--base-pace", type=float, default=88.0, help="每圈基准秒数，默认 88（约 3'40\"/800m）")
    p.add_argument("--paces", default="", help="逐人配速，逗号分隔，支持 88 或 1:28；超过人数则循环")
    p.add_argument("--jitter", type=float, default=0.02, help="每圈相对抖动标准差，默认 0.02（2%%）")
    p.add_argument("--seed", type=int, default=None, help="随机种子，便于复现")
    p.add_argument("--speed", type=float, default=1.0, help="播放倍速，默认 1.0 即按真实时间推进")
    p.add_argument("--no-wait", action="store_true", help="不等待，瞬间写完全部记录（做测试用）")
    p.add_argument("--reset", action="store_true", help="先备份并清空旧文件，再从零开始")
    p.add_argument("--quiet", action="store_true", help="不逐条打印")
    args = p.parse_args(argv)

    if args.runners < 1:
        raise SystemExit("--runners 至少为 1")
    if args.laps < 1:
        raise SystemExit("--laps 至少为 1")
    if args.speed <= 0:
        raise SystemExit("--speed 必须大于 0")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
