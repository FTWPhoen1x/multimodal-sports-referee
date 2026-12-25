# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""全自动录屏演示脚本（研发赛道 · 全模态体育辅助判罚）。

按顺序演示 4 个场景：打印标题与解说词 → 停 3 秒 → 执行核心命令。
退出码为「预期值」即视为成功——场景四的 Probe 拦截**预期退出码 2**（拦截即成功）。

**放在项目包根目录**（与 scripts/ 同级）：脚本与数据读自本包，
演示产物统一写到可写的工作目录（可由 DEMO_WORKSPACE 或系统临时目录提供）。

运行：`uv run demo_runner.py`
"""
import os
import subprocess
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parent            # 包根（脚本与数据来源）
SCRIPTS = PKG / "scripts"
BAR = "═" * 66
# 工作区：可通过环境变量 DEMO_WORKSPACE 指定；未设置时使用用户主目录下的默认位置。
WORKSPACE = Path(os.environ.get("DEMO_WORKSPACE", str(Path.home() / ".magicore" / "workspace")))
MATERIAL_8K = WORKSPACE / "demo_8k.mp4"  # 8K 演示素材（需自行放入工作区）


def writable_scratch() -> Path:
    """找一个可写目录：优先工作区，其次系统临时目录，最后当前目录。"""
    cands = [
        WORKSPACE / "_demo_output",
        Path(os.environ.get("TEMP", ".")) / "_demo_output",
        Path.cwd() / "_demo_output",
    ]
    for c in cands:
        try:
            c.mkdir(parents=True, exist_ok=True)
            probe = c / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            return c
        except OSError:
            continue
    return Path.cwd()


SCRATCH = writable_scratch()


def find_field_csv():
    """田径视觉 CSV：包内 demo_data/ 优先，其次 referee-timer-selftest/（工作区 / 包都查）。
    容错：受限环境可能拒绝读取某些路径，被拒时跳过而不是崩掉。"""
    for c in (PKG / "demo_data" / "track_field.csv",
              PKG / "referee-timer-selftest" / "field" / "field.csv",
              WORKSPACE / "referee-timer-selftest" / "field" / "field.csv"):
        try:
            if c.is_file():
                return c
        except OSError:
            continue
    return None


FIELD_CSV = find_field_csv()

SCENARIOS = [
    {
        "title": "场景一 · 田径主控出表与报告",
        "cue": "分析比赛并生成报告，带越界画线。",
        "cmd": (["uv", "run", str(SCRIPTS / "fusion_engine.py"),
                 "--hardware", str(PKG / "hardware_data.json"),
                 "--vision", str(FIELD_CSV),
                 "--map", "A01=12,A04=11,A03=10,A02=9,A05=8",
                 "--laps", "2", "--lap-length", "400", "--inner-limit-m", "4.12",
                 "--no-debug", "--print-report",
                 "--out-md", str(SCRATCH / "计时塔_演示.md")]
                if FIELD_CSV is not None else None),
        "expect": 0,
        "focus": "A01 最佳圈的 🟣 紫圈 · 「数据源」列 · 终端带框裁判报告",
    },
    {
        "title": "场景二 · 足球半自动越位：动态越位线 + 越位高亮",
        "cue": "分析足球比赛，画出越位线并提示越位球员。",
        "cmd": ["uv", "run", str(SCRIPTS / "football_poc.py"),
                "--out-image", str(SCRATCH / "offside_analysis.png")],
        "expect": 0,
        "focus": "红色动态越位线 · 红圈高亮的 A1（_demo_output\\offside_analysis.png）",
    },
    {
        "title": "场景三 · 通用球类抛物线 + 落点预测",
        "cue": "分析这个球的抛物线和落点。",
        "cmd": ["uv", "run", str(SCRIPTS / "ball_poc.py"),
                "--out-image", str(SCRATCH / "ball_landing.png")],
        "expect": 0,
        "focus": "红色抛物线 · 地面红色落点标记（_demo_output\\ball_landing.png）",
    },
    {
        "title": "场景四 · 全模态判定矩阵（足球出界/进球 + 篮球 + 羽毛球 + 网球）",
        "cue": "这套底座支持哪些项目的判罚？全部跑一遍。",
        "cmd": ["uv", "run", str(SCRIPTS / "multi_sport_demo.py")],
        "expect": 0,
        "focus": "足球越位/出界/进球 · 篮球进球/出界 · 羽毛球界外+落点 · 网球界内外 · 全部 authority=advisory",
    },
    {
        "title": "场景五 · 防造假底线：Probe 拦截劣质 8K 素材",
        "cue": "给我分析这段 8K 航拍视频，出一张计时表。",
        "cmd": ["uv", "run", str(SCRIPTS / "referee_field.py"), "probe",
                "--video", MATERIAL_8K, "--probe-windows", "8"],
        "expect": 2,   # 拦截成功 = 退出码 2（预期行为，不是失败）
        "focus": "退出码 2 · 漂移中位 6.32 % · 零成绩输出",
    },
]


def run_scene(i, sc):
    print()
    print(BAR)
    print(f"  {sc['title']}")
    print(BAR)
    print(f"\n  🎤 解说：「{sc['cue']}」")
    print(f"  🖥️  画面重点：{sc['focus']}")
    if sc["cmd"] is None:
        print("\n  ⚠ 缺演示素材（demo_data\\track_field.csv 不在包里），跳过本场景。")
        return False
    print("\n  （3 秒后自动执行…）", flush=True)
    time.sleep(3)
    print("\n>>> " + " ".join(str(c) for c in sc["cmd"]) + "\n", flush=True)
    r = subprocess.run(sc["cmd"], cwd=SCRATCH)
    ok = (r.returncode == sc["expect"])
    note = ("✓ 符合预期" + ("（拦截即成功）" if sc["expect"] != 0 else "")) if ok \
        else f"✗ 退出码 {r.returncode}（预期 {sc['expect']}）"
    print(f"\n  [{note}]", flush=True)
    time.sleep(1)
    return ok


def main():
    print(BAR)
    print("  研发赛道 · 全模态体育辅助判罚 · 全自动演示")
    print("  底线：AI 只做高危预警（advisory），判罚权永远在裁判")
    print(f"  包：{PKG}　演示产物：{SCRATCH}")
    print(BAR)
    results = [run_scene(i, sc) for i, sc in enumerate(SCENARIOS, 1)]
    print()
    print(BAR)
    print("  全部场景演示完毕：" + "、".join(f"场景{i}{'✓' if r else '✗'}" for i, r in enumerate(results, 1)))
    print(BAR)
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
