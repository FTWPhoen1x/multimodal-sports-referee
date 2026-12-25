# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""主控（裁判长入口）：一句自然语言指令串起「体检 → 视觉分析 → 融合出表/报告」。

用法：
  uv run scripts/main_agent.py "分析比赛并生成报告，带越界画线" `
    --video 场地赛.mp4 --hardware hardware_data.json `
    --map "A01=1,A02=2" --laps 2 --lap-length 400

意图识别（关键词 → 动作，命中的就做，不命中的就不做）：
  「越界」「画线」「track limit」「赛道限制」「警戒线」 → 视觉侧加 --track-limits（叠加内道警戒线与越界标红）
  「报告」「总结」「report」                           → 融合侧加 --print-report（生成并打印裁判报告）

硬闸门（不可绕过）：
  probe 素材体检不通过（退出码 2）→ 立即中断，绝不进入视觉分析与融合出表；
  field 的检测器饱和守卫（退出码 3）→ 同样中断。宁可报错，也不出一张不可信的表。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIELD = HERE / "referee_field.py"
FUSION = HERE / "fusion_engine.py"


def _run(argv: list[str], capture: bool = False) -> tuple[int, str]:
    """以 uv run 调子脚本（各自解析 PEP 723 依赖），返回 (退出码, stdout)。"""
    cmd = ["uv", "run", str(argv[0]), *argv[1:]]
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    if capture:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        if r.stdout:
            print(r.stdout, end="")
        if r.stderr:
            print(r.stderr, end="", file=sys.stderr)
        return r.returncode, r.stdout
    return subprocess.run(cmd).returncode, ""


def _last_json(stdout: str) -> dict:
    """取子脚本输出的最后一行 JSON（emit_json 打在最后）。"""
    for line in reversed(stdout.strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    return {}


def _detect_mode(text: str) -> str:
    """按自然语言指令识别运动模式。"""
    t = text.lower()
    if any(k in t for k in ("越位", "足球", "football", "offside")):
        return "football"
    if any(k in t for k in ("抛物线", "落点", "篮球", "羽毛球", "排球", "generic", "球类")):
        return "generic"
    return "track"


def _run_mode_football(args, text: str) -> int:
    print("══ 主控 · 足球（半自动越位 SAOT）══")
    print(f"指令：{text or '（未给）'}　模式：football")
    # 输出名用 ASCII：主控经嵌套 uv run 调子脚本时，中文文件名可能在子进程链里被误读成乱码
    out_img = args.out_image or "offside_analysis.png"
    cmd = [HERE / "football_poc.py", "--out-image", out_img]
    if args.out_video:
        cmd += ["--out-video", args.out_video]
    code, _ = _run(cmd)
    if code == 0:
        print(f"\n══ 主控完成（football）══  标注图：{out_img}")
    return code


def _run_mode_generic(args, text: str) -> int:
    print("══ 主控 · 通用球类（抛物线 / 落点 / 峰值球速）══")
    print(f"指令：{text or '（未给）'}　模式：generic")
    # 输出名用 ASCII：同上，避免嵌套调用时的中文文件名乱码
    out_img = args.out_image or "ball_landing.png"
    cmd = [HERE / "ball_poc.py", "--out-image", out_img]
    if args.video:
        cmd += ["--video", args.video]
    if args.out_video:
        cmd += ["--out-video", args.out_video]
    code, _ = _run(cmd)
    if code == 0:
        print(f"\n══ 主控完成（generic）══  标注图：{out_img}")
    return code


def main() -> int:
    p = argparse.ArgumentParser(prog="main_agent.py", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", nargs="?", default="",
                   help="自然语言指令，如「分析比赛并生成报告，带越界画线」")
    p.add_argument("--video", default=None, help="俯拍视频路径（track 不给则纯手环降级；football/generic 用剧本合成）")
    p.add_argument("--hardware", default=None, help="手环过线 JSON（track 模式必填；football/generic 不需要）")
    p.add_argument("--map", dest="id_map", default=None, help='身份映射，如 "A01=1,A02=2"')
    p.add_argument("--laps", type=int, default=2)
    p.add_argument("--lap-length", type=float, default=400.0)
    p.add_argument("--distance", type=float, default=800.0)
    p.add_argument("--work-width", type=int, default=1600)
    p.add_argument("--out-md", default="计时塔_主控.md")
    p.add_argument("--out-video", default="叠加_主控.mp4")
    p.add_argument("--out-csv", default="field_主控.csv")
    p.add_argument("--out-image", default=None, help="football/generic 模式的标注图（默认按模式起名）")
    p.add_argument("--mode", default=None, choices=["track", "football", "generic"],
                   help="运动模式；不给则按自然语言指令自动识别")
    args = p.parse_args()

    text = args.command
    mode = (args.mode or _detect_mode(text)).lower()
    if mode == "football":
        return _run_mode_football(args, text)
    if mode == "generic":
        return _run_mode_generic(args, text)
    if not args.hardware:
        p.error("track 模式需要 --hardware（football / generic 模式不需要）")
    want_tl = any(k in text for k in ("越界", "画线", "track limit", "track-limit", "赛道限制", "警戒线"))
    want_report = any(k in text for k in ("报告", "总结", "report"))

    print("══ 主控 · 径赛双源计时 ══")
    print(f"指令：{text or '（未给，跑默认全流程）'}")
    print(f"意图：越界画线={'开' if want_tl else '关'}　裁判报告={'开' if want_report else '关'}")

    vision_csv = None
    band_half = None
    if args.video:
        # 阶段 1：素材体检（硬闸门，不可跳过）
        print("\n── 阶段 1/3：素材体检（probe，硬闸门）──")
        code, _ = _run([FIELD, "probe", "--video", args.video])
        if code != 0:
            print("\n⛔ 已拦截：素材体检未通过（退出码 2）。"
                  "不进入视觉分析、不融合出表——绝不硬出一张不可信的表。")
            return 2

        # 阶段 2：视觉分析（field，含检测器饱和守卫）
        print("\n── 阶段 2/3：视觉分析（field）──")
        field_argv = [FIELD, "field", "--video", args.video,
                      "--out-csv", args.out_csv, "--work-width", str(args.work_width),
                      "--distance", str(args.distance), "--laps", str(args.laps)]
        if want_tl:
            field_argv += ["--out-video", args.out_video, "--track-limits"]
        code, out = _run(field_argv, capture=True)
        if code != 0:
            print("\n⛔ 已拦截：视觉分析未通过（检测器饱和或未跟踪到选手，退出码非 0）。中断。")
            return 3
        vision_csv = args.out_csv
        band_half = _last_json(out).get("band_half_m")
    else:
        print("\n── 视觉侧：未提供 --video，走纯手环降级（速度列与赛道限制列将为「—」）──")

    # 阶段 3：融合出表 / 报告
    print("\n── 阶段 3/3：融合出表（fusion_engine）──")
    fusion_argv = [FUSION, "--hardware", args.hardware,
                   "--laps", str(args.laps), "--lap-length", str(args.lap_length),
                   "--no-debug", "--out-md", args.out_md]
    if vision_csv:
        fusion_argv += ["--vision", vision_csv]
    if args.id_map:
        fusion_argv += ["--map", args.id_map]
    if band_half:
        fusion_argv += ["--inner-limit-m", str(band_half)]
    if want_report:
        fusion_argv += ["--print-report"]
    code, _ = _run(fusion_argv)
    if code == 0:
        print("\n══ 主控完成 ══")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
