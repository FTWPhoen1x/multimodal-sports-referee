# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "opencv-python", "pillow"]
# ///
"""足球半自动越位（SAOT）PoC（--mode football 的可运行证明）。

流水线：合成一段俯视足球视频（红=进攻、蓝=防守）→ 按颜色检测球员 →
逐帧计算动态越位线（倒数第二名防守队员的 x）→ 判定进攻球员是否越位 →
rule_engine(football) 出判定 → 渲染叠加视频与标注图。

输出：
  --out-image  动态越位线 + 越位高亮 标注图（PNG，默认 越位分析.png）
  --out-video  叠加动态越位线的短片（mp4，可选）

⚠ 当前演示素材由本脚本合成（无真实比赛数据）；越位判定为几何规则（SAOT 思路），
   只预警、不构成官方判定，需 VAR / 裁判最终确认。
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rule_engine import KinematicsFacts, Track, get_engine   # noqa: E402

FONT = r"C:\Windows\Fonts\msyh.ttc"
SCALE = 7.5                                        # px / m
OX, OY = 86.0, 15.0                                # 场地在画面里的偏移（px）
HALF_X = 52.5                                      # 中线（米）

# 球员剧本：subject, 起始 (x, y)（米）, x 方向速度（m/s）, 颜色键
PLAYERS = [
    ("def:D1", 103.0, 34.0, 0.0),   # 门将（最后一名防守）
    ("def:D2", 90.0, 30.0, 0.5),    # 越位线设定者（倒数第二），缓慢上抢
    ("def:D3", 88.0, 40.0, 0.0),    # 其余防守
    ("att:A1", 85.0, 33.0, 8.0),    # 前插的进攻（会越过越位线）
    ("att:A2", 87.0, 45.0, 0.5),    # 站桩的进攻（始终不越位）
]
ATT_BGR = (50, 50, 230)
DEF_BGR = (220, 110, 50)
FIELD_BGR = (55, 145, 55)


def m2px(xm, ym):
    return int(round(OX + xm * SCALE)), int(round(OY + ym * SCALE))


def pitch(w, h):
    img = np.full((h, w, 3), FIELD_BGR, dtype=np.uint8)
    # 边线
    cv2.rectangle(img, m2px(0, 0), m2px(105, 68), (235, 235, 235), 2)
    # 中线
    cv2.line(img, m2px(HALF_X, 0), m2px(HALF_X, 68), (235, 235, 235), 2)
    cv2.circle(img, m2px(HALF_X, 34), int(9.15 * SCALE), (235, 235, 235), 2)
    # 禁区（攻方在右侧 x=105）
    cv2.rectangle(img, m2px(105 - 16.5, 34 - 20.15), m2px(105, 34 + 20.15), (235, 235, 235), 2)
    cv2.rectangle(img, m2px(105 - 5.5, 34 - 9.15), m2px(105, 34 + 9.15), (235, 235, 235), 2)
    return img


def synth_video(path: Path, fps: float, seconds: float) -> tuple[list, list]:
    """生成俯视球场视频。返回 (frames, players_meta)。"""
    w, h = 960, 540
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    frames = []
    total = int(round(seconds * fps))
    for k in range(total):
        t = k / fps
        img = pitch(w, h)
        for subj, x0, y0, vx in PLAYERS:
            x = min(x0 + vx * t, 103.5)
            px, py = m2px(x, y0)
            color = ATT_BGR if subj.startswith("att") else DEF_BGR
            cv2.circle(img, (px, py), 11, color, -1)
            cv2.circle(img, (px, py), 11, (240, 240, 240), 2)
        frames.append(img)
        writer.write(img)
    writer.release()
    return frames, PLAYERS


def detect_players(frames):
    """按颜色检测球员质心。返回 {subject_prefix: [(t, xm, ym), ...]}，按时间排序。"""
    out = {"att": [], "def": []}
    fps = 30.0
    for k, img in enumerate(frames):
        b, g, r = img[:, :, 0], img[:, :, 1], img[:, :, 2]
        red = ((r > 170) & (r > b.astype(int) + 90)).astype(np.uint8) * 255
        blue = ((b > 170) & (b > r.astype(int) + 90)).astype(np.uint8) * 255
        for mask, key in ((red, "att"), (blue, "def")):
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                if cv2.contourArea(c) < 30:
                    continue
                mm = cv2.moments(c)
                if mm["m00"] == 0:
                    continue
                px, py = mm["m10"] / mm["m00"], mm["m01"] / mm["m00"]
                out[key].append((k / fps, (px - OX) / SCALE, (py - OY) / SCALE))
    return out


def assign_tracks(dets):
    """把逐帧检测按最近邻连成每人一条轨迹。返回 {side: [ [(t,xm),...], ... ]}。"""
    # 简化：用起始 y 与起始 x 排序后，按“最近位置”贪心归属。合成素材人数少、分得开。
    result = {"att": [], "def": []}
    for side, pts in dets.items():
        if not pts:
            continue
        first = sorted(pts, key=lambda p: p[0])[:len(PLAYERS)]
        # 用首帧把轨迹条数定下来
        first_frame = min(p[0] for p in pts)
        seeds = sorted([p for p in pts if abs(p[0] - first_frame) < 1e-6], key=lambda p: p[2])
        tracks = [[s] for s in seeds]
        for p in sorted(pts, key=lambda p: p[0]):
            if abs(p[0] - first_frame) < 1e-6:
                continue
            # 归到最近的种子轨迹
            j = min(range(len(tracks)), key=lambda j: (tracks[j][-1][1] - p[1]) ** 2 + (tracks[j][-1][2] - p[2]) ** 2)
            tracks[j].append(p)
        result[side] = tracks
    return result


def offside_line(def_xs, direction=1.0):
    """倒数第二名防守队员的 x。"""
    xs = sorted(def_xs, reverse=(direction > 0))
    return xs[1] if len(xs) >= 2 else (xs[0] if xs else None)


def draw_cn(img_bgr, lines, size=28):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(im)
    font = ImageFont.truetype(FONT, size)
    for text, xy, c in lines:
        dr.text(xy, text, font=font, fill=(int(c[2]), int(c[1]), int(c[0])))
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def render_frame(base, att_pts, def_pts, line_x, offside_ids, ts, labels=None, cn=False):
    img = base.copy()
    # 动态越位线（红）
    if line_x is not None:
        lx = int(round(OX + line_x * SCALE))
        cv2.line(img, (lx, int(OY)), (lx, int(OY + 68 * SCALE)), (0, 0, 255), 3)
    # 防守（蓝）
    for (x, y) in def_pts:
        px, py = m2px(x, y)
        cv2.circle(img, (px, py), 11, DEF_BGR, -1)
        cv2.circle(img, (px, py), 11, (240, 240, 240), 2)
    # 进攻（红）；越位者加红圈高亮
    for idx, (x, y) in enumerate(att_pts):
        px, py = m2px(x, y)
        cv2.circle(img, (px, py), 11, ATT_BGR, -1)
        cv2.circle(img, (px, py), 11, (240, 240, 240), 2)
        if idx in offside_ids:
            cv2.circle(img, (px, py), 19, (0, 0, 255), 4)
            if not cn:
                cv2.putText(img, "OFFSIDE", (px + 16, py - 14),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
    if cn and labels:
        img = draw_cn(img, labels)
    return img


def main() -> int:
    p = argparse.ArgumentParser(prog="football_poc.py", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-image", default="越位分析.png")
    p.add_argument("--out-video", default=None)
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--seconds", type=float, default=2.0)
    args = p.parse_args()

    work = Path("referee-timer-selftest")
    work.mkdir(parents=True, exist_ok=True)
    video = work / "football_offside.mp4"

    # 1) 合成素材
    frames, meta = synth_video(video, args.fps, args.seconds)
    print(f"# 已合成俯视球场视频：{video}（{len(frames)} 帧，{args.fps:.0f} fps）")

    # 2) 检测球员
    dets = detect_players(frames)
    print(f"# 检测到 进攻 {len(dets['att'])} 点、防守 {len(dets['def'])} 点")

    # 3) 逐帧动态越位线 + 叠加视频
    n_att = sum(1 for m in meta if m[0].startswith("att"))
    writer = None
    if args.out_video:
        writer = cv2.VideoWriter(args.out_video, cv2.VideoWriter_fourcc(*"mp4v"), args.fps,
                                 (frames[0].shape[1], frames[0].shape[0]))
    last = None
    for k, img in enumerate(frames):
        t = k / args.fps
        # 该帧各球员位置（由剧本的匀速模型得到；真实场景来自检测）
        att_pts = []
        def_pts = []
        for subj, x0, y0, vx in meta:
            x = min(x0 + vx * t, 103.5)
            (att_pts if subj.startswith("att") else def_pts).append((x, y0))
        line = offside_line([x for (x, _) in def_pts], direction=1.0)
        off_ids = {i for i, (x, _) in enumerate(att_pts) if line is not None and x > line and x > HALF_X}
        frame_out = render_frame(img, att_pts, def_pts, line, off_ids, t)
        if writer is not None:
            writer.write(frame_out)
        last = (img, att_pts, def_pts, line, off_ids, t)
    if writer is not None:
        writer.release()
        print(f"已写出叠加视频：{args.out_video}")

    # 4) 末帧：规则引擎出判定 + 标注图
    base, att_pts, def_pts, line, off_ids, t = last
    # 构造 facts：每条轨迹取末帧位置
    facts_tracks = []
    ai = di = 0
    for subj, x0, y0, vx in meta:
        x = min(x0 + vx * t, 103.5)
        facts_tracks.append(Track(subj, t=[0.0, t], x=[x0, x], y=[y0, y0]))
    facts = KinematicsFacts(tracks=facts_tracks, meta={"fps": args.fps, "scale_px_per_m": SCALE})
    eng = get_engine("football", attack_direction=1.0, half_x=HALF_X)
    verdicts = eng.evaluate(facts)
    print("\n══ 规则引擎（--mode football）判定 ══")
    for v in verdicts:
        print(f"  [{v.level}] {v.subject} · {v.message}  · authority={v.authority}")

    # 标注图（中文）
    labels = [
        (f"动态越位线：x = {line:.2f} m", (20, 20), (0, 0, 220)),
        (f"红线随倒数第二名防守队员移动（当前防守 {len(def_pts)} 人）", (20, 56), (90, 90, 90)),
        (f"疑似越位：{len(off_ids)} 人（红圈高亮）" if off_ids else "无人越位", (20, 92), (0, 0, 220)),
        ("模式：--mode football（半自动越位 SAOT）", (20, 506), (90, 90, 90)),
    ]
    img_out = render_frame(base, att_pts, def_pts, line, off_ids, t, labels=labels, cn=True)
    # cv2.imwrite 对中文路径可能失败，用 imencode + tofile
    ok, buf = cv2.imencode(".png", img_out)
    if not ok:
        raise SystemExit("标注图编码失败")
    buf.tofile(args.out_image)
    print(f"\n已写出标注图：{args.out_image}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
