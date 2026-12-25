# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "opencv-python", "pillow"]
# ///
"""通用球类 PoC（--mode generic 的可运行证明）。

流水线：合成/读取一段"球在空中飞"的视频 → 背景中值差分跟踪球心 →
kinematics 拟合抛物线 → predict_landing → rule_engine(generic) 出判定 → 渲染标注图。

输出：
  --out-image  抛物线 + 初速 + 预测落点 标注图（PNG，默认 落点分析.png）
  --out-video  叠加轨迹与落点预测的短片（mp4，可选）

⚠ 当前演示素材由本脚本合成（无真实比赛数据）；物理为真空抛物线模型。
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
import kinematics                                # noqa: E402
from rule_engine import KinematicsFacts, Track, get_engine   # noqa: E402

FONT = r"C:\Windows\Fonts\msyh.ttc"               # 微软雅黑（中文字体）
MPP = 0.02                                        # 合成素材比例尺（米/像素）
PY_GROUND = 470.0                                 # 地面线（像素 y，向下为正）
X0_PX = 100.0                                     # 出手点 x（像素）


# --------------------------------------------------------------------------- #
# 1) 合成素材
# --------------------------------------------------------------------------- #
def synth_video(path: Path, fps: float, seconds: float, w: int, h: int) -> dict:
    """合成一段球飞行视频：y 向上的物理 → y 向下的像素。返回物理真值。"""
    vx0, vy0, g, y0 = 4.0, 8.0, -9.81, 2.0          # 真值（m/s, m/s, m/s², m）
    bg = np.full((h, w, 3), 235, dtype=np.uint8)
    cv2.line(bg, (0, int(PY_GROUND)), (w, int(PY_GROUND)), (185, 185, 185), 2)
    rng = np.random.default_rng(7)
    t_land = (vy0 + math.sqrt(vy0 * vy0 + 2 * abs(g) * y0)) / abs(g)   # 真值落地时刻
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for k in range(int(round(seconds * fps))):
        t = k / fps
        tt = min(t, t_land)
        frame = bg.copy()
        px = X0_PX + (vx0 * tt) / MPP
        y_up = y0 + vy0 * tt + 0.5 * g * tt * tt
        py = PY_GROUND - y_up / MPP
        jx = rng.normal(0, 0.7)
        jy = rng.normal(0, 0.7)
        cv2.circle(frame, (int(round(px + jx)), int(round(py + jy))), 11, (35, 35, 35), -1)
        cv2.circle(frame, (int(round(px + jx)), int(round(py + jy))), 11, (200, 200, 200), 2)
        writer.write(frame)
    writer.release()
    return {"vx0": vx0, "vy0": vy0, "g": g, "y0": y0, "t_land": t_land,
            "x_land": (X0_PX * MPP) + vx0 * t_land}


# --------------------------------------------------------------------------- #
# 2) 视觉：背景中值差分跟踪球心
# --------------------------------------------------------------------------- #
def detect_ball(video: Path, fps_override: float | None = None
                ) -> tuple[list[float], list[float], list[float], float, np.ndarray]:
    """返回 (t[], x_px[], y_px[], fps, 干净底图)。底图 = 全帧中值（去掉运动的球）。"""
    cap = cv2.VideoCapture(str(video))
    metadata_fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    if not frames:
        raise SystemExit(f"读不到视频帧：{video}")
    fps, metadata_fps, fps_mismatch = kinematics.resolve_video_fps(metadata_fps, fps_override)
    if fps_mismatch:
        print(f"# 警告：指定帧率 {fps:.2f} 与视频元数据帧率 {metadata_fps:.2f} 不一致；"
              f"时间戳按 {fps:.2f} fps 计算。", flush=True)
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    bg = np.median(np.stack(grays), axis=0).astype(np.uint8)
    ts, xs, ys = [], [], []
    for k, gray in enumerate(grays):
        diff = cv2.absdiff(gray, bg)
        _, m = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(c) < 15:
            continue
        mm = cv2.moments(c)
        if mm["m00"] == 0:
            continue
        ts.append(k / fps)
        xs.append(mm["m10"] / mm["m00"])
        ys.append(mm["m01"] / mm["m00"])
    return ts, xs, ys, fps, cv2.cvtColor(bg, cv2.COLOR_GRAY2BGR)


# --------------------------------------------------------------------------- #
# 3) 中文标注（cv2 不支持中文，用 PIL + 系统字体）
# --------------------------------------------------------------------------- #
def draw_cn(img_bgr, lines, size=30):
    """在 BGR 图上按行画中文文字。lines = [(text, (x, y), bgr_color), ...]"""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(im)
    font = ImageFont.truetype(FONT, size)
    for text, xy, c in lines:
        dr.text(xy, text, font=font, fill=(int(c[2]), int(c[1]), int(c[0])))
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main() -> int:
    p = argparse.ArgumentParser(prog="ball_poc.py", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", default=None, help="已有素材；不给则现场合成")
    p.add_argument("--out-image", default="落点分析.png")
    p.add_argument("--out-video", default=None)
    p.add_argument("--fps", type=float, default=None,
                   help="覆盖帧率；合成视频缺省 60 fps，已有视频缺省读取元数据")
    p.add_argument("--seconds", type=float, default=2.5)
    args = p.parse_args()
    synth_fps = args.fps if args.fps is not None else 60.0

    work = Path("referee-timer-selftest")
    work.mkdir(parents=True, exist_ok=True)

    # 1) 素材
    if args.video:
        video = Path(args.video)
        truth = None
        print(f"# 使用已有素材：{video}")
    else:
        video = work / "ball_flight.mp4"
        truth = synth_video(video, synth_fps, args.seconds, 960, 540)
        print(f"# 已合成球飞视频：{video}（真值 初速 {math.hypot(truth['vx0'], truth['vy0']):.2f} m/s，"
              f"落点 x={truth['x_land']:.2f} m）")

    # 2) 视觉：跟踪球心
    ts, xs, ys, fps, bg = detect_ball(video, args.fps)
    print(f"# 检测到球心轨迹 {len(ts)} 帧（{fps:.0f} fps）")
    if len(ts) < 5:
        raise SystemExit("检测到的球轨迹过少，无法拟合")

    # 3) 换算到米（y 向上），取空中段做拟合
    x_m = [px * MPP for px in xs]
    y_up = [(PY_GROUND - py) * MPP for py in ys]
    air = [i for i, yy in enumerate(y_up) if yy > 0.05]     # 去掉落地后的静止帧
    t_air = [ts[i] for i in air]
    x_air = [x_m[i] for i in air]
    y_air = [y_up[i] for i in air]
    fit = kinematics.fit_projectile(t_air, x_air, y_air)
    land = kinematics.predict_landing(fit, 0.0)
    peak = kinematics.peak_speed(fit, land[0] if land else None)
    print(f"# 抛物线拟合：vx={fit.vx:.2f} vy0={fit.vy0:.2f} ay={fit.ay:.2f}（理论≈-9.81）R²={fit.r2:.4f}")

    # 4) 规则引擎（generic 模式）出判定
    facts = KinematicsFacts(tracks=[Track("ball", t=t_air, x=x_air, y=y_air)],
                            meta={"fps": fps, "mpp": MPP})
    engine = get_engine("generic", ground_y=0.0, gravity=9.81)
    verdicts = engine.evaluate(facts)
    print("\n══ 规则引擎（--mode generic）判定 ══")
    for v in verdicts:
        print(f"  [{v.level}] {v.message}  · authority={v.authority}")

    # 5) 渲染标注图（抛物线 + 初速 + 预测落点）
    img = bg.copy()
    for (px, py) in zip(xs, ys):
        cv2.circle(img, (int(round(px)), int(round(py))), 4, (200, 120, 0), -1)
    # 拟合抛物线（飞行区间）
    pts = []
    t1 = land[0] if land else (t_air[-1] if t_air else 2.0)
    for tt in np.linspace(t_air[0], t1, 120):
        px = fit.x_at(tt) / MPP
        py = PY_GROUND - fit.y_at(tt) / MPP
        pts.append((int(round(px)), int(round(py))))
    if len(pts) >= 2:
        cv2.polylines(img, [np.array(pts, np.int32).reshape(-1, 1, 2)], False, (0, 0, 255), 3)
    # 落点标记
    if land:
        lx, ly = int(round(land[1] / MPP)), int(round(PY_GROUND))
        cv2.drawMarker(img, (lx, ly), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 34, 3)
        cv2.circle(img, (lx, ly), 15, (0, 0, 255), 3)
    labels = [
        (f"初速：{fit.launch_speed():.2f} m/s", (22, 22), (0, 0, 210)),
        (f"峰值球速：{peak:.2f} m/s", (22, 60), (0, 0, 210)),
        ((f"预测落点：x = {land[1]:.2f} m（t = {land[0]:.2f} s）" if land else "无法预测落点"),
         (22, 98), (0, 0, 210)),
        ("模式：--mode generic（通用球类）", (22, 500), (90, 90, 90)),
    ]
    img = draw_cn(img, labels)
    # cv2.imwrite 对中文路径在 Windows 上可能静默失败，改用 imencode + tofile
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise SystemExit("标注图编码失败")
    buf.tofile(args.out_image)
    print(f"\n已写出标注图：{args.out_image}")

    # 6) 可选：叠加视频
    if args.out_video:
        cap = cv2.VideoCapture(str(video))
        frames = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
        cap.release()
        writer = cv2.VideoWriter(args.out_video, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                 (frames[0].shape[1], frames[0].shape[0]))
        for k, fr in enumerate(frames):
            for pt in pts:
                cv2.circle(fr, pt, 2, (0, 0, 255), -1)
            for j in range(min(k + 1, len(xs))):
                cv2.circle(fr, (int(round(xs[j])), int(round(ys[j]))), 4, (200, 120, 0), -1)
            if land:
                lx, ly = int(round(land[1] / MPP)), int(round(PY_GROUND))
                cv2.drawMarker(fr, (lx, ly), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 30, 2)
            writer.write(fr)
        writer.release()
        print(f"已写出叠加视频：{args.out_video}")

    if truth:
        if land:
            print(f"\n[对照真值] 落点预测 {land[1]:.2f} m vs 真值 {truth['x_land']:.2f} m，"
                  f"误差 {abs(land[1] - truth['x_land']):.3f} m；"
                  f"初速 {fit.launch_speed():.2f} vs 真值 {math.hypot(truth['vx0'], truth['vy0']):.2f} m/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
