#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "opencv-python-headless>=4.9"]
# ///
"""referee-timer 多人方案（场地赛）：把俯拍里所有选手逐帧定位、跟踪，输出 F1 式计时塔。

与 referee_overlay.py 的分工：那边是「一条走廊一个选手、直线跑」；这边不预设道次，
自动拟合跑道中心线，把每个人的位置换算成沿跑道走过的弧长，再据此排名、记圈、算差距。

子命令：
  field    分析实拍录像
  selftest 生成已知真值的合成场地赛，跑完整链路并与真值对比

计时塔字段与 F1 转播口径对齐：POS / CODE / GAP / INT / LAPS / 上圈 / 最佳圈 / 速度。
「预测完赛」是跑步比赛必需的增补列，表下会注明。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

INF = float("inf")


# ---------------------------------------------------------------- 通用

def fmt_time(sec: float | None) -> str:
    """12.34 秒 -> 00:12.34"""
    if sec is None or not math.isfinite(sec):
        return "—"
    if sec < 0:
        sec = 0.0
    m = int(sec // 60)
    return f"{m:02d}:{sec - m * 60:05.2f}"


def fmt_gap(sec: float | None) -> str:
    if sec is None or not math.isfinite(sec):
        return "—"
    return f"{sec:+.2f}"


def emit_json(payload: dict) -> None:
    print(json.dumps(payload, ensure_ascii=False))


def wrap_to(x, L: float):
    """把差值折到 [-L/2, L/2)，用于环形跑道上的连续比较。"""
    return (x + L / 2.0) % L - L / 2.0


# ---------------------------------------------------------------- 椭圆 / 跑道中心线

@dataclass
class Ellipse:
    cx: float
    cy: float
    a: float          # 半长轴（像素）
    b: float          # 半短轴（像素）
    rot: float        # 长轴相对 x 轴的角度（弧度）

    def points(self, n: int) -> np.ndarray:
        t = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
        x = self.a * np.cos(t)
        y = self.b * np.sin(t)
        ca, sa = math.cos(self.rot), math.sin(self.rot)
        return np.stack([self.cx + ca * x - sa * y, self.cy + sa * x + ca * y], axis=1)


def fit_ellipse(pts: np.ndarray, iters: int = 4) -> tuple[Ellipse, float]:
    """直接最小二乘拟合椭圆，外层按残差反复加权以压掉观众/工作人员这类离群点。

    拟合前必须把坐标平移到原点并缩放到单位量级：像素坐标下 x² 能到 10⁵，
    不做归一化时 3x3 广义特征问题会退化成「特征值全是 0」，特征向量就是随机方向。
    返回 (椭圆, 残差 RMS 像素)。
    """
    if len(pts) < 10:
        raise RuntimeError(f"前景点太少（{len(pts)}），拟合不出跑道形状")
    mx = float(pts[:, 0].mean())
    my = float(pts[:, 1].mean())
    sc = float(np.sqrt((((pts[:, 0] - mx) ** 2 + (pts[:, 1] - my) ** 2)).mean()))
    if not math.isfinite(sc) or sc < 1e-9:
        raise RuntimeError("前景点分布退化，无法拟合")
    q = np.stack([(pts[:, 0] - mx) / sc, (pts[:, 1] - my) / sc], axis=1)
    e, _ = _fit_conic_ellipse(q, iters)
    ell = Ellipse(mx + e.cx * sc, my + e.cy * sc, e.a * sc, e.b * sc, e.rot)
    dist = dist_to_polyline(pts, ell.points(1024))
    rms = float(np.sqrt((dist ** 2).mean()))
    return ell, rms


def _fit_conic_ellipse(pts: np.ndarray, iters: int) -> tuple[Ellipse, float]:
    """Halir–Flusser 3x3 广义特征问题解，输入应该是归一化后的坐标。"""
    w = np.ones(len(pts))
    ell: Ellipse | None = None
    rms = float("nan")
    for _ in range(iters):
        x = pts[:, 0]
        y = pts[:, 1]
        d1 = np.stack([x * x, x * y, y * y], axis=1)
        d2 = np.stack([x, y, np.ones_like(x)], axis=1)
        s1 = d1.T @ (w[:, None] * d1)
        s2 = d1.T @ (w[:, None] * d2)
        s3 = d2.T @ (w[:, None] * d2)
        try:
            t = -np.linalg.solve(s3, s2.T)
        except np.linalg.LinAlgError as exc:
            raise RuntimeError("椭圆拟合病态：前景点分布太差") from exc
        m = s1 + s2 @ t
        # M = S1 + S2·T 本身已经是对称矩阵（S2·T = -S2·S3⁻¹·S2ᵀ），不需要再对非对角项做
        # “二分”处理；多那一步会把矩阵改掉，拟合出来的椭圆比真实形状圆得多，
        # 而且只在椭圆有旋转时才看得出来。
        c1 = np.array([[0.0, 0.0, 2.0], [0.0, -1.0, 0.0], [2.0, 0.0, 0.0]])
        evals, evecs = np.linalg.eig(np.linalg.solve(m, c1))
        evals, evecs = evals.real, evecs.real
        cond = 4.0 * evecs[0] * evecs[2] - evecs[1] ** 2
        good = np.nonzero(cond > 0)[0]
        if good.size == 0:
            raise RuntimeError("椭圆拟合失败：数据不像闭合环")
        # 真有多个合法候选时，用实际残差挑，不依赖特征值符号（两个特征方向的符号是相反的）
        probe = pts[::max(1, len(pts) // 200)]
        best: tuple[float, Ellipse] | None = None
        for k in good:
            a1 = evecs[:, k]
            cand = _conic_to_ellipse(a1, t @ a1)
            r = float(np.sqrt((dist_to_polyline(probe, cand.points(512)) ** 2).mean()))
            if best is None or r < best[0]:
                best = (r, cand)
        assert best is not None
        ell = best[1]
        dist = dist_to_polyline(pts, ell.points(512))
        rms = float(np.sqrt((dist ** 2).mean()))
        scale = float(np.median(dist)) + 1e-9
        w = 1.0 / (1.0 + (dist / (2.5 * scale)) ** 2)
    assert ell is not None
    return ell, rms


def _conic_to_ellipse(a1: np.ndarray, a2: np.ndarray) -> Ellipse:
    """conic 系数 -> 中心/半轴/转角。"""
    a, b, c = [float(v) for v in a1]
    d, e, f = [float(v) for v in a2]
    den = b * b - 4 * a * c
    cx = (2 * c * d - b * e) / den
    cy = (2 * a * e - b * d) / den
    f0 = a * cx * cx + b * cx * cy + c * cy * cy + d * cx + e * cy + f
    vals, vecs = np.linalg.eigh(np.array([[a, b / 2.0], [b / 2.0, c]]))
    semi = np.sqrt(np.maximum(-f0 / vals, 1e-12))
    j = int(np.argmax(semi))
    return Ellipse(cx, cy, float(semi[j]), float(semi[1 - j]),
                   math.atan2(vecs[1, j], vecs[0, j]))


def dist_to_polyline(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    n = len(poly)
    step = max(1, n // 64)
    coarse = poly[::step]
    d2 = ((pts[:, None, :] - coarse[None, :, :]) ** 2).sum(-1)
    jc = d2.argmin(1) * step
    off = np.arange(-step, step + 1)
    cand = (jc[:, None] + off[None, :]) % n
    d2b = ((pts[:, None, :] - poly[cand]) ** 2).sum(-1)
    k = d2b.argmin(1)
    return np.sqrt(np.maximum(d2b[np.arange(len(pts)), k], 0.0))


class TrackPath:
    """跑道中心线：折线 + 弧长表 + 切线/法线 + 局部曲率半径。"""

    def __init__(self, ell: Ellipse, track_length_m: float | None = None,
                 mpp: float | None = None, lap_m: float | None = None, n: int = 2048):
        self.ell = ell
        self.pts = ell.points(n)
        self.n = n
        d = np.roll(self.pts, -1, axis=0) - self.pts
        seglen = np.linalg.norm(d, axis=1)
        self.seglen = seglen
        self.cum = np.concatenate([[0.0], np.cumsum(seglen)])
        self.perimeter_px = float(self.cum[-1])
        self.tan = d / np.maximum(seglen[:, None], 1e-9)
        nrm = np.stack([-self.tan[:, 1], self.tan[:, 0]], axis=1)
        radial = self.pts[0] - np.array([ell.cx, ell.cy])
        self.normal_sign = 1.0 if float(radial @ nrm[0]) >= 0 else -1.0
        self.nrm = nrm * self.normal_sign            # 法线统一指向外侧
        if mpp is not None:
            self.mpp = float(mpp)
            self.lap_m = float(lap_m) if lap_m is not None else self.perimeter_px * self.mpp
        else:
            assert track_length_m is not None
            self.mpp = track_length_m / self.perimeter_px
            self.lap_m = float(track_length_m)
        dang = np.arccos(np.clip((self.tan * np.roll(self.tan, -1, axis=0)).sum(1), -1.0, 1.0))
        self.radius_m = np.where(dang > 1e-9, seglen / np.maximum(dang, 1e-9), 1e7) * self.mpp
        finite = self.radius_m[self.radius_m < 1e6]
        self.radius_mean_m = float(np.clip(finite.mean() if finite.size else 50.0, 5.0, 1e4))

    def rho_at(self, s_px: float) -> float:
        """该弧长处的局部曲率半径（米），用于外道距离修正。"""
        j = int(np.clip(np.searchsorted(self.cum, s_px % self.perimeter_px), 0, self.n - 1))
        return float(max(self.radius_m[j], 3.0))

    def project(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """返回 (弧长像素[0,周长), 外向偏移像素, 顶点索引)。"""
        n = self.n
        step = max(1, n // 64)
        coarse = self.pts[::step]
        d2 = ((pts[:, None, :] - coarse[None, :, :]) ** 2).sum(-1)
        jc = d2.argmin(1) * step
        off = np.arange(-step, step + 1)
        cand = (jc[:, None] + off[None, :]) % n
        d2b = ((pts[:, None, :] - self.pts[cand]) ** 2).sum(-1)
        k = d2b.argmin(1)
        idx = cand[np.arange(len(pts)), k]
        rel = pts - self.pts[idx]
        along = (rel * self.tan[idx]).sum(1)
        signed = (rel * self.nrm[idx]).sum(1)
        return np.mod(self.cum[idx] + along, self.perimeter_px), signed, idx

    def point_from(self, s_px: float, off_px: float) -> tuple[float, float]:
        j = int(np.clip(np.searchsorted(self.cum, s_px % self.perimeter_px), 0, self.n - 2))
        p = self.pts[j] + self.tan[j] * (s_px % self.perimeter_px - self.cum[j])
        p = p + self.nrm[j] * off_px
        return float(p[0]), float(p[1])

    def band_mask(self, shape: tuple[int, int], half_width_m: float) -> np.ndarray:
        mask = np.zeros(shape, dtype=np.uint8)
        poly = np.round(self.pts).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(mask, [poly], True, 255, 1)
        px = max(1, int(round(half_width_m / self.mpp)))
        k = 2 * px + 1
        return cv2.dilate(mask, np.ones((k, k), np.uint8))


# ---------------------------------------------------------------- 前景检测

def track_geometry_from_bg(bg_bgr: np.ndarray, kerb_length_m: float,
                           hue_tol: float = 20.0, sat_min: float = 70.0,
                           n_ang: int = 512) -> tuple[TrackPath, np.ndarray, float] | None:
    """从背景图里直接找跑道：红色环带 -> 极坐标内外边界 -> 拟合中心线。

    为什么不拿运动员点云拟合：全景俯拍里观众也在动，前景点云变成一坨噪声，
    拟合出的“跑道”完全是乱的（实测残差 90px）。跑道本体是静止的，直接量它最稳。
    比例尺用内沿（道牙）标定：标准 400m 跑道道牙长 400 - 2π·0.30 ≈ 398.1 m。
    """
    hsv = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2HSV)
    h = hsv[..., 0].astype(np.int16)
    s = hsv[..., 1].astype(np.int16)
    v = hsv[..., 2].astype(np.int16)
    m = (((h < hue_tol) | (h > 180 - hue_tol)) & (s > sat_min) & (v > 40)).astype(np.uint8)
    # 只做闭运算把环带补连，绝不做开运算：开运算会把边界整体往内推，
    # 道牙一圏的像素周长于是变短，比例尺跟着偏大（实测 1.4%）。
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m, 8)
    if n < 2:
        return None
    # 候选验证：真正的跑道是一条「细环」，用极坐标看它的相对带宽与角度覆盖度；
    # 不加这一关，环带与步道/看台连成一片时也会被当成跑道（实测帧内满是红色的场景）。
    ys_all, xs_all = np.meshgrid(np.arange(m.shape[1]), np.arange(m.shape[0]), indexing="xy")
    cands: list[tuple[int, int]] = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area >= 5000:
            cands.append((area, i))
    cands.sort(reverse=True)
    chosen = None
    for area, i in cands[:8]:
        sel = lab == i
        ys, xs = np.nonzero(sel)
        cx0, cy0 = float(xs.mean()), float(ys.mean())
        rad = np.hypot(xs - cx0, ys - cy0)
        ang = np.arctan2(ys - cy0, xs - cx0)
        bi = np.minimum(((ang + math.pi) / (2 * math.pi) * n_ang).astype(int), n_ang - 1)
        rmin = np.full(n_ang, np.inf)
        rmax = np.zeros(n_ang)
        np.minimum.at(rmin, bi, rad)
        np.maximum.at(rmax, bi, rad)
        ok = np.isfinite(rmin) & (rmax > 0)
        if ok.sum() < n_ang * 0.8:
            continue
        rel = (rmax - rmin)[ok] / np.maximum((rmax + rmin)[ok] / 2.0, 1e-6)
        if float(np.median(rel)) > 0.65:
            continue
        chosen = i
        break
    if chosen is None:
        return None
    ring = (lab == chosen)
    ys, xs = np.nonzero(ring)
    cx, cy = float(xs.mean()), float(ys.mean())
    ang = np.arctan2(ys - cy, xs - cx)
    rad = np.hypot(xs - cx, ys - cy)
    bi = np.minimum(((ang + math.pi) / (2 * math.pi) * n_ang).astype(int), n_ang - 1)
    rmin = np.full(n_ang, np.inf)
    rmax = np.zeros(n_ang)
    np.minimum.at(rmin, bi, rad)
    np.maximum.at(rmax, bi, rad)
    ok = np.isfinite(rmin) & (rmax > 0)
    rmin_s = _smooth_periodic(np.where(ok, rmin, np.nan))
    rmax_s = _smooth_periodic(np.where(ok, rmax, np.nan))
    ok &= np.isfinite(rmin_s) & np.isfinite(rmax_s)
    th = (np.arange(n_ang) + 0.5) / n_ang * 2 * math.pi - math.pi
    ca, sa = np.cos(th[ok]), np.sin(th[ok])
    def to_xy(r):
        return np.stack([cx + r * ca, cy + r * sa], axis=1)
    pts_in = to_xy(rmin_s[ok])
    pts_out = to_xy(rmax_s[ok])
    pts_mid = to_xy((rmin_s[ok] + rmax_s[ok]) / 2.0)
    try:
        ell_mid, _ = fit_ellipse(pts_mid, iters=2)
        ell_in, _ = fit_ellipse(pts_in, iters=2)
    except RuntimeError:
        return None
    # 道牙周长用中线的偏移关系推：闭合凸曲线向内平移 d，长度减少 2πd（精确）。
    # 直接拿「每角度最小半径」去拟合内边界，会系统性偏小约 1%。
    mid_px = float(np.linalg.norm(
        np.roll(ell_mid.points(2048), -1, axis=0) - ell_mid.points(2048), axis=1).sum())
    # 带宽用「环带面积 / 中线周长」推：按角度取半径极差会把带宽算大（中线斜交处的放大），
    # 实测偏大 13%，直接推高比例尺。
    band_half_px = float(ring.sum()) / (2.0 * mid_px)
    kerb_per_px = mid_px - 2 * math.pi * band_half_px
    if kerb_per_px < 100:
        return None
    mpp = kerb_length_m / kerb_per_px
    band_half_m = band_half_px * mpp
    # 测量基准用中线：外道修正量相对中线最自然，且中线两边的量测误差会互相抵消。
    # 单圈长度 = 中线本身的物理长度 = 道牙长 + 2π·半宽。
    path = TrackPath(ell_mid, mpp=mpp, lap_m=mid_px * mpp)
    path.mid_ell = ell_mid                                   # 仅用于画图
    path.band_half_m = band_half_m
    try:
        ell_out, _ = fit_ellipse(pts_out, iters=2)
    except RuntimeError:
        return None
    band = np.zeros(bg_bgr.shape[:2], np.uint8)
    cv2.fillPoly(band, [np.round(ell_out.points(1024)).astype(np.int32).reshape(-1, 1, 2)], 255)
    cv2.fillPoly(band, [np.round(ell_in.points(1024)).astype(np.int32).reshape(-1, 1, 2)], 0)
    band = cv2.dilate(band, np.ones((5, 5), np.uint8))
    return path, band, mpp


def _smooth_periodic(arr: np.ndarray, k: int = 9) -> np.ndarray:
    """周期序列的中值平滑，顺便把空洞用邻居补上。"""
    v = arr.copy()
    good = np.isfinite(v)
    if not good.any():
        return v
    idx = np.arange(len(v))
    if (~good).any():
        v[~good] = np.interp(idx[~good], idx[good], v[good], period=len(v))
    out = np.empty_like(v)
    half = k // 2
    for i in range(len(v)):
        sl = [v[(i + d) % len(v)] for d in range(-half, half + 1)]
        out[i] = float(np.median(sl))
    return out


def build_background(video: Path, start_sec: float, frames: int, stride: int,
                     scale: float) -> np.ndarray:
    """逐像素中值背景（保留彩色，后面要从背景里找跑道颜色）。

    用 stride 把采样拉开到几秒，避免起跑区站立的人被中值吃进背景。
    """
    cap = cv2.VideoCapture(str(video))
    if start_sec > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_sec * 1000.0)
    buf: list[np.ndarray] = []
    i = 0
    while len(buf) < frames:
        ok, frame = cap.read()
        if not ok:
            break
        if i % stride == 0:
            if scale != 1.0:
                frame = cv2.resize(frame, None, fx=scale, fy=scale,
                                   interpolation=cv2.INTER_AREA)
            buf.append(frame)
        i += 1
    cap.release()
    if len(buf) < 3:
        raise RuntimeError("背景帧不足，检查 --start-sec/--bg-frames/--bg-stride")
    return np.median(np.stack(buf, axis=0), axis=0).astype(np.uint8)


def camera_motion(prev: np.ndarray, cur: np.ndarray,
                  win: np.ndarray | None = None) -> tuple[np.ndarray, float, float]:
    """估计相邻两帧之间的全局相机变换，返回 (2x3 仿射, 位移中位 px, 旋转角 rad)。

    两条独立路线取短的那条，互相兜底：
    - 相位相关：只给平移，但对纯平移极稳（亚像素）。
    - 特征点 + 光流 + RANSAC：能同时吃到旋转与缩放。径向/旋转流会让 x、y 分量
      互相抵消（实测 t=120s：分量看到 0.39px，模长其实是 0.64px），所以判定
      「镜头有没有动」一律用模长的中位数，不看分量。

    `prev`/`cur` 必须是调用方自己的副本：cv2.phaseCorrelate 会**原地改写 src1**
    （实测最大改动 243/255），直接把自己要用的帧喂进去，后续所有差分都变成假象——
    这个坑把「逐帧差 16.5」凭空造出来过，而真实值是 0.84。
    """
    h, w = prev.shape[:2]
    if win is None:
        win = cv2.createHanningWindow((w, h), cv2.CV_32F)
    (dx, dy), _resp = cv2.phaseCorrelate(np.float32(prev).copy(),
                                         np.float32(cur).copy(), win)
    best = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    mag = float(math.hypot(dx, dy))
    ang = 0.0
    pts = cv2.goodFeaturesToTrack(prev, maxCorners=400, qualityLevel=0.01, minDistance=10)
    if pts is not None and len(pts) >= 25:
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, pts, None,
                                              winSize=(21, 21), maxLevel=3)
        good = st.ravel() == 1
        if int(good.sum()) >= 20:
            a = pts[good].reshape(-1, 2)
            b = nxt[good].reshape(-1, 2)
            mv = b - a
            mag_lk = float(np.median(np.hypot(mv[:, 0], mv[:, 1])))
            M, _inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC,
                                                  ransacReprojThreshold=2.0)
            if M is not None and mag_lk <= mag * 1.5 + 0.5:
                best = M.astype(np.float32)
                mag = mag_lk
                ang = float(math.atan2(M[1, 0], M[0, 0]))
    return best, mag, ang


def probe_material(video: Path, args, span: tuple[float, float] | None = None) -> dict:
    """素材体检：先判这段录像配不配得上「逐帧背景差分」，再谈跑不跑得动。

    三项硬指标，任一项不过就直接说明原因，而不是硬跑出一堆假选手：
    1. 镜头稳定性：特征点光流的位移模长中位数（画面宽/秒）。背景中值差分的前提是
       镜头基本不动；无人机跟随、摇镜、变焦都不成立。
    2. 帧间噪声底：紧邻两帧的灰阶差中位数。它是「动」这件事的地板，检测阈值必须
       显著高于它，否则编码噪声会被当成选手。
    3. 前景占比：用体检自己算出的阈值统计前景像素占比。跑道赛前景应当是个位数百分比；
       若占掉画面一大块，说明是广场/看台的大范围人群活动，环带掩码必然连成一片。
    """
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"打不开视频：{video}")
    fps = float(args.fps or cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    pw = int(args.probe_width)
    scale = pw / w0 if w0 > pw else 1.0
    ph = max(2, int(round(h0 * scale)))
    win = cv2.createHanningWindow((pw, ph), cv2.CV_32F)

    # 体检撒点：把采样窗口铺满整个录像，而不是只看开头十秒。
    # `span` 限定了分析区间时必须只在该区间内撒点：否则用户已经按建议裁出静止
    # 片段、`field` 却仍然对整段（含摇镜）体检，反过来警告自己裁的片段不可信。
    dur = n_tot / fps if n_tot > 0 else 0.0
    n_win = int(args.probe_windows)
    lo, hi = span if span is not None else (0.0, dur)
    if span is not None:
        hi = min(hi, dur if dur > 0 else hi)
    if hi > lo and n_win > 0:
        starts = [lo + (hi - lo) * (i + 0.5) / n_win for i in range(n_win)]
    else:
        starts = [args.start_sec]
    per_win = int(args.probe_frames)
    motions: list[float] = []
    rots: list[float] = []
    noises: list[float] = []
    win_rows: list[dict] = []
    for t0 in starts:
        cap.set(cv2.CAP_PROP_POS_MSEC, t0 * 1000.0)
        prev = None
        mv_win: list[float] = []
        rot_win: list[float] = []
        dif_win: list[float] = []
        for _ in range(per_win + 1):
            ok, fr = cap.read()
            if not ok:
                break
            g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            if scale != 1.0:
                g = cv2.resize(g, (pw, ph), interpolation=cv2.INTER_AREA)
            if prev is not None:
                dif_win.append(float(np.mean(np.abs(prev.astype(np.float32)
                                                    - g.astype(np.float32)))))
                _M, mag, ang = camera_motion(prev, g, win)
                mv_win.append(mag)
                rot_win.append(ang)
            prev = g
        if mv_win:
            motions.extend(mv_win)
            rots.extend(rot_win)
            noises.extend(dif_win)
            drift = float(np.median(mv_win)) * fps / pw * 100.0   # 画面宽/秒
            win_rows.append({"t0_s": round(t0, 1), "drift_pct_per_s": round(drift, 3),
                             "px_per_frame": round(float(np.median(mv_win)), 3),
                             "rot_deg_per_frame": round(math.degrees(float(np.median(rot_win))), 4)})

    # 前景占比：拿**最静止**的窗口做几步跨帧中值背景，再用噪声底定阈值。
    # 取中间窗口是错的：镜头一旦在动，中值背景就被运动模糊抹平，前景占比会假性偏低，
    # 反而把「全图都在变」这种最糟情况报成 0%。
    probe_t = starts[len(win_rows) // 2] if starts else 0.0
    if win_rows:
        probe_t = min(win_rows, key=lambda r: r["drift_pct_per_s"])["t0_s"]
    cap.set(cv2.CAP_PROP_POS_MSEC, probe_t * 1000.0)
    buf: list[np.ndarray] = []
    for _ in range(9):
        ok, fr = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        if scale != 1.0:
            g = cv2.resize(g, (pw, ph), interpolation=cv2.INTER_AREA)
        buf.append(g)
    cap.release()

    fg_pct = float("nan")
    noise = float(np.median(noises)) if noises else float("nan")
    if len(buf) >= 5:
        bg = np.median(np.stack(buf), axis=0).astype(np.float32)
        d = np.abs(buf[len(buf) // 2].astype(np.float32) - bg)
        thr = max(8.0, 4.0 * float(np.percentile(d, 50)) + 6.0)
        fg_pct = float(np.mean(d > thr) * 100.0)

    drift_med = float(np.median(motions)) * fps / pw * 100.0 if motions else float("nan")
    rot_med = math.degrees(float(np.median(rots))) if rots else 0.0
    still = sum(1 for r in win_rows if r["drift_pct_per_s"] < 0.5)

    # 判定：三条线分别对应「镜头动」「噪声盖过信号」「前景太大不是一场跑道赛」
    reasons: list[str] = []
    if not math.isfinite(drift_med) or drift_med >= args.max_drift_pct_per_s:
        reasons.append(f"镜头在动（漂移中位 {drift_med:.2f} %画面宽/秒，阈值 "
                       f"{args.max_drift_pct_per_s:.2f}）；逐帧背景差分的前提不成立")
    if math.isfinite(fg_pct) and fg_pct > args.max_fg_pct:
        reasons.append(f"前景占画面 {fg_pct:.1f}%（阈值 {args.max_fg_pct:.1f}%）；"
                       f"画面里是大范围人群活动，不是一条只有选手在动的跑道")
    return {"fps": fps, "size": [w0, h0], "duration_s": round(dur, 2),
            "frames": n_tot, "work_width": pw,
            "drift_pct_per_s": round(drift_med, 3) if math.isfinite(drift_med) else None,
            "rotation_deg_per_frame": round(rot_med, 4),
            "noise_median": round(noise, 3) if math.isfinite(noise) else None,
            "fg_pct": round(fg_pct, 2) if math.isfinite(fg_pct) else None,
            "windows": win_rows, "still_windows": still,
            "verdict": "ok" if not reasons else "unusable",
            "reasons": reasons,
            "thresholds": {"max_drift_pct_per_s": args.max_drift_pct_per_s,
                           "max_fg_pct": args.max_fg_pct}}


@dataclass
class Comp:
    cx: float
    cy: float
    area: int
    pts: np.ndarray       # (N,2) int16 (x,y)


def detect_components(gray: np.ndarray, bg: np.ndarray, thresh: int,
                      min_area: int, max_area: int, sample: int) -> list[Comp]:
    diff = cv2.absdiff(gray, bg)
    fg = (diff > thresh).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(fg, 8)
    out: list[Comp] = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue
        x0 = int(stats[i, cv2.CC_STAT_LEFT]); y0 = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH]); h = int(stats[i, cv2.CC_STAT_HEIGHT])
        ys, xs = np.nonzero(lab[y0:y0 + h, x0:x0 + w] == i)
        pts = np.stack([xs + x0, ys + y0], axis=1).astype(np.int16)
        if len(pts) > sample:
            pts = pts[::len(pts) // sample + 1]
        out.append(Comp(float(cent[i][0]), float(cent[i][1]), area, pts))
    return out


def split_component(comp: Comp, path: TrackPath, bin_m: float, min_sep_m: float,
                    min_frac: float = 0.28, max_parts: int = 10) -> list[tuple[float, float, int]]:
    """把一团人按「沿跑道弧长」方向的像素分布切成一个个选手。

    返回 [(弧长米[0,L), 外向偏移米, 像素数)]。
    并排跑在同一弧长上的两个人切不开——本版已知限制，会在结果里体现为人数偏少。
    """
    pts = comp.pts.astype(np.float64)
    s_px, off_px, _ = path.project(pts)
    L = path.lap_m
    s_m = s_px * path.mpp
    ang = s_m / L * 2.0 * math.pi
    center = math.atan2(float(np.sin(ang).mean()), float(np.cos(ang).mean())) / (2 * math.pi) * L
    s_m = center + wrap_to(s_m - center, L)      # 团块跨过 0/L 接缝时展成连续区间
    off_m = off_px * path.mpp
    lo, hi = float(s_m.min()), float(s_m.max())
    # 固定分箱宽度，不要用「至少 6 箱」：那样小团块的实际箱宽会远小于 bin_m，
    # 而峰值间隔是按「箱数」算的，两者一错位就会把一个人切成好几个。
    nb = max(3, int(math.ceil((hi - lo) / bin_m)))
    hist, edges = np.histogram(s_m, bins=nb, range=(lo, hi + 1e-9))
    bin_w = max((hi - lo) / nb, 1e-6)
    k = np.array([1.0, 2.0, 3.0, 2.0, 1.0])
    k /= k.sum()
    # 平滑核比直方图还长时，convolve(mode="same") 会返回更长的数组，箱号就对不上了
    sm = np.convolve(hist.astype(float), k, mode="same") if nb >= len(k) else hist.astype(float)
    if sm.max() <= 0:
        return []
    min_sep_bins = max(1, int(round(min_sep_m / bin_w)))
    peaks: list[int] = []
    work = sm.copy()
    while len(peaks) < max_parts:
        j = int(work.argmax())
        if work[j] < min_frac * sm.max():
            break
        if j in peaks:
            break
        peaks.append(j)
        work[max(0, j - min_sep_bins): j + min_sep_bins + 1] = 0.0
    if not peaks:
        return []
    centers = np.array([(edges[j] + edges[j + 1]) / 2.0 for j in peaks])
    assign = np.abs(s_m[:, None] - centers[None, :]).argmin(1)
    out: list[tuple[float, float, int]] = []
    for j in range(len(peaks)):
        sel = assign == j
        if int(sel.sum()) < 4:
            continue
        out.append((float(s_m[sel].mean()) % L, float(off_m[sel].mean()), int(sel.sum())))
    out.sort(key=lambda r: r[0])
    return out


# ---------------------------------------------------------------- 跟踪

@dataclass
class Athlete:
    aid: int
    code: str = ""
    t: list[float] = field(default_factory=list)
    s: list[float] = field(default_factory=list)      # 累计距离（米，已做外道修正）
    s_kerb: list[float] = field(default_factory=list)  # 沿道牙的累计弧长（米）
    v: list[float] = field(default_factory=list)
    off: list[float] = field(default_factory=list)
    factor: float = 1.0                              # 当前 1 + 外偏移/曲率半径
    lap_idx: int | None = None
    lap_times: list[float] = field(default_factory=list)
    since_cross: float = 0.0
    prev_d: float = 0.0
    lost: int = 0
    n_seen: int = 0
    first_seen: float = 0.0

    @property
    def laps(self) -> int:
        return len(self.lap_times)

    def last(self) -> float:
        return self.s[-1] if self.s else -INF


def align(tracks: list[Athlete], pred: list[float], dets: list[float],
          gate: float, L: float) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """按 |Δ弧长| 从小到大贪心配对。

    刻意不用「按名次单调对齐」：比赛中途会超车，名次一交换，单调对齐就会把两个人
    互相接错，而错误只在几米的量级，不看速度曲线根本看不出来。
    """
    n, m = len(tracks), len(dets)
    if n == 0:
        return [], [], list(range(m))
    if m == 0:
        return [], list(range(n)), []
    cost = np.abs(np.array([[wrap_to(d - p, L) for d in dets] for p in pred]))
    cost[cost > gate] = np.inf
    pairs: list[tuple[int, int]] = []
    used_r: set[int] = set()
    used_c: set[int] = set()
    for flat in np.argsort(cost, axis=None):
        i, j = divmod(int(flat), m)
        if not np.isfinite(cost[i, j]):
            break
        if i in used_r or j in used_c:
            continue
        used_r.add(i)
        used_c.add(j)
        pairs.append((i, j))
    miss_t = [i for i in range(n) if i not in used_r]
    new_d = [j for j in range(m) if j not in used_c]
    return pairs, miss_t, new_d


def fit_speed(t: list[float], s: list[float], win: int) -> float:
    lo = max(0, len(t) - win)
    tt = np.asarray(t[lo:], dtype=np.float64)
    ss = np.asarray(s[lo:], dtype=np.float64)
    if tt.size < 3:
        return 0.0
    mt, ms = tt.mean(), ss.mean()
    den = float(((tt - mt) ** 2).sum())
    if den <= 1e-12:
        return 0.0
    return max(0.0, float(((tt - mt) * (ss - ms)).sum() / den))


# ---------------------------------------------------------------- 主分析

def analyze(video: Path, args) -> dict:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"打不开视频：{video}")
    fps = float(args.fps or cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    scale = (args.work_width / w) if (args.work_width and w > args.work_width) else 1.0
    print(f"# 工作分辨率 {int(w*scale)}x{int(h*scale)}（缩放 {scale:.3f}），{fps:.2f} fps",
          flush=True)

    bg_bgr = build_background(video, args.start_sec, args.bg_frames, args.bg_stride, scale)
    bg = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2GRAY)

    # 取帧 + 前景团块（先按很宽松的像素阈值，得到 mpp 后再按平方米过滤）
    cap = cv2.VideoCapture(str(video))
    if args.start_sec > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, args.start_sec * 1000.0)
    raw_frames: list[list[Comp]] = []
    idx = 0
    while args.max_frames is None or idx < args.max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if scale != 1.0:
            g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        raw_frames.append(detect_components(g, bg, args.thresh, 5, 10 ** 9,
                                            args.sample_points))
        idx += 1
    cap.release()
    if not raw_frames:
        raise RuntimeError("没取到任何帧")

    # 跑道中心线：优先从背景里量跑道本体，退而用运动员点云拟合
    path: TrackPath | None = None
    band: np.ndarray | None = None
    rms = float("nan")
    if args.track_ellipse:
        v = [float(x) for x in args.track_ellipse.split(",")]
        if len(v) != 5:
            raise SystemExit("--track-ellipse 需要 cx,cy,a,b,rot(度)")
        ell = Ellipse(v[0] * scale, v[1] * scale, v[2] * scale, v[3] * scale, math.radians(v[4]))
        path = TrackPath(ell, args.distance_per_lap)
        band = path.band_mask(bg.shape, args.band)
        print("# 中心线来源：外部给定", flush=True)
    elif args.track_source in ("auto", "background"):
        got = track_geometry_from_bg(bg_bgr, args.kerb_length)
        if got is not None:
            path, band, mpp_bg = got
            ell = path.ell
            print(f"# 中心线来源：背景跑道本体（道牙标定，mpp={mpp_bg:.5f}）", flush=True)
        elif args.track_source == "background":
            raise RuntimeError("背景里没找到跑道，改用 --track-source athletes")
    if path is None:
        if not any(raw_frames):
            raise SystemExit("没跟踪到任何选手")
        allpts = np.array([(c.cx, c.cy) for fr in raw_frames for c in fr], dtype=np.float64)
        ell, rms = fit_ellipse(allpts)
        path = TrackPath(ell, args.distance_per_lap)
        band = path.band_mask(bg.shape, args.band)
        # 二轮：只用落在走廊内的点重拟，去掉内场/看台上的走动人员
        keep = np.array([c for fr in raw_frames for c in fr
                         if band[int(min(max(c.cy, 0), band.shape[0] - 1)),
                                 int(min(max(c.cx, 0), band.shape[1] - 1))] > 0])
        if len(keep) >= 20:
            pts2 = np.array([(c.cx, c.cy) for c in keep], dtype=np.float64)
            ell, rms = fit_ellipse(pts2)
            path = TrackPath(ell, args.distance_per_lap)
            band = path.band_mask(bg.shape, args.band)
        print("# 中心线来源：运动员点云拟合", flush=True)
    mpp = path.mpp
    print(f"# 中心线 中心=({ell.cx:.0f},{ell.cy:.0f}) 半轴=({ell.a:.0f},{ell.b:.0f}) "
          f"转角={math.degrees(ell.rot):.1f}° 周长={path.perimeter_px:.0f}px "
          f"比例={mpp:.5f} m/px 单圈={path.lap_m:.1f}m 残差RMS={rms:.1f}px", flush=True)

    min_px = max(3, int(round(args.min_area_m2 / (mpp * mpp))))
    max_px = max(min_px + 4, int(round(args.max_area_m2 / (mpp * mpp))))
    in_band = band > 0

    # 逐帧切人
    dets_per_frame: list[list[tuple[float, float, int]]] = []
    for fr in raw_frames:
        rows: list[tuple[float, float, int]] = []
        for c in fr:
            if not (min_px <= c.area <= max_px):
                continue
            if not in_band[int(min(max(c.cy, 0), band.shape[0] - 1)),
                           int(min(max(c.cx, 0), band.shape[1] - 1))]:
                continue
            rows.extend(split_component(c, path, args.split_bin, args.split_sep))
        rows.sort(key=lambda r: r[0])
        dets_per_frame.append(rows)

    # 跟踪
    L = path.lap_m
    win = max(3, int(round(args.window_sec * fps)))
    athletes: list[Athlete] = []
    next_id = 1
    det_counts: list[int] = []
    first = dets_per_frame[0]
    line_d = args.finish_at if args.finish_at is not None else (
        max(r[0] for r in first) if first else 0.0)

    for k, rows in enumerate(dets_per_frame):
        t = k / fps
        det_counts.append(len(rows))
        if not rows:
            for a in athletes:
                a.lost += 1
            athletes = [a for a in athletes
                        if a.lost <= (args.max_lost if a.n_seen >= args.min_confirm else 2)]
            continue
        # 预测每个人的当前位置：距离是「真实距离」，除以本人的外道系数换回道牙弧长
        pred_kerb: list[float] = []
        for a in athletes:
            if a.t and a.v and a.s_kerb:
                pred_kerb.append(a.s_kerb[-1] + a.v[-1] * (t - a.t[-1]) / max(a.factor, 1e-6))
            else:
                pred_kerb.append(a.s_kerb[-1] if a.s_kerb else 0.0)
        pred_key = [p % L for p in pred_kerb]
        det_s = [r[0] for r in rows]
        pairs, miss_t, new_d = align(athletes, pred_key, det_s, args.gate, L)

        def corrected(s_kerb: float, off_m: float) -> tuple[float, float]:
            rho = path.rho_at(s_kerb / mpp)
            factor = max(0.2, 1.0 + off_m / rho)
            return factor, rho

        for i, j in pairs:
            a = athletes[i]
            s_wrapped, off_m, _npx = rows[j]
            s_kerb = pred_kerb[i] + wrap_to(s_wrapped - pred_key[i], L)
            factor, _rho = corrected(s_wrapped, off_m)
            ds = s_kerb - (a.s_kerb[-1] if a.s_kerb else s_kerb)
            a.t.append(t)
            a.s_kerb.append(s_kerb)
            a.s.append((a.s[-1] if a.s else s_kerb * factor) + ds * factor)
            a.off.append(off_m)
            a.factor = factor
            a.n_seen += 1
            a.lost = 0
            if not a.first_seen:
                a.first_seen = t
            a.v.append(fit_speed(a.t, a.s, win))
            # 记圈（在真实距离上判）
            d_now = a.s[-1]
            a.since_cross += max(0.0, d_now - a.prev_d)
            a.prev_d = d_now
            li = math.floor((d_now - line_d) / L + 1e-9)
            if a.lap_idx is None:
                a.lap_idx = li
            elif li > a.lap_idx:
                if a.since_cross >= 0.9 * L:
                    a.lap_times.append(t - a.last_cross_t)
                a.lap_idx = li
                a.last_cross_t = t
                a.since_cross = 0.0

        for i in miss_t:
            athletes[i].lost += 1
        for j in new_d:
            s_wrapped, off_m, _npx = rows[j]
            a = Athlete(next_id)
            next_id += 1
            factor, _rho = corrected(s_wrapped, off_m)
            a.t.append(t)
            a.s_kerb.append(s_wrapped)
            a.s.append(s_wrapped * factor)
            a.off.append(off_m)
            a.v.append(0.0)
            a.factor = factor
            a.first_seen = t
            a.prev_d = a.s[-1]
            a.lap_idx = math.floor((a.s[-1] - line_d) / L + 1e-9)
            a.last_cross_t = t
            a.since_cross = 0.0
            athletes.append(a)
        # 未确认的碎片轨迹尽快淘汰，避免 ID 泥沙俱下
        athletes = [a for a in athletes
                    if a.lost <= (args.max_lost if a.n_seen >= args.min_confirm else 2)]

    print(f"# 每帧前景人数：均 {np.mean(det_counts):.1f} 最大 {int(np.max(det_counts))}"
          f"；共建轨迹 {next_id - 1} 条", flush=True)
    athletes = [a for a in athletes if a.n_seen >= args.min_confirm]

    return {"fps": fps, "scale": scale, "ellipse": ell, "rms": rms, "path": path,
            "athletes": athletes, "frames": len(raw_frames), "line_d": line_d,
            "detects": det_counts, "tracks_built": next_id - 1, "bg_shape": bg.shape}


def tower(live: list[Athlete], now: float, lap_m: float, total_m: float,
          codes: dict[int, str], total_laps: float | None,
          first_len: dict[int, bool]) -> str:
    """F1 式计时塔。"""
    head = ("POS", "CODE", "GAP", "INT", "LAPS", "上圈", "最佳圈", "速度", "预测完赛")
    out = ["```text",
           f"{head[0]:>3} {head[1]:<6} {head[2]:>7} {head[3]:>7} {head[4]:>5} "
           f"{head[5]:>9} {head[6]:>9} {head[7]:>9} {head[8]:>9}"]
    leader_s = live[0].s[-1] if live else 0.0
    for i, a in enumerate(live, start=1):
        v = a.v[-1] if a.v else 0.0
        gap = (leader_s - a.s[-1]) / v if (i > 1 and v > 0.2) else None
        intv = (live[i - 2].s[-1] - a.s[-1]) / v if (i > 1 and v > 0.2) else None
        best = min(a.lap_times) if a.lap_times else None
        last = a.lap_times[-1] if a.lap_times else None
        remain = total_m - a.s[-1]
        pred = (now + remain / v) if (v > 0.2 and remain > 0) else None
        laps = f"{a.laps}/{int(total_laps)}" if total_laps else str(a.laps)
        out.append(f"{i:>3} {codes.get(a.aid, f'R{a.aid:02d}'):<6} {fmt_gap(gap):>7} "
                   f"{fmt_gap(intv):>7} {laps:>5} {fmt_time(last):>9} {fmt_time(best):>9} "
                   f"{v:>6.2f}m/s {fmt_time(pred):>9}")
    out.append("```")
    return "\n".join(out)


def draw_overlay(video: Path, out_path: Path, args, res: dict,
                 codes: dict[int, str]) -> None:
    """第二遍解码，把跟踪结果画在缩放后的画面上。

    --track-limits 开启时叠加赛道限制可视化：
      - 内道白线（中心线向内 band_half_m 处）画成红色警戒线；
      - 某选手当前帧横向偏移越过该线（offset < -band_half_m）时，其标记改红色实心圆、
        标签追加 WARNING 字样，并把越界段轨迹画成红色，便于裁判直观定位“抓现行”。
    """
    path: TrackPath = res["path"]
    athletes: list[Athlete] = res["athletes"]
    scale = res["scale"]
    fps = res["fps"]
    # 赛道限制可视化（可选）：内道白线 = 中心线向内 band_half_m
    tl_m = getattr(path, "band_half_m", None) if getattr(args, "track_limits", False) else None
    inner_px = None
    if tl_m is not None:
        inner_px = np.round(path.pts - path.nrm * (tl_m / path.mpp)).astype(np.int32)
    trail_k = int(round(fps * 2.0))          # 越界轨迹只画最近 2 秒
    by_time: dict[int, list[Athlete]] = {}
    for a in athletes:
        for i, t in enumerate(a.t):
            k = int(round(t * fps))
            by_time.setdefault(k, []).append((a, i))
    cap = cv2.VideoCapture(str(video))
    if args.start_sec > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, args.start_sec * 1000.0)
    writer = None
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if scale != 1.0:
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if writer is None:
            writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                     fps, (frame.shape[1], frame.shape[0]))
        cv2.polylines(frame, [np.round(path.pts).astype(np.int32).reshape(-1, 1, 2)],
                      True, (0, 255, 255), 2)
        if inner_px is not None:
            # 白描边 + 红内芯：跑道本体是红色的，纯红线在红色道带上会隐形
            cv2.polylines(frame, [inner_px.reshape(-1, 1, 2)], True, (255, 255, 255), 4)
            cv2.polylines(frame, [inner_px.reshape(-1, 1, 2)], True, (0, 0, 255), 2)
        entries = by_time.get(idx, [])
        if entries:
            entries.sort(key=lambda e: -e[0].s[e[1]])
            for pos, (a, i) in enumerate(entries, start=1):
                x, y = path.point_from(a.s[i] / path.mpp, a.off[i] / path.mpp)
                viol = tl_m is not None and a.off[i] < -tl_m
                if viol:
                    for j in range(max(0, i - trail_k), i + 1):
                        if a.off[j] < -tl_m:
                            px, py = path.point_from(a.s[j] / path.mpp, a.off[j] / path.mpp)
                            cv2.circle(frame, (int(px), int(py)), 4, (255, 255, 255), -1)
                            cv2.circle(frame, (int(px), int(py)), 3, (0, 0, 255), -1)
                    cv2.circle(frame, (int(x), int(y)), 15, (255, 255, 255), 2)
                    cv2.circle(frame, (int(x), int(y)), 13, (0, 0, 255), -1)
                    label = (f"P{pos} {codes.get(a.aid, f'R{a.aid:02d}')} "
                             f"{a.v[i]:.2f}m/s WARNING")
                    font, fs, th = cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
                    (tw, thh), bl = cv2.getTextSize(label, font, fs, th)
                    tx, ty = int(x) + 14, int(y) - 10
                    # 黑衬底：红色文字压在红色跑道上不可读，先垫一块黑底
                    cv2.rectangle(frame, (tx - 3, ty - thh - 5), (tx + tw + 3, ty + bl + 3),
                                  (0, 0, 0), -1)
                    cv2.putText(frame, label, (tx, ty), font, fs, (0, 0, 255), th, cv2.LINE_AA)
                else:
                    cv2.circle(frame, (int(x), int(y)), 12, (0, 0, 255), 3)
                    cv2.putText(frame, f"P{pos} {codes.get(a.aid, f'R{a.aid:02d}')} "
                                       f"{a.v[i]:.2f}m/s",
                                (int(x) + 14, int(y) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                                (0, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, f"T {fmt_time(idx / fps)}", (18, 36),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        writer.write(frame)
        idx += 1
    cap.release()
    if writer is not None:
        writer.release()


# ---------------------------------------------------------------- selftest

TRACK_HALF_W = 3.75     # 合成跑道半宽（米），道牙 = 内边界


def make_synthetic_field(path: Path, fps: float, seconds: float, n: int,
                         track_m: float, w: int = 960, h: int = 540,
                         ss: int = 2, rot_deg: float = 0.0) -> tuple[float, list[float], list[float], float]:
    """合成一场场地赛：椭圆形跑道 + 已知速度、已知起始顺序的选手。

    选手画成圆点，旋转/缩放不变形，测得的就是几何本身。rot_deg 用来模拟
    「无人机没沿着跑道轴拍」——这正是真实素材里最容易碰到的情形。
    返回 (mpp, 速度, 起始位置, 道牙一圈的长度)。
    """
    cx, cy = w / 2.0, h / 2.0
    a, b = w * 0.31, h * 0.26
    ell = Ellipse(cx, cy, a, b, math.radians(rot_deg))
    poly = ell.points(4096)
    seg = np.linalg.norm(np.roll(poly, -1, axis=0) - poly, axis=1)
    per_px = float(seg.sum())
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    mpp = track_m / per_px
    speeds = [6.4 - 0.2 * i for i in range(n)]
    start_s = [3.0 + 3.5 * (n - 1 - i) for i in range(n)]
    total_frames = int(seconds * fps)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    base = np.full((h * ss, w * ss, 3), 95, dtype=np.uint8)
    cv2.polylines(base, [np.round(ell.points(1024) * ss).astype(np.int32).reshape(-1, 1, 2)],
                  True, (60, 60, 205), int(round(7.5 / mpp)) * ss)
    for lane in (1.22, 2.44, 3.66, 4.88):
        q = Ellipse(cx, cy, a + lane / mpp, b + lane / mpp, math.radians(rot_deg)).points(1024)
        cv2.polylines(base, [np.round(q * ss).astype(np.int32).reshape(-1, 1, 2)], True,
                      (238, 238, 238), max(1, int(round(0.10 / mpp))) * ss)
    r_px = max(3, int(round(0.26 / mpp)))
    for f in range(total_frames):
        frame = base.copy()
        t = f / fps
        for i in range(n):
            s_px = np.mod((start_s[i] + speeds[i] * t) / mpp, per_px)
            j = int(np.searchsorted(cum, s_px)) % (len(cum) - 1)
            j = min(j, len(poly) - 2)
            p = poly[j] + (poly[j + 1] - poly[j]) * 0.5
            cv2.circle(frame, (int(round(p[0] * ss)), int(round(p[1] * ss))), r_px * ss,
                       (30, 30, 30), -1)
        writer.write(cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA))
    writer.release()
    # 道牙一圈的物理长度：闭合凸曲线向内平移 d，长度减少 2πd
    kerb_len = float(track_m - 2 * math.pi * TRACK_HALF_W)
    return mpp, speeds, start_s, kerb_len


def selftest_args(args) -> argparse.Namespace:
    ns = argparse.Namespace(**vars(args))
    ns.work_width = 0
    ns.start_sec = 0.0
    ns.max_frames = None
    ns.thresh = 30
    ns.band = 9.0
    ns.track_ellipse = None
    ns.track_source = "auto"
    ns.kerb_length = float(ns.distance_per_lap)  # 调用方会换成真实道牙长度
    ns.min_area_m2 = 0.10
    ns.max_area_m2 = 6.0
    ns.sample_points = 400
    ns.split_bin = 0.6
    ns.split_sep = 1.2
    ns.gate = 5.0
    ns.window_sec = 0.8
    ns.max_lost = 45
    ns.min_confirm = 5
    ns.bg_frames = 24
    ns.bg_stride = 8
    ns.out_video = None
    ns.finish_at = None
    ns.names = None
    return ns


def cmd_selftest(args) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fps = float(args.fps or 30.0)
    n = args.athletes
    track_m = args.distance_per_lap
    video = out_dir / f"synthetic_field{int(getattr(args, 'synthetic_rot', 0) or 0)}.mp4"
    print(f"# 生成合成场地赛：{n} 人、跑道 {track_m:.0f} m、{args.seconds:.0f} 秒、"
          f"画面旋转 {getattr(args, 'synthetic_rot', 0):.0f}°", flush=True)
    mpp_t, speeds, start_s, kerb_len = make_synthetic_field(
        video, fps, args.seconds, n, track_m,
        rot_deg=float(getattr(args, 'synthetic_rot', 0) or 0))
    print(f"# 真值 mpp={mpp_t:.5f} 道牙一圈={kerb_len:.1f}m "
          f"速度={[round(v,2) for v in speeds]}", flush=True)
    # 先单独验一次椭圆拟合，确认几何解法本身没问题
    ell = Ellipse(480.0, 270.0, 320.0, 150.0, math.radians(20.0))
    probe = ell.points(720) + np.random.default_rng(0).normal(0, 1.2, (720, 2))
    fit, rms0 = fit_ellipse(probe)
    per_true = float(np.linalg.norm(np.roll(ell.points(4096), -1, axis=0)
                                    - ell.points(4096), axis=1).sum())
    per_fit = float(np.linalg.norm(np.roll(fit.points(4096), -1, axis=0)
                                   - fit.points(4096), axis=1).sum())
    fit_err = abs(per_fit - per_true) / per_true * 100.0
    print(f"# 椭圆拟合自检：周长偏差 {fit_err:.3f}%  残差 {rms0:.2f}px", flush=True)

    ns = selftest_args(args)
    ns.video = str(video)
    ns.distance_per_lap = track_m
    ns.distance = 2 * track_m
    ns.kerb_length = kerb_len
    res = analyze(video, ns)
    path: TrackPath = res["path"]
    now = res["frames"] / res["fps"]

    # 用速度做身份比对：真值应该被一对一认领，且每个都误差很小
    measured = []
    for a in res["athletes"]:
        tt = np.array(a.t)
        ss = np.array(a.s)
        if len(tt) < 20:
            continue
        measured.append((a.aid, float(np.polyfit(tt, ss, 1)[0]), a))
    measured.sort(key=lambda m: -m[1])
    pool = sorted(speeds, reverse=True)
    checks = []
    ok = fit_err < 0.5
    for aid, v_avg, a in measured:
        if not pool:
            ok = False
            print(f"  选手{aid}: 多出的人（真值只有 {n} 个）", flush=True)
            continue
        truth = min(pool, key=lambda x: abs(x - v_avg))
        dv = abs(v_avg - truth)
        pool.remove(truth)
        checks.append((aid, truth, v_avg, dv, a.laps))
        print(f"  选手{aid}: 实测速度={v_avg:.3f} m/s 真值={truth:.3f} Δ={dv:.3f} "
              f"样本={len(a.t)} 完整圈={a.laps}", flush=True)
        if dv > 0.15:
            ok = False
    if pool:
        ok = False
        print(f"  漏认领的真值速度：{pool}", flush=True)
    found = len(measured)
    if found != n:
        ok = False
    print(f"# 跟踪到 {found} 人（真值 {n} 人）；拟合比例 {path.mpp:.5f}（真值 {mpp_t:.5f}）",
          flush=True)
    emit_json({"status": "ok" if ok else "error", "command": "selftest",
               "ellipse_fit_err_pct": round(fit_err, 4),
               "mpp_truth": round(mpp_t, 5), "mpp_measured": round(path.mpp, 5),
               "athletes_expected": n, "athletes_found": found,
               "tracks_built": res["tracks_built"],
               "detects_per_frame_mean": round(float(np.mean(res["detects"])), 2),
               "detects_per_frame_max": int(np.max(res["detects"])),
               "checks": [{"aid": c[0], "speed_truth": round(c[1], 3),
                           "speed_measured": round(c[2], 3), "delta": round(c[3], 4),
                           "laps": c[4]} for c in checks],
               "video": str(video)})
    return 0 if ok else 1


# ---------------------------------------------------------------- CLI

def cmd_probe(args) -> int:
    if not args.video:
        raise SystemExit("probe 需要 --video")
    span = None
    if args.start_sec > 0 or args.max_frames is not None:
        fps0 = float(args.fps or 30.0)
        hi = args.start_sec + (args.max_frames / fps0) if args.max_frames else args.start_sec + 30.0
        span = (args.start_sec, hi)
    res = probe_material(Path(args.video), args, span)
    ok = res["verdict"] == "ok"
    print(f"# 素材体检：{Path(args.video).name}")
    print(f"分辨率 {res['size'][0]}x{res['size'][1]}  {res['fps']:.2f} fps  "
          f"时长 {res['duration_s']:.1f}s  {res['frames']} 帧")
    d = res["drift_pct_per_s"]
    print(f"镜头漂移：中位 {d:.2f} %画面宽/秒（阈值 {res['thresholds']['max_drift_pct_per_s']:.2f}）"
          if d is not None else "镜头漂移：测不出")
    print(f"自转：{res['rotation_deg_per_frame']:.4f} °/帧；帧间噪声底 {res['noise_median']}")
    print(f"前景占比：{res['fg_pct']} %（阈值 {res['thresholds']['max_fg_pct']:.1f}）")
    print(f"静止窗口：{res['still_windows']}/{len(res['windows'])}")
    if res["windows"]:
        print("\n| t0(s) | 漂移(%宽/秒) | px/帧 | °/帧 |")
        print("| --- | --- | --- | --- |")
        for r in res["windows"]:
            print(f"| {r['t0_s']:.0f} | {r['drift_pct_per_s']:.2f} | "
                  f"{r['px_per_frame']:.2f} | {r['rot_deg_per_frame']:.4f} |")
    if ok:
        print("\n结论：可以跑 field。")
    else:
        print("\n结论：这段素材做不了逐帧背景差分的场地赛分析。")
        for r in res["reasons"]:
            print(f"- {r}")
        print("补救：先裁出镜头稳定且只有跑道的那一段，用 --start-sec/--max-frames 限定；"
              "或用 --track-ellipse 手工给定中心线并接受人数偏少。")
    emit_json({"status": "ok" if ok else "unusable", "command": "probe", **res})
    return 0 if ok else 2


def cmd_field(args) -> int:
    if not args.video:
        raise SystemExit("field 需要 --video")
    video = Path(args.video)
    probe_verdict = "skipped" if args.skip_probe else "ok"
    if not args.skip_probe:
        # 体检只针对真正要分析的那一段；不限定时才铺满整段视频
        span = None
        if args.start_sec > 0 or args.max_frames is not None:
            lo = args.start_sec
            fps0 = float(args.fps or 30.0)
            hi = lo + (args.max_frames / fps0) if args.max_frames else lo + 30.0
            span = (lo, hi)
        gate = probe_material(video, args, span)
        if gate["verdict"] != "ok":
            print("# 拦截：素材体检未通过，不进入视觉分析和成绩输出", flush=True)
            for r in gate["reasons"]:
                print(f"#   - {r}", flush=True)
            print("# 用 probe 子命令看完整报告；仅在明确接受不可信结果时可加 --skip-probe",
                  flush=True)
            emit_json({"status": "probe_failed", "command": "field",
                       "probe_verdict": gate["verdict"],
                       "probe_reasons": gate["reasons"],
                       "probe_thresholds": gate["thresholds"],
                       "exit_code": 2})
            return 2
    else:
        print("# 警告：已显式跳过素材体检；本次结果不可作为可信比赛成绩或演示证据。",
              flush=True)
    res = analyze(video, args)
    athletes = [a for a in res["athletes"] if len(a.s) >= 3]
    if not athletes:
        print("没跟踪到任何选手", file=sys.stderr)
        emit_json({"status": "no_athletes", "command": "field",
                   "probe_verdict": probe_verdict, "reason": "no_valid_tracks"})
        return 1

    # 退化检测：检测器饱和时，后面算出来的速度、圈数、排名全是在噪点上做算术。
    # 实测一段静止的 8K 航拍片段，体检三项全过，结果每帧 705 个前景团块、1350 条轨迹、82 m/s。
    # 这种结果比不给结果更坏：它长得像一张成绩表。
    dens = float(np.mean(res["detects"])) if res.get("detects") else 0.0
    expect = float(getattr(args, "athletes", 8) or 8)
    sat = dens > max(60.0, 6.0 * expect)
    if sat:
        msg = (f"# 检测器已饱和：每帧前景团块均 {dens:.0f} 个（预期约 {expect:.0f} 人），"
               f"共建轨迹 {len(res['athletes'])} 条。\n"
               f"# 这不是「人多」，而是把压缩噪点/锐利边缘当成了人（前景阈值 {args.thresh} 对这段素材太低，"
               f"但抬高阈值只会把真选手一起滤掉）。\n"
               f"# 速度、圈数、排名均不可用，不生成计时塔。")
        print(msg, file=sys.stderr)
        emit_json({"status": "detector_saturated", "command": "field",
                   "probe_verdict": probe_verdict,
                   "detects_per_frame_mean": round(dens, 1),
                   "tracks_built": len(res["athletes"]),
                   "athletes_expected": int(expect),
                   "hint": "换素材、裁到跑道占满画面的近景，或给 --track-ellipse 手工标定中心线"})
        return 3
    codes: dict[int, str] = {}
    if args.names:
        ns = [x.strip() for x in args.names.split(",") if x.strip()]
        for a, nm in zip(sorted(athletes, key=lambda x: -x.s[0]), ns):
            codes[a.aid] = nm[:6]
    now = res["frames"] / res["fps"]
    live = [a for a in athletes if a.t and (now - a.t[-1]) < max(3.0, 5.0 / res["fps"])]
    live.sort(key=lambda a: -a.s[-1])
    body = tower(live, now, args.distance_per_lap, args.distance, codes, args.laps, {})
    head = (f"# 计时塔\n\n分析区间：起始 {args.start_sec:.1f}s，长度 {now:.1f}s，"
            f"共 {res['frames']} 帧；跑道中心线比例 {res['path'].mpp:.5f} m/px，"
            f"拟合残差 {res['rms']:.1f}px")
    _bh = getattr(res["path"], "band_half_m", None)
    note = ("\n\nGAP=落后领先者、INT=与前车的时间差，均按本人当前速度折算（F1 口径）；"
            "LAPS 为本次分析区间内跑完的完整圈数。预测完赛是跑步比赛增补列。\n"
            "速度与距离来自俯拍逐帧位移，含识别与链路延迟，成绩为参考值。")
    if _bh is not None:
        note += (f"\n中心线到跑道内沿 {float(_bh):.2f} m"
                 "（供赛道限制判定时作为 --inner-limit-m 的取值依据）。")
    text = "\n".join([head, "", body, note])
    print(text)
    written: list[str] = []
    if args.out_md:
        Path(args.out_md).write_text(text + "\n", encoding="utf-8")
        written.append(args.out_md)
    if args.out_csv:
        p = Path(args.out_csv)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", newline="", encoding="utf-8-sig") as fh:
            wr = csv.writer(fh)
            wr.writerow(["athlete", "time_s", "distance_m", "speed_mps", "offset_m"])
            for a in sorted(athletes, key=lambda x: x.aid):
                for i in range(len(a.t)):
                    wr.writerow([a.aid, f"{a.t[i]:.4f}", f"{a.s[i]:.3f}",
                                 f"{a.v[i]:.3f}", f"{a.off[i]:.3f}"])
        written.append(args.out_csv)
    if args.out_video:
        draw_overlay(video, Path(args.out_video), args, res, codes)
        written.append(args.out_video)
    summary = []
    for a in sorted(athletes, key=lambda x: -x.s[-1]):
        summary.append({"rank": len(summary) + 1, "aid": a.aid,
                        "code": codes.get(a.aid, f"R{a.aid:02d}"),
                        "distance_m": round(a.s[-1], 2),
                        "speed_mps": round(a.v[-1] if a.v else 0.0, 3),
                        "offset_m": round(a.off[-1], 2) if a.off else None,
                        "laps": a.laps,
                        "best_lap_s": round(min(a.lap_times), 3) if a.lap_times else None,
                        "samples": len(a.t)})
    emit_json({"status": "ok", "command": "field", "probe_verdict": probe_verdict,
               "fps": res["fps"],
               "frames": res["frames"], "work_scale": round(res["scale"], 4),
               "ellipse": [round(res["ellipse"].cx, 1), round(res["ellipse"].cy, 1),
                           round(res["ellipse"].a, 1), round(res["ellipse"].b, 1),
                           round(math.degrees(res["ellipse"].rot), 2)],
               "fit_rms_px": round(res["rms"], 3) if math.isfinite(res["rms"]) else None,
               "mpp": round(res["path"].mpp, 6),
               "band_half_m": (round(float(res["path"].band_half_m), 2)
                               if getattr(res["path"], "band_half_m", None) is not None
                               else None),
               "track_length_m": args.distance_per_lap,
               "elapsed_s": round(now, 3),
               "athletes": len(athletes),
               "results": summary, "written": written})
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp):
        sp.add_argument("--video", default=None)
        sp.add_argument("--start-sec", type=float, default=0.0)
        sp.add_argument("--max-frames", type=int, default=None)
        sp.add_argument("--fps", type=float, default=None, help="覆盖元数据帧率")
        sp.add_argument("--work-width", type=int, default=1600,
                        help="分析用的缩放宽度，0=原尺寸；选手很小时要放大这个值")
        sp.add_argument("--distance-per-lap", type=float, default=400.0,
                        help="拟合出的中心线对应的实际周长（米）；决定速度的绝对标定")
        sp.add_argument("--distance", type=float, default=800.0, help="比赛总距离（米）")
        sp.add_argument("--laps", type=float, default=None, help="总圈数，仅用于显示")
        sp.add_argument("--band", type=float, default=9.0, help="走廊半宽（米）")
        sp.add_argument("--thresh", type=int, default=28, help="前景差分阈值")
        sp.add_argument("--bg-frames", type=int, default=24)
        sp.add_argument("--bg-stride", type=int, default=8)
        sp.add_argument("--min-area-m2", type=float, default=0.10)
        sp.add_argument("--max-area-m2", type=float, default=6.0)
        sp.add_argument("--sample-points", type=int, default=260)
        sp.add_argument("--split-bin", type=float, default=0.6,
                        help="切人的弧长分箱宽度（米）")
        sp.add_argument("--split-sep", type=float, default=1.2,
                        help="切人时两个峰之间至少隔多少米")
        sp.add_argument("--gate", type=float, default=5.0, help="跟踪关联门限（米）")
        sp.add_argument("--window-sec", type=float, default=0.8, help="测速拟合窗口（秒）")
        sp.add_argument("--max-lost", type=int, default=45,
                        help="连续丢多少帧后判定离场；超车并行时要活得够久")
        sp.add_argument("--min-confirm", type=int, default=5,
                        help="新建轨迹至少连续命中多少帧才算一个选手")
        sp.add_argument("--track-source", choices=["auto", "background", "athletes"],
                        default="auto",
                        help="跑道中心线从哪来：背景里的跑道本体（推荐）/ 运动员点云 / 自动")
        sp.add_argument("--kerb-length", type=float, default=398.1,
                        help="内道牙一圏的实际长度（米），标准 400m 跑道为 398.1；用于定比例尺")
        sp.add_argument("--track-ellipse", default=None,
                        help="外部给定中心线 cx,cy,a,b,rot(度)，跳过自动拟合")
        sp.add_argument("--finish-at", type=float, default=None,
                        help="起终点线所在弧长（米）；默认取第一帧领跑者位置")
        sp.add_argument("--names", default=None, help="按起始顺序给出的代号，逗号分隔")
        sp.add_argument("--skip-probe", action="store_true",
                        help="跳过开跑前的素材体检；仅在明确接受不可信结果时使用，JSON 标记 skipped")
        sp.add_argument("--probe-width", type=int, default=480, help="体检用的缩放宽度")
        sp.add_argument("--probe-windows", type=int, default=16,
                        help="把采样窗口铺满整段录像；0 则只看 --start-sec 附近")
        sp.add_argument("--probe-frames", type=int, default=10, help="每个窗口连取多少帧")
        sp.add_argument("--max-drift-pct-per-s", type=float, default=0.5,
                        help="镜头漂移上限（占画面宽 %% / 秒），超过就判不合格")
        sp.add_argument("--max-fg-pct", type=float, default=25.0,
                        help="前景像素占画面上限（%%），超过说明不是一条跑道赛")
        sp.add_argument("--track-limits", action="store_true",
                        help="在 --out-video 上叠加赛道限制可视化：画出内道白线（红色警戒线），"
                             "并把越过内线的选手标红并加 WARNING 字样")
        sp.add_argument("--out-md", default=None)
        sp.add_argument("--out-csv", default=None)
        sp.add_argument("--out-video", default=None)

    pf = sub.add_parser("field", help="分析实拍录像")
    common(pf)
    pf.set_defaults(func=cmd_field, out_dir=None, seconds=60.0, athletes=8)

    pp = sub.add_parser("probe", help="素材体检：先判这段录像能不能做逐帧背景差分")
    common(pp)
    pp.set_defaults(func=cmd_probe)

    ps = sub.add_parser("selftest", help="合成场地赛自检")
    common(ps)
    ps.add_argument("--out-dir", required=True)
    ps.add_argument("--seconds", type=float, default=60.0)
    ps.add_argument("--athletes", type=int, default=8)
    ps.add_argument("--synthetic-rot", type=float, default=0.0,
                    help="合成跑道在画面里旋转多少度")
    ps.set_defaults(func=cmd_selftest)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
