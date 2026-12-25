# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""通用运动学分析（Kinematics）：与运动项目无关的物理量计算。

分层里的第 ② 层（视觉输入 → **运动学分析** → 规则引擎 → 报告生成）：

    ① 视觉层（referee_field.py）给轨迹 → ② 本层算物理 → ③ rule_engine.py 把物理翻译成判定。

只算，不判：本模块**不产生任何判定**，只产出速度、抛物线参数、落点这些**事实**。
所有函数都是纯函数（输入数组，输出数值），可直接单元测试。
单位口径：距离用米、时间用秒、y 向上为正（图像坐标请先用 mpp 换算并翻转 y 轴）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


# --------------------------------------------------------------------------- #
# 速度：最小二乘窗口拟合（与 referee_field.fit_speed 同一思路，但独立实现）
# --------------------------------------------------------------------------- #
def speed_from_track(x, y, t, window: int = 9) -> list[float]:
    """由坐标序列求速度（单位：输入单位/秒）。

    在一个窗口内分别对 x(t)、y(t) 做线性最小二乘，合速度 = hypot(vx, vy)。
    用线性拟合而不是两点差分，是为了压掉像素边缘的量化抖动。
    端点处窗口自动收缩（首尾帧只用相邻点），保证长度与输入一致。
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    t = np.asarray(t, dtype=float)
    n = len(t)
    if n < 2:
        return [0.0] * n
    half = max(1, window // 2)
    out = np.zeros(n)
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        if hi - lo < 2:
            lo, hi = max(0, i - 1), min(n, i + 2)
        tt = t[lo:hi]
        if np.ptp(tt) < 1e-12:
            out[i] = 0.0
            continue
        vx = np.polyfit(tt, x[lo:hi], 1)[0]
        vy = np.polyfit(tt, y[lo:hi], 1)[0]
        out[i] = math.hypot(vx, vy)
    return out.tolist()


# --------------------------------------------------------------------------- #
# 抛体运动：x(t) 线性、y(t) 二次（真空抛物线模型，y 向上为正）
# --------------------------------------------------------------------------- #
@dataclass
class ProjectileFit:
    """一次抛体拟合的结果。y 向上为正，重力方向为负（ay 理论值 ≈ -g）。"""
    vx: float          # 水平速度 m/s
    vy0: float         # 出手时刻的竖直初速度 m/s
    ay: float          # 竖直加速度 m/s²（真空抛物线应 ≈ -9.81）
    x0: float          # 出手点 x（米）
    y0: float          # 出手点 y（米）
    t0: float          # 出手时刻（秒，取轨迹首帧）
    r2: float          # y(t) 拟合优度（越接近 1 越像抛物线）

    def x_at(self, t: float) -> float:
        return self.x0 + self.vx * (t - self.t0)

    def y_at(self, t: float) -> float:
        return self.y0 + self.vy0 * (t - self.t0) + 0.5 * self.ay * (t - self.t0) ** 2

    def vy_at(self, t: float) -> float:
        return self.vy0 + self.ay * (t - self.t0)

    def launch_speed(self) -> float:
        """出手速度 = hypot(vx, vy0)。"""
        return math.hypot(self.vx, self.vy0)


def fit_projectile(t, x, y) -> ProjectileFit:
    """最小二乘拟合真空抛物线。x(t) 拟一次、y(t) 拟二次，y 向上为正。

    返回 ProjectileFit。输入应为**空中段**（出手到落地前的连续轨迹）；
    若混入落地后的静止帧，拟合优度会明显下降（这本身也是异常信号）。
    """
    t = np.asarray(t, dtype=float)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(t) < 5:
        raise ValueError("抛物线拟合至少需要 5 个采样点")
    t0 = float(t[0])
    tau = t - t0

    # x(t) = x0 + vx * τ        （一次）
    cx = np.polyfit(tau, x, 1)
    vx, x0 = float(cx[0]), float(cx[1])

    # y(t) = y0 + vy0 * τ + 0.5 * ay * τ²   （二次，二次项系数 = 0.5*ay）
    cy = np.polyfit(tau, y, 2)
    ay = float(2.0 * cy[0])
    vy0 = float(cy[1])
    y0 = float(cy[2])

    # 拟合优度（只看 y，x 是匀速线性、恒接近 1）
    y_pred = np.polyval(cy, tau)
    ss_res = float(((y - y_pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0

    return ProjectileFit(vx=vx, vy0=vy0, ay=ay, x0=x0, y0=y0, t0=t0, r2=r2)


def predict_landing(fit: ProjectileFit, y_ground: float):
    """解 y(t) = y_ground 的落地根，返回 (落地时刻 t_land, 落点 x_land)。

    取 t0 之后的**较大**实根（出手到落地的正向时间）；无实根、或根在出手前，返回 None。
    """
    a = 0.5 * fit.ay
    b = fit.vy0
    c = fit.y0 - y_ground
    if abs(a) < 1e-9:
        if abs(b) < 1e-9:
            return None
        tau = -c / b
        return (fit.t0 + tau, fit.x0 + fit.vx * tau) if tau > 0 else None
    disc = b * b - 4 * a * c
    if disc < 0:
        return None
    r = math.sqrt(disc)
    tau = max((-b + r) / (2 * a), (-b - r) / (2 * a))
    if tau <= 0:
        return None
    return (fit.t0 + tau, fit.x0 + fit.vx * tau)


def resolve_video_fps(metadata_fps: float | None, override_fps: float | None = None,
                      fallback_fps: float = 60.0) -> tuple[float, float, bool]:
    """统一合成、时间戳和写出视频使用的帧率。

    返回 (实际使用帧率, 视频元数据帧率, 显式帧率是否与元数据明显不一致)。
    未显式指定且元数据不可用时退回 fallback_fps。
    """
    metadata = float(metadata_fps) if metadata_fps is not None and math.isfinite(
        float(metadata_fps)) and float(metadata_fps) > 0 else 0.0
    if override_fps is not None and math.isfinite(float(override_fps)) and float(override_fps) > 0:
        override = float(override_fps)
        tolerance = max(0.05, 0.01 * max(metadata, override))
        mismatch = metadata > 0 and abs(override - metadata) > tolerance
        return override, metadata, mismatch
    if metadata > 0:
        return metadata, metadata, False
    return fallback_fps, 0.0, False


def peak_speed(fit: ProjectileFit, t_end: float | None = None) -> float:
    """区间内的最大瞬时速度。

    真空抛物线的速度在出手与落地两端最大、顶点最小。
    给了 t_end（通常为落地时刻）就取两端较大值；没给则返回出手速度。
    """
    v0 = fit.launch_speed()
    if t_end is None:
        return v0
    vend = math.hypot(fit.vx, fit.vy_at(t_end))
    return max(v0, vend)


# --------------------------------------------------------------------------- #
# 自检
# --------------------------------------------------------------------------- #
def _self_check() -> int:
    fails: list[str] = []

    # 1) 速度：匀速直线应精确还原
    t = np.arange(0, 2, 0.1)
    v = speed_from_track(3.0 * t, -1.5 * t + 5, t, window=5)
    if max(abs(s - math.hypot(3.0, 1.5)) for s in v) > 1e-6:
        fails.append("匀速速度还原失败")

    # 2) 抛物线拟合：用真值生成，应精确还原系数与落点
    vx0, vy0, g, y0 = 4.0, 8.0, -9.81, 2.0
    tt = np.linspace(0, 1.6, 60)
    xx = 1.0 + vx0 * tt
    yy = y0 + vy0 * tt + 0.5 * g * tt ** 2
    fit = fit_projectile(tt, xx, yy)
    if abs(fit.vx - vx0) > 1e-6 or abs(fit.vy0 - vy0) > 1e-6 or abs(fit.ay - g) > 1e-6:
        fails.append(f"抛物线系数还原失败：{fit}")
    if fit.r2 < 0.9999:
        fails.append(f"理想数据拟合优度应≈1：{fit.r2}")
    land = predict_landing(fit, 0.0)
    tau_true = (vy0 + math.sqrt(vy0 ** 2 + 2 * abs(g) * y0)) / abs(g)
    if land is None or abs(land[0] - tau_true) > 1e-6 or abs(land[1] - (1.0 + vx0 * tau_true)) > 1e-6:
        fails.append(f"落点预测失败：{land} vs t={tau_true:.4f}")
    pk = peak_speed(fit, land[0] if land else None)
    if abs(pk - max(math.hypot(vx0, vy0), math.hypot(vx0, vy0 + g * tau_true))) > 1e-6:
        fails.append(f"峰值速度失败：{pk}")

    # 3) 加噪后落点仍应接近真值（线性回归的鲁棒性）
    rng = np.random.default_rng(7)
    fit2 = fit_projectile(tt, xx + rng.normal(0, 0.01, len(tt)), yy + rng.normal(0, 0.01, len(tt)))
    land2 = predict_landing(fit2, 0.0)
    if land2 is None or abs(land2[1] - (1.0 + vx0 * tau_true)) > 0.2:
        fails.append(f"带噪落点偏差过大：{land2}")

    # 帧率选择：已有视频优先使用元数据；显式参数只在明显不一致时告警，缺省退回 60 fps。
    fps, meta_fps, mismatch = resolve_video_fps(30.0, 60.0)
    if fps != 60.0 or meta_fps != 30.0 or not mismatch:
        fails.append(f"显式帧率不一致检测异常：{fps}, {meta_fps}, {mismatch}")
    fps, _, mismatch = resolve_video_fps(30.0, None)
    if fps != 30.0 or mismatch:
        fails.append(f"元数据帧率选择异常：{fps}, {mismatch}")
    fps, _, mismatch = resolve_video_fps(None, None)
    if fps != 60.0 or mismatch:
        fails.append(f"缺省帧率回退异常：{fps}, {mismatch}")

    if fails:
        print("运动学自检失败：")
        for f in fails:
            print("  -", f)
        return 1
    print("运动学自检通过：速度 / 抛物线系数 / 落点预测 / 峰值速度 / 带噪鲁棒性")
    return 0


if __name__ == "__main__":
    raise SystemExit(_self_check())
