# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]   # generic 引擎经 kinematics 用到 numpy
# ///
"""规则引擎（RuleEngine）：把「与项目无关的运动学事实」翻译成「某个运动项目的判定」。

平台分层（本模块只占第三层，视觉与运动学层完全复用）：

    ① 视觉输入              ② 运动学分析            ③ 规则引擎           ④ 报告生成
    referee_field.py   →   kinematics.py       →   rule_engine.py  →   fusion_engine.py
    逐帧检测 / 跟踪 /     速度 / 抛物线 /         项目规则与判定        计时塔 / 裁判报告
    跑道与场地标定        落点 / 峰值球速         （本模块）            （多模式共用）

**换一个运动项目 = 新增一个 RuleEngine 子类并注册**，视觉与运动学层不动。

硬约束（沿用项目诚实性红线）：
  1. 规则引擎**只读**运动学事实，绝不覆盖或修正运动学层给出的量；
  2. 每条判定都必须带数字证据，且 authority 恒为 `advisory`——本平台不做官方判定；
  3. 输入不足时返回「未判定」，**不猜**（na 而非 ok）；
  4. 阈值等参数由 `declare_params()` 声明，不在代码里写死。

自检：`uv run scripts/rule_engine.py`
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from math import isfinite
from typing import Any


# --------------------------------------------------------------------------- #
# 数据结构：事实（运动学层产出）与判定（规则层产出）
# --------------------------------------------------------------------------- #
@dataclass
class Track:
    """一个被跟踪主体的时间序列——与运动项目无关的通用形状。

    选手、球、赛马、冰壶……在规则层眼里都只是「带时间戳的二维轨迹 + 派生的速度/横向偏移」。
    """
    subject: str                                   # 主体标识：A05 / ball / team_home:9 …
    t: list[float] = field(default_factory=list)   # 秒
    x: list[float] = field(default_factory=list)   # 米（或像素，口径由 meta 声明）
    y: list[float] = field(default_factory=list)   # 米
    speed: list[float] = field(default_factory=list)    # m/s（运动学层算好，规则层只读）
    lateral: list[float] = field(default_factory=list)  # 相对基准线的带符号横向偏移（负=向内/向左）


@dataclass
class KinematicsFacts:
    """运动学分析层的全部产物：只有事实，没有规则。"""
    tracks: list[Track] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)   # fps / mpp / 基准线 / 场次 …


@dataclass
class Verdict:
    """一条判定：描述「发生了什么」，并给出证据。不改任何原始量。"""
    code: str                       # 机器可读码：track_limit / offside / shot_speed …
    level: str                      # info / warning / alert
    subject: str                    # 主体
    message: str                    # 给人看的白话
    evidence: dict[str, Any] = field(default_factory=dict)   # 数字证据（帧数、米、秒、m/s…）
    authority: str = "advisory"     # 恒为 advisory：平台不构成官方判定

    def __post_init__(self) -> None:
        if self.authority != "advisory":
            raise ValueError("RuleEngine 的判定恒为 advisory：平台不做官方判定")
        if self.level not in ("info", "warning", "alert"):
            raise ValueError(f"非法 level：{self.level}")


@dataclass
class RuleParam:
    """规则引擎声明的参数：供 CLI / 配置文件注入，避免项目参数写死在代码里。"""
    name: str
    kind: type = float
    default: Any = None
    help: str = ""


# --------------------------------------------------------------------------- #
# 引擎抽象
# --------------------------------------------------------------------------- #
class RuleEngine(ABC):
    """运动项目规则引擎的抽象基类。

    子类只需三件事：
      * ``MODE`` / ``TITLE``  —— 模式名（CLI 的 --mode 取值）与显示名
      * ``declare_params()``  —— 本项目需要哪些参数
      * ``evaluate()``        —— 用事实算出判定
    """

    MODE: str = ""
    TITLE: str = ""

    def __init__(self, **params: Any) -> None:
        self.params: dict[str, Any] = {}
        for p in self.declare_params():
            self.params[p.name] = params.get(p.name, p.default)
        self._apply_params()

    # ---- 子类可覆写
    def declare_params(self) -> list[RuleParam]:
        """声明本模式的参数。默认无参数。"""
        return []

    def _apply_params(self) -> None:
        """把 self.params 落到实例属性 / 做合法性校验（默认什么都不做）。"""

    def requires(self) -> dict[str, bool]:
        """声明需要运动学层提供哪些能力，供上层校验输入是否够用。"""
        return {"tracks": True}

    def missing_inputs(self, facts: KinematicsFacts) -> list[str]:
        """返回缺失的必要输入；非空表示本引擎只能给「未判定」。"""
        out: list[str] = []
        req = self.requires()
        if req.get("tracks") and not facts.tracks:
            out.append("tracks")
        if req.get("lateral") and not any(tr.lateral for tr in facts.tracks):
            out.append("lateral")
        return out

    # ---- 必须实现
    @abstractmethod
    def evaluate(self, facts: KinematicsFacts) -> list[Verdict]:
        """把运动学事实翻译成判定。**只读 facts，不得修改。**"""

    # ---- 通用
    def describe(self) -> str:
        ps = "、".join(f"{p.name}={self.params[p.name]}" for p in self.declare_params())
        return f"{self.MODE}（{self.TITLE}）" + (f"｜参数：{ps}" if ps else "")

    def unmet_note(self, facts: KinematicsFacts) -> Verdict | None:
        """输入不足时统一产出的「未判定」条目（避免各引擎各写一套）。"""
        miss = self.missing_inputs(facts)
        if not miss:
            return None
        return Verdict(code=f"{self.MODE}_unavailable", level="info", subject="全场",
                       message=f"缺少必要输入：{'、'.join(miss)}，本模式不作判定。",
                       evidence={"missing": miss})


# --------------------------------------------------------------------------- #
# 通用几何判定助手（场地界内外 / 目标区）——与运动项目无关，各引擎复用
# --------------------------------------------------------------------------- #
def court_in_out(x: float, y: float, court: tuple[float, float, float, float]) -> tuple[bool, float]:
    """场地界内/界外：court = (x0, x1, y0, y1)（米）。返回 (是否在界内, 越界距离米)。"""
    x0, x1, y0, y1 = court
    if x0 <= x <= x1 and y0 <= y <= y1:
        return True, 0.0
    dx = max(x0 - x, x - x1, 0.0)
    dy = max(y0 - y, y - y1, 0.0)
    return False, (dx * dx + dy * dy) ** 0.5


def crosses_goal_line(ball: "Track", goal_x: float, direction: float,
                      post_y0: float, post_y1: float) -> tuple[bool, float | None, int | None]:
    """判断相邻采样之间是否沿进攻方向越过球门线，并线性插值门柱间的 y 坐标。"""
    for i in range(1, min(len(ball.x), len(ball.y))):
        x_prev, x_curr = ball.x[i - 1], ball.x[i]
        y_prev, y_curr = ball.y[i - 1], ball.y[i]
        if not all(isfinite(v) for v in (x_prev, x_curr, y_prev, y_curr)):
            continue
        before = (x_prev - goal_x) * direction
        after = (x_curr - goal_x) * direction
        if before < 0.0 and after >= 0.0 and x_curr != x_prev:
            ratio = (goal_x - x_prev) / (x_curr - x_prev)
            y_cross = y_prev + ratio * (y_curr - y_prev)
            if post_y0 <= y_cross <= post_y1:
                return True, y_cross, i
    return False, None, None


# --------------------------------------------------------------------------- #
# 模式注册表：--mode 的取值 = 各引擎声明的 MODE
# --------------------------------------------------------------------------- #
REGISTRY: dict[str, type[RuleEngine]] = {}


def register_engine(cls: type[RuleEngine]) -> type[RuleEngine]:
    if not cls.MODE:
        raise ValueError(f"{cls.__name__} 必须声明 MODE")
    if cls.MODE in REGISTRY:
        raise ValueError(f"模式 {cls.MODE} 已被 {REGISTRY[cls.MODE].__name__} 占用")
    REGISTRY[cls.MODE] = cls
    return cls


def get_engine(mode: str, **params: Any) -> RuleEngine:
    if mode not in REGISTRY:
        raise KeyError(f"未知模式 {mode}；可用：{', '.join(available_modes())}")
    return REGISTRY[mode](**params)


def available_modes() -> list[str]:
    return sorted(REGISTRY)


# --------------------------------------------------------------------------- #
# 内置引擎① 田径（把已有判定搬进新抽象，行为保持不变）
# --------------------------------------------------------------------------- #
@register_engine
class TrackRuleEngine(RuleEngine):
    """田径场地赛：内道切线（Track Limits）预警。

    这是把既有的田径判定**原样**搬进新抽象：同样的阈值语义（off < -inner_limit 即越界）、
    同样的证据字段（越界帧数 / 样本数 / 最大向内偏移），因此表格与可视化输出不变。
    """

    MODE = "track"
    TITLE = "田径场地赛"

    def declare_params(self) -> list[RuleParam]:
        return [RuleParam("inner_limit_m", float, None,
                          "内侧白线位置：相对视觉中心线向内多少米（取 field 输出的 band_half_m）")]

    def _apply_params(self) -> None:
        v = self.params.get("inner_limit_m")
        self.inner_limit_m: float | None = float(v) if v is not None else None

    def requires(self) -> dict[str, bool]:
        return {"tracks": True, "lateral": True}

    def evaluate(self, facts: KinematicsFacts) -> list[Verdict]:
        out: list[Verdict] = []
        note = self.unmet_note(facts)
        if note is not None:
            out.append(note)
            return out
        if self.inner_limit_m is None:
            out.append(Verdict(code="track_limit", level="info", subject="全场",
                               message="未给内道白线位置（inner_limit_m），赛道限制不作判定。",
                               evidence={"reason": "no_threshold"}))
            return out

        thr = self.inner_limit_m
        for tr in facts.tracks:
            if not tr.lateral:
                out.append(Verdict(code="track_limit", level="info", subject=tr.subject,
                                   message="无横向偏移样本，赛道限制未判定。",
                                   evidence={"samples": 0}))
                continue
            over = [o for o in tr.lateral if o < -thr]
            if over:
                out.append(Verdict(
                    code="track_limit", level="warning", subject=tr.subject,
                    message=(f"越过内道白线：越界 {len(over)}/{len(tr.lateral)} 帧，"
                             f"最大向内 {abs(min(over)):.2f} m（阈值 {thr:.2f} m）。需裁判最终确认。"),
                    evidence={"violating_samples": len(over), "samples": len(tr.lateral),
                              "max_inward_m": round(abs(min(over)), 3), "threshold_m": thr}))
            else:
                out.append(Verdict(code="track_limit", level="info", subject=tr.subject,
                                   message="未发现内道切线。",
                                   evidence={"violating_samples": 0, "samples": len(tr.lateral)}))
        return out


# --------------------------------------------------------------------------- #
# 足球：越位位置预警、进球与界内外
# --------------------------------------------------------------------------- #
@register_engine
class FootballRuleEngine(RuleEngine):
    """足球：半自动越位（SAOT）——动态越位线 + 越位预警。

    调用方将轨迹截到队友触球帧。进攻球员须在对方半场，且比球和倒数第二名
    对手都更靠近对方球门线，才提示越位位置。无球坐标时保留防守线参考预警。
    是否参与实际比赛由裁判复核。进球和出界单独使用球的二维轨迹。
    """

    MODE = "football"
    TITLE = "足球"

    def declare_params(self) -> list[RuleParam]:
        return [RuleParam("attack_direction", float, 1.0, "进攻方向：+1 表示向 +x 攻，-1 表示向 -x 攻"),
                RuleParam("half_x", float, None, "中线 x（米）；不给则取全体球员 x 的中位数"),
                RuleParam("offside_line_x", float, None, "强制指定最终越位线 x（米）；默认根据防守方与球的位置计算"),
                RuleParam("pitch_x1", float, 105.0, "场地长（米），用于出界判定"),
                RuleParam("pitch_y1", float, 68.0, "场地宽（米），用于出界判定"),
                RuleParam("goal_x", float, 105.0, "球门线 x（米），用于进球判定"),
                RuleParam("post_y0", float, 30.34, "近门柱 y（米）"),
                RuleParam("post_y1", float, 37.66, "远门柱 y（米）")]

    def evaluate(self, facts: KinematicsFacts) -> list[Verdict]:
        ball = next((tr for tr in facts.tracks if "ball" in tr.subject.lower()), None)
        out = self._evaluate_offside(facts, ball)
        if ball is not None and ball.x and len(ball.x) == len(ball.y):
            out.extend(self._evaluate_ball(ball))
        return out

    def _evaluate_offside(self, facts: KinematicsFacts, ball: Track | None) -> list[Verdict]:
        out: list[Verdict] = []
        att = [tr for tr in facts.tracks if tr.subject.lower().startswith(("att", "atk"))
               and tr.x and isfinite(tr.x[-1])]
        deff = [tr for tr in facts.tracks if tr.subject.lower().startswith("def")
                and tr.x and isfinite(tr.x[-1])]
        forced = self.params.get("offside_line_x")
        counts = {"attackers": len(att), "defenders": len(deff)}
        if not att or len(deff) < (2 if forced is None else 1):
            return [Verdict(code="offside_unavailable", level="info", subject="全场",
                            message="有效球员轨迹不足，无法判定越位位置。", evidence=counts)]

        # 未带时间戳的输入沿用末帧快照约定。已知不同帧的坐标不可比较。
        times = {tr.t[-1] for tr in att + deff if tr.t}
        ball_x = None
        if forced is None and ball is not None and ball.x and isfinite(ball.x[-1]):
            ball_x = float(ball.x[-1])
            if ball.t:
                times.add(ball.t[-1])
        if len(times) > 1 or any(not isfinite(t) for t in times):
            return [Verdict(code="offside_unavailable", level="info", subject="全场",
                            message="轨迹末帧时刻不一致，无法判定越位位置。", evidence=counts)]

        direction = 1.0 if float(self.params.get("attack_direction", 1.0)) >= 0 else -1.0

        def last_x(tr: Track) -> float:
            return float(tr.x[-1])

        # 中线
        half = self.params.get("half_x")
        if half is None:
            allx = sorted(last_x(tr) for tr in att + deff)
            half = allx[len(allx) // 2]
        half = float(half)

        # 取沿进攻方向更靠前的位置。只在输出证据时舍入，平齐不预警。
        if forced is not None:
            line = float(forced)
            basis = "手动指定"
        else:
            defxs = sorted((last_x(tr) for tr in deff), reverse=(direction > 0))
            line = defxs[1]
            if ball_x is None:
                basis = "缺少球位，仅参考倒数第二名防守队员"
            elif (ball_x - line) * direction > 0:
                line = ball_x
                basis = "球的位置"
            else:
                basis = "倒数第二名防守队员"
        out.append(Verdict(code="offside_line", level="info", subject="越位线",
                           message=f"动态越位线 x = {line:.2f} m（{basis}）。",
                           evidence={"offside_line_x": round(line, 3), "defenders": len(deff),
                                     "ball_x": round(ball_x, 3) if ball_x is not None else None,
                                     "attack_direction": direction, "half_x": round(half, 3)}))

        for tr in att:
            ax = last_x(tr)
            beyond = (ax - line) * direction > 0       # 越过越位线（朝进攻方向）
            in_half = (ax - half) * direction > 0      # 身处对方半场
            if beyond and in_half:
                margin = abs(ax - line)
                out.append(Verdict(code="offside", level="warning", subject=tr.subject,
                                   message=(f"疑似处于越位位置：超出参考线 {margin:.2f} m"
                                            f"（越位线 {line:.2f} m）。需 VAR / 裁判最终复核。"),
                                   evidence={"x": round(ax, 3), "offside_line_x": round(line, 3),
                                             "margin_m": round(margin, 3), "in_opponent_half": True}))
            else:
                out.append(Verdict(code="offside", level="info", subject=tr.subject,
                                   message="未触发越位位置预警（未超出越位线或在本方半场）。",
                                   evidence={"x": round(ax, 3), "offside_line_x": round(line, 3),
                                             "in_opponent_half": bool(in_half)}))

        return out

    def _evaluate_ball(self, ball: Track) -> list[Verdict]:
        """进球优先于出界，只依赖球的二维轨迹。"""
        direction = 1.0 if float(self.params.get("attack_direction", 1.0)) >= 0 else -1.0
        # 标准场地的左球门线在 x=0；向右进攻时才使用可配置的右球门线。
        goal_x = float(self.params["goal_x"]) if direction > 0 else 0.0
        py0, py1 = float(self.params["post_y0"]), float(self.params["post_y1"])
        crossed, y_cross, frame = crosses_goal_line(
            ball, goal_x, direction, py0, py1)
        if crossed:
            return [Verdict(code="goal", level="alert", subject="球",
                            message="进球！球沿进攻方向越过球门线且在两门柱之间。",
                            evidence={"goal_x": goal_x, "attack_direction": direction,
                                      "crossing_y": round(y_cross, 3),
                                      "crossing_frame": frame,
                                      "post_y": [py0, py1],
                                      "note": "2D 俯视不含高度，横梁争议需复核"})]

        bx, by = ball.x[-1], ball.y[-1]
        if not (isfinite(bx) and isfinite(by)):
            return []
        pitch = (0.0, float(self.params["pitch_x1"]), 0.0, float(self.params["pitch_y1"]))
        inside, margin = court_in_out(bx, by, pitch)
        if not inside:
            return [Verdict(code="out_of_bounds", level="warning", subject="球",
                            message=f"出界：球 ({bx:.2f}, {by:.2f}) 超出场地 {margin:.2f} m。",
                            evidence={"x": bx, "y": by, "out_by_m": round(margin, 3)})]
        return [Verdict(code="out_of_bounds", level="info", subject="球",
                        message="球在界内。", evidence={"x": bx, "y": by})]


# --------------------------------------------------------------------------- #
# 预留引擎③ 通用球类（占位：抛物线拟合 + 落点预测 + 峰值球速）
# --------------------------------------------------------------------------- #
@register_engine
class GenericBallRuleEngine(RuleEngine):
    """通用球类：抛物线拟合 / 落点预测 / 峰值球速。

    物理量全部委托给运动学层（kinematics.py），本类只负责把结果翻译成判定，
    因此篮球、羽毛球、排球等可以直接复用同一套运动学实现。
    """

    MODE = "generic"
    TITLE = "通用球类"

    def declare_params(self) -> list[RuleParam]:
        return [RuleParam("gravity", float, 9.81, "重力加速度（m/s²）"),
                RuleParam("ground_y", float, None,
                          "地面在场地坐标下的 y（米）；未标定时仅采信末段已稳定的落地/滚动高度")]

    def evaluate(self, facts: KinematicsFacts) -> list[Verdict]:
        import kinematics  # 运动学层（同目录，惰性导入以便本模块独立）

        out: list[Verdict] = []
        # 找球：优先 subject 含 "ball"，否则取第一条轨迹
        balls = [tr for tr in facts.tracks if "ball" in tr.subject.lower()] or facts.tracks
        if not balls:
            out.append(Verdict(code="ball_unavailable", level="info", subject="球",
                               message="没有检测到球体轨迹，无法判定。",
                               evidence={"reason": "no_ball"}))
            return out
        tr = balls[0]
        if len(tr.t) < 5:
            out.append(Verdict(code="ball_unavailable", level="info", subject=tr.subject,
                               message=f"轨迹样本过少（{len(tr.t)} 帧），无法拟合抛物线。",
                               evidence={"samples": len(tr.t)}))
            return out

        gravity = float(self.params.get("gravity", 9.81))
        try:
            (fit, land, ground_y, landing_status, contact,
             confidence_reasons) = self._projectile_analysis(tr)
        except ValueError as exc:
            out.append(Verdict(code="ball_unavailable", level="warning", subject=tr.subject,
                               message=f"抛物线拟合失败：{exc}", evidence={}))
            return out
        pk = kinematics.peak_speed(fit, land[0] if land else None)

        contact_evidence = {}
        if contact is not None:
            contact_evidence = {
                "first_contact_t_s": round(contact["t"], 3),
                "first_contact_x_m": round(contact["x"], 3),
                "first_contact_y_m": round(contact["y"], 3),
                "first_contact_frame": contact["index"],
            }
        common_evidence = {
            "ground_y_m": round(ground_y, 3) if ground_y is not None else None,
            "landing_status": landing_status,
            **contact_evidence,
            "confidence_reasons": confidence_reasons,
        }

        out.append(Verdict(
            code="ball_speed", level="info", subject=tr.subject,
            message=(f"峰值球速 {pk:.2f} m/s（出手 {fit.launch_speed():.2f} m/s，"
                     f"拟合优度 {fit.r2:.3f}）。"),
            evidence={"peak_speed_mps": round(pk, 3),
                      "launch_speed_mps": round(fit.launch_speed(), 3),
                      "vx": round(fit.vx, 3), "vy0": round(fit.vy0, 3),
                      "ay": round(fit.ay, 3), "gravity_ref": gravity, "r2": round(fit.r2, 4)}))
        if land is not None:
            low_confidence = landing_status == "low_confidence"
            message = (
                "预测落点可信度不足；界内外优先采用首次触地位置。"
                if low_confidence else
                f"预测落点 x = {land[1]:.2f} m（落地时刻 {land[0]:.2f} s，"
                f"地面 y = {ground_y:.2f} m）。"
            )
            out.append(Verdict(
                code="landing",
                level="warning" if low_confidence else "info",
                subject=tr.subject,
                message=message,
                evidence={"x_land_m": round(land[1], 3),
                          "t_land_s": round(land[0], 3),
                          "r2": round(fit.r2, 4),
                          **common_evidence}))
        elif ground_y is not None:
            out.append(Verdict(code="landing", level="warning", subject=tr.subject,
                               message="无法预测落点（抛物线无正时间落地根或已在地面之下）。",
                               evidence={"r2": round(fit.r2, 4), **common_evidence}))
        else:
            out.append(Verdict(
                code="landing", level="warning", subject=tr.subject,
                message=("轨迹没有可确认的落地段，且未标定 ground_y；"
                         "不能把空中截断的末帧当作落点。"),
                evidence={"x_land_m": None, "t_land_s": None,
                          "r2": round(fit.r2, 4),
                          "reason": "airborne_unconfirmed",
                          **common_evidence}))
        return out

    @classmethod
    def _finite_y_samples(cls, tr: Track) -> list[tuple[int, float]]:
        return [(i, float(y)) for i, y in enumerate(tr.y) if isfinite(float(y))]

    @classmethod
    def _settled_ground_y(cls, tr: Track) -> float | None:
        samples = cls._finite_y_samples(tr)
        if len(samples) < 2:
            return None
        ys = [y for _, y in samples]
        last_y, prev_y = ys[-1], ys[-2]
        y_span = max(ys) - min(ys)
        settle_tol = max(0.05, 0.02 * y_span)
        # 落地后滚动/静止时，末两帧高度应稳定且接近本段最低高度。仅在末帧下降、
        # 尚未触地时，不能把最小值当成地面。
        if abs(last_y - prev_y) <= settle_tol and last_y <= min(ys) + settle_tol:
            return min(ys)
        return None

    @classmethod
    def _first_contact_index(cls, tr: Track, ground_y: float) -> int | None:
        samples = cls._finite_y_samples(tr)
        if len(samples) < 2:
            return None
        ys = [y for _, y in samples]
        y_span = max(ys) - min(ys)
        contact_tol = max(0.05, 0.02 * y_span)
        airborne_seen = False
        # 先确认轨迹曾高于地面容差，再找首次回到容差内的样本；触地后立即反弹时，
        # 后续反弹高点可能高于初始起跳点，不能只扫描全局最高点之后的下降段。
        for pos, y_value in enumerate(ys):
            if y_value > ground_y + contact_tol:
                airborne_seen = True
            elif airborne_seen and y_value <= ground_y + contact_tol:
                return samples[pos][0]
        return None

    @classmethod
    def _contact_point(cls, tr: Track, index: int | None) -> dict | None:
        if index is None or index >= len(tr.t) or index >= len(tr.x) or index >= len(tr.y):
            return None
        try:
            t, x, y = float(tr.t[index]), float(tr.x[index]), float(tr.y[index])
        except (TypeError, ValueError, IndexError):
            return None
        if not all(isfinite(v) for v in (t, x, y)):
            return None
        return {"index": index, "t": t, "x": x, "y": y}

    def _resolved_ground_y(self, tr: Track) -> tuple[float | None, str]:
        explicit = self.params.get("ground_y")
        if explicit is not None:
            return float(explicit), "calibrated"

        ground_y = self._settled_ground_y(tr)
        if ground_y is not None:
            return ground_y, "observed_settled"
        return None, "uncalibrated"

    def _projectile_analysis(self, tr: Track):
        import kinematics  # 运动学层（同目录，惰性导入以便本模块独立）

        ground_y, landing_status = self._resolved_ground_y(tr)
        contact = None
        fit_end = len(tr.t)
        if ground_y is not None:
            contact_index = self._first_contact_index(tr, ground_y)
            contact = self._contact_point(tr, contact_index)
            if contact is not None:
                # 首次触地后的滚动、反弹和平段只用于确定地面高度，不参与飞行段拟合。
                fit_end = contact["index"]

        fit = kinematics.fit_projectile(
            tr.t[:fit_end], tr.x[:fit_end], tr.y[:fit_end])
        if ground_y is None:
            return fit, None, None, "airborne_unconfirmed", None, []

        land = kinematics.predict_landing(fit, ground_y)
        reasons: list[str] = []
        if fit.r2 < 0.90:
            reasons.append(f"flight_r2_{fit.r2:.3f}_below_0.90")
        if contact is not None:
            sample_dt = sum(
                float(tr.t[i + 1]) - float(tr.t[i]) for i in range(fit_end - 1)
                if isfinite(float(tr.t[i + 1])) and isfinite(float(tr.t[i]))
            ) / max(1, fit_end - 1)
            time_tol = max(0.05, 2.0 * sample_dt)
            if land is not None and land[0] > contact["t"] + time_tol:
                reasons.append("predicted_landing_after_first_contact")
        if reasons:
            landing_status = "low_confidence"
        return fit, land, ground_y, landing_status, contact, reasons

    def _landing_boundary_point(self, ball: Track, verdicts: list[Verdict]):
        """返回应参与界内外判定的落点；空中未确认或无落地根时返回 (None, None, status)。"""
        landing = next((v for v in verdicts if v.code == "landing"), None)
        if landing is not None:
            evidence = landing.evidence
            status = evidence.get("landing_status")
            x_land = evidence.get("x_land_m")
            y_land = evidence.get("ground_y_m")
            contact_x = evidence.get("first_contact_x_m")
            contact_y = evidence.get("first_contact_y_m")

            if status == "low_confidence":
                if contact_x is not None and contact_y is not None:
                    return float(contact_x), float(contact_y), "first_contact_low_confidence"
                return None, None, "low_confidence_landing"

            if x_land is not None and y_land is not None and status in (
                    "calibrated", "observed_settled"):
                return float(x_land), float(y_land), status

            if status == "no_positive_landing_root" and contact_x is not None:
                return float(contact_x), float(contact_y), "first_contact_observed"

            if status == "airborne_unconfirmed":
                return None, None, status

        # 拟合样本不足等情况下，显式地面或稳定滚动尾段仍可用于识别首次触地；
        # 不要把触地后的反弹/滚动末帧当作落点。
        ground_y, _ = self._resolved_ground_y(ball)
        if ground_y is not None:
            contact = self._contact_point(
                ball, self._first_contact_index(ball, ground_y))
            if contact is not None:
                return contact["x"], contact["y"], "first_contact_observed"
            return None, None, "ground_available_without_first_contact"

        if ball.x and ball.y and isfinite(float(ball.x[-1])) and isfinite(float(ball.y[-1])):
            return float(ball.x[-1]), float(ball.y[-1]), "last_observed_frame"
        return None, None, "missing_landing"


# --------------------------------------------------------------------------- #
# 内置引擎④ 网球（新增运动 = 一个插件子类，视觉代码零改动）
# --------------------------------------------------------------------------- #
@register_engine
class TennisRuleEngine(RuleEngine):
    """网球：界内 / 界外（IN / OUT）。

    把球的落点坐标与场地边界做一次几何包含判定即可——这正是「同一套轨迹 + 换场地参数
    就能化身该项目 AI 鹰眼」的最小证明：本引擎**不碰任何视觉追踪代码**，只读落点。
    **只预警、不判罚**：压线球需鹰眼 / 裁判最终确认。
    """

    MODE = "tennis"
    TITLE = "网球"

    def declare_params(self) -> list[RuleParam]:
        # 标准单打场地 23.77 × 8.23 m（双打 10.97 m）；以场地左下角为原点
        return [RuleParam("court_x0", float, 0.0, "场地 x 下界（米）"),
                RuleParam("court_x1", float, 23.77, "场地 x 上界（米）"),
                RuleParam("court_y0", float, 0.0, "场地 y 下界（米）"),
                RuleParam("court_y1", float, 8.23, "场地 y 上界（米，单打）")]

    def evaluate(self, facts: KinematicsFacts) -> list[Verdict]:
        balls = [tr for tr in facts.tracks if "ball" in tr.subject.lower()] or facts.tracks
        if not balls or not balls[0].x:
            return [Verdict(code="in_out_unavailable", level="info", subject="球",
                            message="没有球的落点坐标，无法判定界内外。",
                            evidence={"reason": "no_landing"})]
        tr = balls[0]
        lx, ly = float(tr.x[-1]), float(tr.y[-1])
        x0, x1 = float(self.params["court_x0"]), float(self.params["court_x1"])
        y0, y1 = float(self.params["court_y0"]), float(self.params["court_y1"])
        if x0 <= lx <= x1 and y0 <= ly <= y1:
            return [Verdict(code="in_out", level="info", subject=tr.subject,
                            message=f"界内（IN）：落点 ({lx:.2f}, {ly:.2f}) 在场地边界内。",
                            evidence={"x": lx, "y": ly, "in": True, "court": [x0, x1, y0, y1]})]
        dx = max(x0 - lx, lx - x1, 0.0)
        dy = max(y0 - ly, ly - y1, 0.0)
        margin = (dx * dx + dy * dy) ** 0.5
        return [Verdict(code="in_out", level="warning", subject=tr.subject,
                        message=(f"出界（OUT）：落点 ({lx:.2f}, {ly:.2f}) 超出边界 {margin:.2f} m。"
                                 "需鹰眼 / 裁判最终确认。"),
                        evidence={"x": lx, "y": ly, "in": False,
                                  "out_by_m": round(margin, 3), "court": [x0, x1, y0, y1]})]


# --------------------------------------------------------------------------- #
# 低代码插件⑤⑥ 篮球 / 羽毛球（直接复用通用球类的运动学实现，零新增算法）
# --------------------------------------------------------------------------- #
@register_engine
class BasketballRuleEngine(GenericBallRuleEngine):
    """篮球：投篮抛物线 / 落点 / 峰值球速（继承 generic）+ 进球 / 出界（本类叠加）。

    **低代码扩展示范**：物理判定全部继承 GenericBallRuleEngine——抛物线就是抛物线。
    本类只叠加篮球特有的场地判定（进球区 / 场地边界），零新增物理算法。
    """
    MODE = "basketball"
    TITLE = "篮球"

    def declare_params(self) -> list[RuleParam]:
        return super().declare_params() + [
            RuleParam("court_x1", float, 28.0, "场地长（米）"),
            RuleParam("court_y1", float, 15.0, "场地宽（米）"),
            RuleParam("hoop_x", float, None, "篮筐中心 x（米）"),
            RuleParam("hoop_y", float, None, "篮筐中心 y（米）"),
            RuleParam("hoop_r", float, 0.225, "篮筐半径（米）")]

    def evaluate(self, facts: KinematicsFacts) -> list[Verdict]:
        out = super().evaluate(facts)   # 抛物线 / 落点 / 峰值球速
        ball = next((tr for tr in facts.tracks if "ball" in tr.subject.lower()), None)
        if ball is None or not ball.x:
            return out
        # 进球：球轨迹穿过篮筐区域（2D 俯视不含高度，压筐/擦筐需复核）
        hx, hy = self.params.get("hoop_x"), self.params.get("hoop_y")
        if hx is not None and hy is not None:
            hr = float(self.params["hoop_r"])
            scored = any((float(x) - hx) ** 2 + (float(y) - hy) ** 2 <= hr * hr
                         for x, y in zip(ball.x, ball.y))
            out.append(Verdict(code="goal",
                               level="alert" if scored else "info", subject="球",
                               message=("进球！球穿过篮筐区域。" if scored else "未进球（球未穿过篮筐区域）。")
                               + "（2D 俯视不含高度，压筐争议需裁判复核）",
                               evidence={"hoop": [hx, hy, hr], "scored": scored}))
        # 出界：优先使用已标定/已确认的落点；空中截断且无法确认落点时不拿末帧判界。
        court = (0.0, float(self.params["court_x1"]), 0.0, float(self.params["court_y1"]))
        bx, by, landing_source = self._landing_boundary_point(ball, out)
        if bx is None or by is None:
            out.append(Verdict(code="in_out_unavailable", level="warning", subject="球",
                               message="球尚未形成可靠落点或落点可信度不足；无法判定界内外。",
                               evidence={"reason": landing_source, "x": None, "y": None}))
            return out
        inside, margin = court_in_out(bx, by, court)
        point_label = "首次触地位置" if landing_source.startswith("first_contact") else "落点"
        out.append(Verdict(code="out_of_bounds",
                           level="warning" if not inside else "info", subject="球",
                           message=(f"出界：{point_label} ({bx:.2f}, {by:.2f}) 超出场地 {margin:.2f} m。"
                                    if not inside else
                                    f"球在界内（{point_label} {bx:.2f}, {by:.2f}）。"),
                           evidence={"x": bx, "y": by, "out_by_m": round(margin, 3),
                                     "landing_source": landing_source}))
        return out


@register_engine
class BadmintonRuleEngine(GenericBallRuleEngine):
    """羽毛球：极限球速 / 落点预测（继承 generic）+ 界内外（本类叠加）。

    同篮球，物理判定继承 generic；本类只叠加羽毛球场地的界内 / 界外判定。
    """
    MODE = "badminton"
    TITLE = "羽毛球"

    def declare_params(self) -> list[RuleParam]:
        return super().declare_params() + [
            RuleParam("court_x1", float, 13.4, "场地长（米）"),
            RuleParam("court_y1", float, 5.18, "场地宽（米，单打）")]

    def evaluate(self, facts: KinematicsFacts) -> list[Verdict]:
        out = super().evaluate(facts)   # 极限球速 / 落点预测
        ball = next((tr for tr in facts.tracks if "ball" in tr.subject.lower()), None)
        if ball is None or not ball.x:
            return out
        court = (0.0, float(self.params["court_x1"]), 0.0, float(self.params["court_y1"]))
        bx, by, landing_source = self._landing_boundary_point(ball, out)
        if bx is None or by is None:
            out.append(Verdict(code="in_out_unavailable", level="warning", subject="球",
                               message="球尚未形成可靠落点或落点可信度不足；无法判定界内外。",
                               evidence={"reason": landing_source, "x": None, "y": None,
                                         "in": None}))
            return out
        inside, margin = court_in_out(bx, by, court)
        point_label = "首次触地位置" if landing_source.startswith("first_contact") else "落点"
        out.append(Verdict(code="in_out",
                           level="warning" if not inside else "info", subject="球",
                           message=(f"界外（OUT）：{point_label} ({bx:.2f}, {by:.2f}) 超出边界 {margin:.2f} m。需鹰眼复核。"
                                    if not inside else
                                    f"界内（IN）：{point_label} ({bx:.2f}, {by:.2f}) 在场地边界内。"),
                           evidence={"x": bx, "y": by, "in": inside,
                                     "out_by_m": round(margin, 3),
                                     "landing_source": landing_source}))
        return out


# --------------------------------------------------------------------------- #
# 自检：注册表可用 + 新抽象对既有田径判定的行为一致性
# --------------------------------------------------------------------------- #
def _self_check() -> int:
    fails: list[str] = []

    if available_modes() != ["badminton", "basketball", "football", "generic", "tennis", "track"]:
        fails.append(f"模式表异常：{available_modes()}")

    facts = KinematicsFacts(
        tracks=[Track("A05", t=[0.0, 1.0, 2.0], x=[0.0, 6.0, 12.0], y=[0.0, 0.0, 0.0],
                      speed=[6.0, 6.1, 6.0], lateral=[0.2, -4.90, 0.1]),
                Track("A01", t=[0.0, 1.0, 2.0], x=[0.0, 6.2, 12.4], y=[0.0, 0.0, 0.0],
                      speed=[6.2, 6.2, 6.2], lateral=[0.1, 0.3, -0.2])],
        meta={"fps": 30, "mpp": 0.3})

    eng = get_engine("track", inner_limit_m=4.12)
    vs = eng.evaluate(facts)
    a05 = [v for v in vs if v.subject == "A05"][0]
    a01 = [v for v in vs if v.subject == "A01"][0]
    if a05.level != "warning" or a05.evidence.get("violating_samples") != 1:
        fails.append(f"越界判定异常：{a05.level} / {a05.evidence}")
    if abs(a05.evidence.get("max_inward_m", 0) - 4.90) > 1e-9:
        fails.append(f"越界深度异常：{a05.evidence}")
    if a01.level != "info" or a01.evidence.get("violating_samples") != 0:
        fails.append(f"合规选手被误判：{a01.level} / {a01.evidence}")
    if any(v.authority != "advisory" for v in vs):
        fails.append("判定 authority 必须恒为 advisory")

    if get_engine("track").evaluate(facts)[0].evidence.get("reason") != "no_threshold":
        fails.append("未给阈值时应输出「未判定」")
    if get_engine("track", inner_limit_m=4.12).evaluate(KinematicsFacts())[0].code != "track_unavailable":
        fails.append("无事实输入时应输出「未判定」")

    # football 已实现：动态越位线 + 越位判定
    ff = KinematicsFacts(tracks=[
        Track("att:A1", x=[93.0]), Track("att:A2", x=[87.0]),
        Track("def:D1", x=[103.0]), Track("def:D2", x=[90.0]), Track("def:D3", x=[88.0])])
    fv = get_engine("football").evaluate(ff)
    foff = [v for v in fv if v.code == "offside" and v.level == "warning"]
    if len(foff) != 1 or foff[0].subject != "att:A1":
        fails.append(f"football 越位判定异常：{[(v.subject, v.level) for v in fv if v.code == 'offside']}")
    fline = [v for v in fv if v.code == "offside_line"]
    if not fline or abs(fline[0].evidence["offside_line_x"] - 90.0) > 1e-9:
        fails.append(f"football 越位线异常：{[v.evidence for v in fline]}")
    if any(v.authority != "advisory" for v in fv):
        fails.append("football 判定 authority 必须恒为 advisory")
    # 向右攻与向左攻互为镜像；越位线、预警和超出距离须使用同一条线。
    for direction in (1, -1):
        def pos(x: float) -> float:
            return x if direction == 1 else 105.0 - x

        players = [Track("att:A", x=[pos(95)]), Track("def:D1", x=[pos(100)]),
                   Track("def:D2", x=[pos(90)])]
        football = get_engine("football", attack_direction=direction, half_x=52.5)
        for bx, line, margin in [(97, 97, None), (95, 95, None), (92, 92, 3), (80, 90, 5)]:
            ball = Track("ball", x=[pos(70), pos(bx)])  # 只有 x 也能判断越位位置
            checks = football.evaluate(KinematicsFacts(tracks=players + [ball]))
            if [(v.code, v.level) for v in checks] != [
                    ("offside_line", "info"), ("offside", "warning" if margin else "info")]:
                fails.append(f"football 进攻方向 {direction}、球 x={pos(bx)} 时预警异常：{checks}")
            elif (any(v.evidence["offside_line_x"] != pos(line) for v in checks)
                  or checks[1].evidence.get("margin_m") != margin):
                fails.append(f"football 越位线或超出距离异常：{checks}")

    # 反向进攻时使用 x=0 球门线；只有相邻帧真正跨越门线且插值位置在门柱间才判进球。
    for goal_x in (0.0, 105.0):
        reverse_ball = Track("ball", t=[0.0, 1.0], x=[1.0, -1.0], y=[34.0, 34.0])
        reverse = get_engine("football", attack_direction=-1, goal_x=goal_x).evaluate(
            KinematicsFacts(tracks=[reverse_ball]))
        goal_v = next((v for v in reverse if v.code == "goal"), None)
        if goal_v is None or goal_v.evidence["goal_x"] != 0.0:
            fails.append(f"football 反向跨线进球异常（goal_x={goal_x}）：{reverse}")
        elif goal_v.evidence["attack_direction"] != -1.0:
            fails.append(f"football 反向进球方向证据异常：{goal_v.evidence}")

    already_beyond = KinematicsFacts(tracks=[Track("ball", x=[-1.0], y=[34.0])])
    beyond_results = get_engine("football", attack_direction=-1).evaluate(already_beyond)
    if any(v.code == "goal" for v in beyond_results):
        fails.append(f"football 缺少跨线相邻帧时不得判进球：{beyond_results}")
    if not any(v.code == "out_of_bounds" and v.level == "warning" for v in beyond_results):
        fails.append(f"football 反向单点越线仍应给出界外判定：{beyond_results}")

    outside_posts = KinematicsFacts(tracks=[
        Track("ball", t=[0.0, 1.0], x=[1.0, -1.0], y=[20.0, 40.0])])
    outside_results = get_engine("football", attack_direction=-1).evaluate(outside_posts)
    if any(v.code == "goal" for v in outside_results):
        fails.append(f"football 跨线但插值位置在门柱外时不得判进球：{outside_results}")

    # 不将不同帧的球和球员拼成一次传球，球轨迹仍可独立触发进球提示。
    stale = [Track("att:A", t=[1], x=[95]), Track("def:D1", t=[1], x=[100]),
             Track("def:D2", t=[1], x=[90]),
             Track("ball", t=[1, 2], x=[104, 106], y=[34, 34])]
    if [v.code for v in get_engine("football").evaluate(KinematicsFacts(stale))] != [
            "offside_unavailable", "goal"]:
        fails.append("football 跨帧数据不得用于越位比较，也不能丢弃进球提示")
    single_def = KinematicsFacts([Track("att:A", x=[98]), Track("def:D1", x=[100]),
                                  Track("ball", x=[97])])
    if get_engine("football").evaluate(single_def)[0].code != "offside_unavailable":
        fails.append("football 不能用唯一防守队员代替倒数第二名")
    manual = get_engine("football", half_x=52.5, offside_line_x=99).evaluate(single_def)
    if manual[0].evidence.get("offside_line_x") != 99 or manual[1].level != "info":
        fails.append("football 手动指定的最终越位线应优先")

    # tennis 已实现：界内 / 界外
    tin = get_engine("tennis").evaluate(KinematicsFacts(tracks=[Track("ball", x=[12.0], y=[4.0])]))
    tout = get_engine("tennis").evaluate(KinematicsFacts(tracks=[Track("ball", x=[12.0], y=[9.5])]))
    if not any(v.code == "in_out" and v.evidence.get("in") for v in tin):
        fails.append("tennis 界内判定异常")
    if not any(v.code == "in_out" and v.evidence.get("in") is False for v in tout):
        fails.append("tennis 界外判定异常")
    # 低代码插件：basketball / badminton 直接复用 generic 的抛物线与落点
    bt = [i * 0.1 for i in range(16)]
    bx = [2.0 + 4.0 * x for x in bt]
    by = [2.0 + 8.0 * x + 0.5 * (-9.81) * x * x for x in bt]
    for mode in ("basketball", "badminton"):
        bv = get_engine(mode, ground_y=0.0).evaluate(
            KinematicsFacts(tracks=[Track("ball", t=bt, x=bx, y=by)]))
        if not any(v.code == "landing" for v in bv):
            fails.append(f"{mode}（低代码插件）未复用 generic 的落点判定")
        if any(v.authority != "advisory" for v in bv):
            fails.append(f"{mode} 判定 authority 必须恒为 advisory")

    # 足球出界 / 进球；篮球进球 / 出界；羽毛球界内外
    # 进球：球越过球门线（105）且在门柱之间（30.34~37.66）
    fgoal = get_engine("football").evaluate(KinematicsFacts(tracks=[
        Track("att:A1", x=[93.0]), Track("def:D1", x=[103.0]), Track("def:D2", x=[90.0]), Track("def:D3", x=[88.0]),
        Track("ball", x=[100.0, 106.0], y=[34.0, 34.0])]))
    if not any(v.code == "goal" and v.level == "alert" for v in fgoal):
        fails.append("football 进球判定异常")
    # 出界：球出场地（y=75 > 68 界外）
    fout = get_engine("football").evaluate(KinematicsFacts(tracks=[
        Track("att:A1", x=[93.0]), Track("def:D1", x=[103.0]), Track("def:D2", x=[90.0]), Track("def:D3", x=[88.0]),
        Track("ball", x=[50.0], y=[75.0])]))
    if not any(v.code == "out_of_bounds" and v.level == "warning" for v in fout):
        fails.append("football 出界判定异常")
    # 越位缺少球员数据时，球的进球 / 界内外判定仍独立进行。
    for players, ball, expected in [
        ([], Track("ball", x=[104, 106], y=[34, 34]), ("goal", "alert")),
        ([Track("att:A1", x=[93])], Track("ball", x=[50], y=[75]), ("out_of_bounds", "warning")),
        ([Track("def:D1", x=[90])], Track("ball", x=[50], y=[30]), ("out_of_bounds", "info")),
        ([Track("att:A1"), Track("def:D1", x=[90])],
         Track("ball", x=[104, 106], y=[34, 34]), ("goal", "alert")),
    ]:
        results = get_engine("football").evaluate(KinematicsFacts(tracks=players + [ball]))
        if [(v.code, v.level) for v in results] != [("offside_unavailable", "info"), expected]:
            fails.append(f"football 缺少球员轨迹时应保留 {expected}：{results}")
        if any(v.authority != "advisory" for v in results):
            fails.append("football 仅有球轨迹时仍须只给出辅助判定")
    for ball in (Track("ball"), Track("ball", x=[106]), Track("ball", x=[106, 106], y=[34])):
        results = get_engine("football").evaluate(KinematicsFacts(tracks=[ball]))
        if [v.code for v in results] != ["offside_unavailable"]:
            fails.append("football 球的 x/y 样本不完整时不得推断进球或界内外")
    # 篮球进球：球轨迹穿过篮筐中心（25.0, 7.5）
    bgoal = get_engine("basketball", hoop_x=25.0, hoop_y=7.5).evaluate(KinematicsFacts(tracks=[
        Track("ball", t=[0.0, 1.0, 2.0], x=[20.0, 25.0, 26.0], y=[7.0, 7.5, 8.0])]))
    if not any(v.code == "goal" and v.level == "alert" for v in bgoal):
        fails.append("basketball 进球判定异常")
    # 篮球出界：球出场地
    bout = get_engine("basketball", hoop_x=25.0, hoop_y=7.5).evaluate(KinematicsFacts(tracks=[
        Track("ball", t=[0.0], x=[30.0], y=[16.0])]))   # (30,16) 超出 28x15 → 出界
    if not any(v.code == "out_of_bounds" and v.level == "warning" for v in bout):
        fails.append("basketball 出界判定异常")
    # 羽毛球界内外：落点 (14,6) 超出 13.4x5.18 → 界外
    badout = get_engine("badminton").evaluate(KinematicsFacts(tracks=[
        Track("ball", x=[13.0, 14.0], y=[3.0, 6.0])]))
    if not any(v.code == "in_out" and v.evidence.get("in") is False for v in badout):
        fails.append("badminton 界外判定异常")
    # generic 已实现：应给出球速与落点判定
    gvx, gvy0, gg, gy0 = 4.0, 8.0, -9.81, 2.0
    gt = [i * 0.1 for i in range(16)]
    gx = [2.0 + gvx * x for x in gt]
    gy = [gy0 + gvy0 * x + 0.5 * gg * x * x for x in gt]
    gv = get_engine("generic", ground_y=0.0).evaluate(
        KinematicsFacts(tracks=[Track("ball", t=gt, x=gx, y=gy)]))
    land_v = [v for v in gv if v.code == "landing"]
    spd_v = [v for v in gv if v.code == "ball_speed"]
    if not land_v or not (7.0 < land_v[0].evidence["x_land_m"] < 10.0):
        fails.append(f"generic 落点判定异常：{[v.evidence for v in land_v]}")
    if land_v and land_v[0].evidence.get("landing_status") != "calibrated":
        fails.append(f"generic 已标定地面状态异常：{land_v[0].evidence}")
    if not spd_v or not (8.0 < spd_v[0].evidence["peak_speed_mps"] < 12.0):
        fails.append(f"generic 球速判定异常：{[v.evidence for v in spd_v]}")
    if any(v.authority != "advisory" for v in gv):
        fails.append("generic 判定 authority 必须恒为 advisory")

    # 空中截断且未标定地面时，不能把末帧高度/位置当成落点或界内证据。
    trunc_t = [i / 60.0 for i in range(61)]
    trunc_x = [5.0 + 8.0 * t for t in trunc_t]
    trunc_y = [2.0 + 4.0 * t - 4.905 * t * t for t in trunc_t]
    trunc_facts = KinematicsFacts(tracks=[Track("ball", t=trunc_t, x=trunc_x, y=trunc_y)])
    airborne = get_engine("badminton").evaluate(trunc_facts)
    airborne_land = next((v for v in airborne if v.code == "landing"), None)
    if (airborne_land is None or airborne_land.level != "warning"
            or airborne_land.evidence.get("landing_status") != "airborne_unconfirmed"
            or airborne_land.evidence.get("x_land_m") is not None):
        fails.append(f"badminton 空中未确认落点异常：{airborne}")
    if any(v.code == "in_out" for v in airborne):
        fails.append(f"badminton 不得依据空中末帧给出界内/界外结论：{airborne}")
    if not any(v.code == "in_out_unavailable" and v.level == "warning" for v in airborne):
        fails.append(f"badminton 未落地时应降级为无法判定：{airborne}")

    calibrated_out = get_engine("badminton", ground_y=0.0).evaluate(trunc_facts)
    out_v = next((v for v in calibrated_out if v.code == "in_out"), None)
    if (out_v is None or out_v.level != "warning"
            or out_v.evidence.get("in") is not False
            or not (14.2 < out_v.evidence["x"] < 14.4)
            or out_v.evidence.get("landing_source") != "calibrated"):
        fails.append(f"badminton 标定地面后的预测界外判定异常：{calibrated_out}")

    settled_ground, settled_source = get_engine("badminton")._resolved_ground_y(
        Track("ball", y=[2.0, 4.0, 1.0, 0.0, 0.0]))
    if settled_ground != 0.0 or settled_source != "observed_settled":
        fails.append(f"已落地静止轨迹应推断地面：{settled_ground}, {settled_source}")

    # R2-01：首次触地后的滚动/反弹帧只能推断地面，不能污染抛物线拟合；
    # 即使滚动后末帧已经越过羽毛球线，界内结论仍应基于首次触地位置。
    roll_fps = 30.0
    roll_t_land = (4.0 + (4.0 ** 2 + 2 * 9.81 * 2.0) ** 0.5) / 9.81
    # 8 个贴地帧足以让旧的全帧二次拟合把预测落点推过 13.4 m 边界。
    roll_count = int((roll_t_land + 8.0 / roll_fps) * roll_fps) + 1
    roll_t = [i / roll_fps for i in range(roll_count)]
    roll_x = [5.0 + 6.864 * t for t in roll_t]
    roll_y = [max(0.0, 2.0 + 4.0 * t - 4.905 * t * t) for t in roll_t]
    if roll_x[-1] <= 13.4:
        fails.append(f"R2 滚动末帧应已越过羽毛球线：x={roll_x[-1]}")
    for ground_kwargs, expected_source in (
            ({}, "observed_settled"), ({"ground_y": 0.0}, "calibrated")):
        roll_results = get_engine("badminton", **ground_kwargs).evaluate(
            KinematicsFacts(tracks=[Track("ball", t=roll_t, x=roll_x, y=roll_y)]))
        roll_land = next((v for v in roll_results if v.code == "landing"), None)
        roll_out = next((v for v in roll_results if v.code == "in_out"), None)
        if (roll_land is None or roll_land.level != "info"
                or roll_land.evidence.get("landing_status") != expected_source
                or not (12.85 < roll_land.evidence.get("x_land_m", 0.0) < 13.15)
                or roll_land.evidence.get("first_contact_frame") != 35):
            fails.append(f"R2 滚动尾段拟合异常：{roll_land and roll_land.evidence}")
        if (roll_out is None or roll_out.level != "info"
                or roll_out.evidence.get("in") is not True
                or not (12.85 < roll_out.evidence.get("x", 0.0) < 13.15)
                or roll_out.evidence.get("landing_source") != expected_source):
            fails.append(f"R2 首次触地界内判定异常：{roll_out and roll_out.evidence}")

    contact_index = 35
    bounce_t = roll_t + [(roll_count + i) / roll_fps for i in range(1, 5)]
    bounce_x = roll_x + [5.0 + 6.864 * t for t in bounce_t[len(roll_x):]]
    bounce_y = roll_y + [0.0] * 4
    for offset, value in enumerate([0.0, 1.1, 0.25, 0.0]):
        bounce_y[contact_index + offset] = value
    bounce_results = get_engine("badminton").evaluate(
        KinematicsFacts(tracks=[Track("ball", t=bounce_t, x=bounce_x, y=bounce_y)]))
    bounce_land = next((v for v in bounce_results if v.code == "landing"), None)
    bounce_out = next((v for v in bounce_results if v.code == "in_out"), None)
    if (bounce_land is None
            or not (12.85 < bounce_land.evidence.get("x_land_m", 0.0) < 13.15)
            or bounce_land.evidence.get("first_contact_frame") != contact_index):
        fails.append(f"R2 反弹尾段拟合异常：{bounce_land and bounce_land.evidence}")
    if (bounce_out is None or bounce_out.evidence.get("in") is not True
            or bounce_out.evidence.get("landing_source") != "observed_settled"):
        fails.append(f"R2 反弹后首次触地界内判定异常：{bounce_out and bounce_out.evidence}")

    # 飞行段本身拟合可信度不足时，不把偏差预测当成确定性界外结论。
    low_conf_t = [i * 0.1 for i in range(6)]
    low_conf_x = [5.0 + 6.864 * t for t in low_conf_t]
    low_conf_y = [2.0, 4.0, 1.0, 4.0, 1.0, 0.0]
    low_results = get_engine("badminton", ground_y=0.0).evaluate(
        KinematicsFacts(tracks=[Track("ball", t=low_conf_t, x=low_conf_x, y=low_conf_y)]))
    low_land = next((v for v in low_results if v.code == "landing"), None)
    low_out = next((v for v in low_results if v.code == "in_out"), None)
    if (low_land is None or low_land.evidence.get("landing_status") != "low_confidence"
            or not low_land.evidence.get("confidence_reasons")):
        fails.append(f"R2 低置信落点状态异常：{low_land and low_land.evidence}")
    if (low_out is None or low_out.evidence.get("landing_source")
            != "first_contact_low_confidence"
            or abs(low_out.evidence.get("x", 0.0) - low_conf_x[-1]) > 1e-9):
        fails.append(f"R2 低置信时应回退首次触地位置：{low_out and low_out.evidence}")

    # R3-01：即使没有识别到首触地样本，低 R² 也必须触发低置信降级，不能给出确定性 OUT。
    noisy_t = [i * 0.1 for i in range(8)]
    noisy_x = [5.0 + 8.5 * t for t in noisy_t]
    noisy_y = [2.0, 1.85, 1.95, 1.55, 1.72, 1.25, 1.38, 0.95]
    noisy_results = get_engine("badminton", ground_y=0.0).evaluate(
        KinematicsFacts(tracks=[Track("ball", t=noisy_t, x=noisy_x, y=noisy_y)]))
    noisy_land = next((v for v in noisy_results if v.code == "landing"), None)
    noisy_unavailable = next(
        (v for v in noisy_results if v.code == "in_out_unavailable"), None)
    if (noisy_land is None
            or noisy_land.evidence.get("landing_status") != "low_confidence"
            or not any(reason.startswith("flight_r2_")
                       for reason in noisy_land.evidence.get("confidence_reasons", []))
            or any(v.code == "in_out" for v in noisy_results)
            or noisy_unavailable is None):
        fails.append(f"R3 无首触地证据的低 R² 轨迹应降级：{noisy_results}")

    # R3-01：少于 5 个采样点且触地后立即反弹时，显式地面仍应支持回溯首触地。
    short_t = [0.0, 0.1, 0.2, 0.3]
    short_x = [12.9, 13.0, 13.5, 14.0]
    short_y = [0.2, 0.0, 0.25, 0.45]
    short_results = get_engine("badminton", ground_y=0.0).evaluate(
        KinematicsFacts(tracks=[Track("ball", t=short_t, x=short_x, y=short_y)]))
    short_out = next((v for v in short_results if v.code == "in_out"), None)
    if (short_out is None or short_out.evidence.get("in") is not True
            or abs(short_out.evidence.get("x", 0.0) - short_x[1]) > 1e-9
            or short_out.evidence.get("landing_source") != "first_contact_observed"):
        fails.append(f"R3 短轨迹立即反弹时应使用首次触地位置：{short_out and short_out.evidence}")

    if fails:
        print("规则引擎自检失败：")
        for f in fails:
            print("  -", f)
        return 1
    print(f"规则引擎自检通过；已注册模式：{', '.join(available_modes())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_self_check())
