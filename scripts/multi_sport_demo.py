# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""全模态判定演示：同一套规则引擎底座，覆盖足球 / 篮球 / 羽毛球 / 网球的判罚。

每个场景都是刻意构造的合成轨迹数据（仅用于验证判定逻辑，不是真实比赛数据）。
运行：uv run _demo/multi_sport_demo.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from rule_engine import KinematicsFacts, Track, get_engine  # noqa: E402

BAR = "═" * 66
MARK = {"info": "ℹ ", "warning": "⚠ ", "alert": "🚨"}


def show(title, mode, facts, **params):
    print()
    print(BAR)
    print(f"  {title}  （--mode {mode}）")
    print(BAR)
    for v in get_engine(mode, **params).evaluate(facts):
        print(f"  {MARK.get(v.level, '·')} [{v.level}] {v.subject} · {v.message}  · authority={v.authority}")


def _parabola(vx, vy0, g, y0, x0, t_end, fps=60.0):
    n = int(round(t_end * fps)) + 1
    tt = [i / fps for i in range(n)]
    xs = [x0 + vx * t for t in tt]
    ys = [y0 + vy0 * t + 0.5 * g * t * t for t in tt]
    return tt, xs, ys


def main():
    # ── 足球：越位 / 出界 / 进球 ────────────────────────────
    players = [Track("att:A1", x=[93.0]), Track("att:A2", x=[87.0]),
               Track("def:D1", x=[103.0]), Track("def:D2", x=[90.0]), Track("def:D3", x=[88.0])]
    show("足球 · 半自动越位", "football", KinematicsFacts(tracks=players))
    show("足球 · 传球出界", "football",
         KinematicsFacts(tracks=players + [Track("ball", x=[50.0], y=[75.0])]))        # y=75 > 68 界外
    show("足球 · 射门进球", "football",
         KinematicsFacts(tracks=players + [Track("ball", x=[100.0, 106.0], y=[34.0, 34.0])]))  # 过线且在门柱间

    # ── 篮球：进球 / 出界（真实抛物线，篮筐落在下落段上） ────
    tt, xs, ys = _parabola(5.0, 6.0, -9.81, 2.0, 10.0, 1.2)
    apex_i = max(range(len(ys)), key=lambda i: ys[i])
    desc = apex_i + int(0.55 * (len(tt) - apex_i))
    hoop = (xs[desc], ys[desc])
    show("篮球 · 投篮进球", "basketball",
         KinematicsFacts(tracks=[Track("ball", t=tt, x=xs, y=ys)]),
         hoop_x=hoop[0], hoop_y=hoop[1], ground_y=0.0)
    tt3, xs3, ys3 = _parabola(20.0, 3.0, -9.81, 2.0, 10.0, 1.013)   # 落点 x≈30.3 > 28 界外
    show("篮球 · 球出界", "basketball",
         KinematicsFacts(tracks=[Track("ball", t=tt3, x=xs3, y=ys3)]),
         hoop_x=hoop[0], hoop_y=hoop[1], ground_y=0.0)

    # ── 羽毛球：界外扣杀 + 落点预判 ──────────────────────────
    tt2, xs2, ys2 = _parabola(8.0, 4.0, -9.81, 2.0, 5.0, 1.164)     # 落点 x≈14.3 > 13.4 界外
    show("羽毛球 · 扣杀界外 + 落点预判", "badminton",
         KinematicsFacts(tracks=[Track("ball", t=tt2, x=xs2, y=ys2)]), ground_y=0.0)

    # ── 网球：界内 / 界外 ────────────────────────────────────
    show("网球 · 界内", "tennis", KinematicsFacts(tracks=[Track("ball", x=[12.0], y=[4.0])]))
    show("网球 · 界外", "tennis", KinematicsFacts(tracks=[Track("ball", x=[12.0], y=[9.5])]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
