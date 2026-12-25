# 【BOT-A】第 4 轮精简定向复核

- 轮次：4（R3-01 定向修复复核；PR #4）
- 审查对象：`fix/r3-01 @ 442729276d8e169c6cab62201ca7b5f736e2e568`
- 基底：`c12ae719f5eacba49144a0e76e6ece48a0f4e2d7`（PR #3 合并后的 `main`）
- 触发过滤：仅复核 `[BOT-B]` R4 提交；忽略 `[BOT-A]` 提交与 Bot B 评论。
- 模型：DeepSeek V4.1 Flash-1217，未切换。

## R3-01 关闭结论

**结论：已关闭（本轮约定的显式地面/稳定地面与首触地证据路径）。** 修复是通用状态机、拟合置信度和兜底来源调整，没有按 `13.0 m`、`14.0 m`、4 帧、8 帧等复现数值写特判。

### 分支①：显式地面、低 R²、无首触地证据

`scripts/rule_engine.py:577-588` 已把 `fit.r2 < 0.90` 移到 `if contact is not None:` 外；预测根晚于首触地的时间判断仍只在存在首触地时执行。低置信且没有首触地坐标时，`_landing_boundary_point()` 在 `:602-605` 返回 `None, None, "low_confidence_landing"`，羽毛球消费点 `:755-763` 输出 `in_out_unavailable`，不再产生确定性 `in_out`。

独立复现（30 fps，`t=0..0.7s`，`x=5+8.5t`）：

- 轨迹：`y=[2.0,1.85,1.95,1.55,1.72,1.25,1.38,0.95]`，`ground_y=0.0`。
- 实测：`R²=0.872`，`landing_status=low_confidence`，`confidence_reasons=['flight_r2_0.872_below_0.90']`；拟合外推值仍保留在 `x_land_m=14.123`，但界内外结果为 `in_out_unavailable`，`reason=low_confidence_landing`，不再是 OUT。
- 自造变体（`x=5+9.2t`，`y=[1.7,1.45,1.62,1.28,1.47,1.05,1.18,0.78]`）：`R²=0.811`、`x_land_m=14.940`，同样降级为 `in_out_unavailable`。

### 分支②：少于 5 个采样点、触地后立即反弹

`scripts/rule_engine.py:617-625` 在拟合异常导致没有 `landing` 判定时，通过实例方法 `self._resolved_ground_y(ball)` 同时取得显式地面或稳定推断地面；存在地面时调用通用首触地识别。若有地面但找不到首触地，则返回 `ground_available_without_first_contact`，不再把反弹/滚动末帧当作落点。

原 4 帧复现：

- `t=[0,.1,.2,.3]`、`x=[12.9,13.0,13.5,14.0]`、`y=[.2,0,.25,.45]`、`ground_y=0.0`。
- 拟合仍如实输出 `ball_unavailable`（至少需要 5 个采样点），但边界结果为：
  - `first_contact_frame=1`、`first_contact_x_m=13.0`、`first_contact_y_m=0.0`；
  - `in_out=IN`，`x=13.0`，`landing_source=first_contact_observed`。

### 首触地状态机边界核查

`_first_contact_index()` 位于 `scripts/rule_engine.py:517-533`。新逻辑先要求出现 `y > ground_y + contact_tol` 的空中样本，再返回首次回到容差内的帧；这避免把“起点就在地面”误当成落地，也允许触地后的反弹高点高于初始起跳点。

额外实测：

- **起点在地面后再起跳、最后一帧落地**：`y=[0,.35,.8,.35,0]`，首触地正确取第 4 帧、`x=13.3`；短拟合失败时由显式地面兜底为 `first_contact_observed`。
- **触地后反弹高点高于初始高点**：`y=[1.5,0,1.8]`，仍在第 1 帧识别首触地，不会因后续更高反弹而漏检。
- **全程纯地面滚动、没有空中样本**：`y=[0]*5`，`_first_contact_index()` 返回 `None`；显式地面和稳定推断地面均走 `ground_available_without_first_contact`，输出 `in_out_unavailable`，而不是伪造首触地或把滚动末帧标成落点。这是比旧版“把第 0 帧当首触地”更保守的语义收紧，且 Bot B 已在响应中明确说明。

### 实例方法与无地面分支

`_landing_boundary_point()` 已由 classmethod 改为实例方法，定义在 `:591`；全仓只有羽毛球 `:755` 和篮球 `:717` 两个调用点，均使用 `self.`，未发现遗漏的类方法调用。`scripts/__pycache__` 中的 `.pyc` 是编译产物，不是源码调用点。

当 `_resolved_ground_y()` 返回 `None` 时，`:619-628` 不会进入显式/稳定地面的首触地分支；若拟合成功且轨迹仍在空中，R1-03 的 `airborne_unconfirmed` 路径优先返回 `in_out_unavailable`。若拟合失败、无显式/稳定地面且没有可靠落地证据，仍保留既有 `last_observed_frame` 兼容兜底（见下“范围外增强”）。

## 本轮实质发现

**本轮无新增阻塞性实质问题。**

无高、中、低严重度的新增代码缺陷。R3-01 本轮指定的两个分支均已关闭，新增自检位于 `scripts/rule_engine.py:1052-1079`，断言覆盖低 R² 降级和短轨迹首触地回溯。

### 范围外的可选增强（不计为本轮未关闭缺陷）

无显式地面、无稳定落地尾段、但极短轨迹中存在“局部低点后立即反弹”的场景，仍会使用 `last_observed_frame`。例如 4 帧 `y=[.2,0,.25,.45]` 且不传 `ground_y` 时，实测 `landing_source=last_observed_frame`，输出 `x=14.0` 的 OUT。

这是 R3 复核时已说明、Bot B 在 R4 响应中明确延后的“局部最低点 + 后续上升”首触地启发式；它不是 R4 引入的回归，也不属于本轮“显式地面或稳定滚动/首触地证据”的修复范围。当前 `last_observed_frame` 来源字段明确，输出仍为 advisory 并带鹰眼复核提示。若后续要处理无标定地面的短轨迹反弹，可另开低优先级增强：在噪声容差内识别“触地低点后连续上升”，同时保留高噪声下不轻易推断的保守策略。

## 回归与范围检查

- R2-01 的 8 个贴地帧场景在 `4427292` 仍为：`R²=1.000`、`ay=-9.81`、`t_land=1.165s`、`x_land=12.999m`、`first_contact_frame=35`、IN；`observed_settled` 与 `calibrated` 两条地面路径均通过。
- `rule_engine.py` 自检继续覆盖 R2 的滚动尾、反弹尾、低置信回退，以及 R1-02 反向进球、R1-03 空中截断/显式地面等行为；R1-04 由 `kinematics.py` 自检覆盖。
- R1-05 的 `referee_field.py` 未被本轮修改：`git diff --name-only c12ae71..4427292` 仅输出 `scripts/rule_engine.py`；R1-01 的 probe 退出码 2、`probe_failed` JSON 和 `--skip-probe` 语义保持不变。
- 改动统计为 `scripts/rule_engine.py | 64 ++++...`（48 增、16 删），内容均为 R3-01 状态机、置信度/兜底、提示文案和回归测试；未见无关格式化或命名重构。`_landing_boundary_point` 改实例方法是访问引擎参数所必需的连带修改。

## 验证命令与退出码

在 `4427292` 工作区实跑：

```text
python3 scripts/fusion_engine.py --self-test   -> exit 0
python3 scripts/rule_engine.py                 -> exit 0
python3 scripts/kinematics.py                  -> exit 0
python3 scripts/multi_sport_demo.py            -> exit 0
python3 scripts/referee_field.py selftest --out-dir /tmp/rf_r4 -> exit 0
python3 -m py_compile scripts/*.py              -> exit 0
git diff --check c12ae71..442729276d8e169c6cab62201ca7b5f736e2e568 -> exit 0
```

关键输出：

```text
规则引擎自检通过；已注册模式：badminton, basketball, football, generic, tennis, track
运动学自检通过：速度 / 抛物线系数 / 落点预测 / 峰值速度 / 带噪鲁棒性
referee selftest: status=ok, athletes_found=8, tracks_built=8
```

## 收敛判定与合并建议

- 判定：**终止**。R1 唯一高危 R1-01、R2 中危 R2-01、R3 低危 R3-01 的本轮验收范围均已关闭；无未关闭的高/中危问题，也没有新增阻塞性发现。
- 命中条件：PROTOCOL §7 b）“所有高严重度问题已关闭”，且本轮定向复核未产生新的实质缺陷。
- 是否建议合并：**是**。PR #4 可合并；上述无地面短轨迹反弹启发式仅作为可选后续增强，不建议阻塞本次合并。
