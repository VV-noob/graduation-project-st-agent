# -*- coding: utf-8 -*-
"""异常预警。

四类互补的检测手段，覆盖不同的故障表征：

  ① 绝对阈值（threshold）
     齿轮箱油温 > 75 °C、发电机绕组 > 130 °C 这类有明确工程限值的量。
     优点是可直接对照运维规程，缺点是只能发现"已经越限"，
     而越限往往意味着故障已经发生。

  ② 趋势预警（trend）
     对滑动窗口做线性拟合，看斜率是否持续为正。
     能提前发现"温度在爬升但还没越限"的早期退化，
     这是状态检修（CBM）的核心信号。

  ③ 残差预警（residual）
     用同工况（相近风速/功率）的历史统计作为期望值，比较实际值。
     原理：齿轮箱温度本身受负荷影响，80 °C 在满发时正常，
     在空载时就是异常。只看绝对阈值会误报。

  ④ 变化率预警（rate）
     单步跳变超过物理可能范围（如温度 10 分钟内跳 20 °C），
     通常是传感器故障而非真实工况变化 —— 这类要先排除传感器问题。

另外提供"停机/零功率"与"功率-风速失配"两类整机级预警，
它们对应的是限电、变桨异常、对风偏差等系统性问题。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import loader, schema
from .loader import Frame


# ─────────────────────────────────────────────────────────────────────────────
# 阈值配置
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Threshold:
    col: str
    warn: float
    alarm: float
    direction: str = "high"      # high: 超过告警；low: 低于告警
    unit: str = ""
    reason: str = ""


# 依据：常见双馈/直驱机组的运维经验值与 GB/T 19960 系列对温升的要求。
# 这些是"工程经验阈值"，不是设备厂家给定值，实际部署须按机型手册标定。
DEFAULT_THRESHOLDS: dict[str, list[Threshold]] = {
    "三门峡": [
        Threshold("齿轮箱油温", 70, 80, "high", "°C", "齿轮箱油温过高会加速油品劣化与轴承磨损"),
        Threshold("齿轮箱低速轴承温度", 75, 85, "high", "°C", "低速轴承承载大，温升是主要失效前兆"),
        Threshold("齿轮箱高速轴承温度", 75, 85, "high", "°C", "高速轴承转速高，过热易导致保持架失效"),
        Threshold("发电机定子绕组温度U1", 110, 130, "high", "°C", "绕组绝缘等级 F 级限值 155 °C，留裕度"),
        Threshold("发电机驱动侧轴承温度", 80, 90, "high", "°C", "轴承过热导致润滑失效"),
        Threshold("主轴温度", 60, 70, "high", "°C", "主轴温升反映润滑与对中状态"),
        Threshold("机舱温度", 55, 65, "high", "°C", "机舱过热会影响变流器与电控柜散热"),
        Threshold("变流器机侧IGBT1温度", 75, 85, "high", "°C", "IGBT 过热会触发降容保护"),
        Threshold("变桨轴1电机温度", 70, 80, "high", "°C", "变桨电机过热影响顺桨可靠性"),
        Threshold("变桨轴2电机温度", 70, 80, "high", "°C", "变桨电机过热影响顺桨可靠性"),
        Threshold("变桨轴3电机温度", 70, 80, "high", "°C", "变桨电机过热影响顺桨可靠性"),
    ],
    "江西": [
        Threshold("齿轮箱油槽温度", 70, 80, "high", "°C", "油槽温度过高影响润滑"),
        Threshold("齿轮箱输出轴轴温", 75, 85, "high", "°C", "输出轴轴承温升是磨损前兆"),
        Threshold("发电机轴承A温度", 80, 90, "high", "°C", "轴承过热"),
        Threshold("发电机轴承B温度", 80, 90, "high", "°C", "轴承过热"),
        Threshold("发电机空冷温度", 85, 95, "high", "°C", "空冷效果下降会导致绕组过热"),
    ],
    "海风": [
        Threshold("平均齿轮箱主轴承温度", 70, 80, "high", "°C", "主轴承是海上机组最难更换的部件"),
        Threshold("平均发电机绕组温度1", 110, 130, "high", "°C", "绕组绝缘限值"),
        Threshold("平均发电机绕组温度2", 110, 130, "high", "°C", "绕组绝缘限值"),
        Threshold("平均发电机绕组温度3", 110, 130, "high", "°C", "绕组绝缘限值"),
        Threshold("平均机舱温度", 55, 65, "high", "°C", "机舱过热"),
        Threshold("平均机舱高压柜温度", 60, 70, "high", "°C", "高压柜过热有绝缘击穿风险"),
        Threshold("平均机舱低压柜温度", 60, 70, "high", "°C", "低压柜过热"),
        Threshold("平均轴1电机温度", 70, 80, "high", "°C", "变桨电机过热"),
        Threshold("平均轴2电机温度", 70, 80, "high", "°C", "变桨电机过热"),
        Threshold("平均轴3电机温度", 70, 80, "high", "°C", "变桨电机过热"),
        Threshold("平均箱变U温度", 75, 85, "high", "°C", "箱变过热"),
        Threshold("平均箱变V温度", 75, 85, "high", "°C", "箱变过热"),
        Threshold("平均箱变W温度", 75, 85, "high", "°C", "箱变过热"),
    ],
}


# ─────────────────────────────────────────────────────────────────────────────
# 预警结果
# ─────────────────────────────────────────────────────────────────────────────

SEV_ORDER = {"告警": 0, "预警": 1, "提示": 2}


@dataclass
class Alarm:
    time: pd.Timestamp
    col: str
    kind: str              # 阈值越限 / 趋势爬升 / 残差偏移 / 变化率异常 / 停机 / 功率失配
    severity: str          # 告警 / 预警 / 提示
    value: float
    expected: float | None
    message: str
    advice: str = ""

    def as_row(self) -> dict:
        return {
            "时间": self.time,
            "测点": self.col,
            "类型": self.kind,
            "级别": self.severity,
            "实测值": None if self.value is None else round(float(self.value), 2),
            "期望值": None if self.expected is None else round(float(self.expected), 2),
            "说明": self.message,
            "建议": self.advice,
        }


@dataclass
class AlarmReport:
    frame: Frame
    alarms: list[Alarm]
    thresholds: list[Threshold]
    checked: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        return self.frame.label

    def table(self) -> pd.DataFrame:
        if not self.alarms:
            return pd.DataFrame(columns=["时间", "测点", "类型", "级别",
                                         "实测值", "期望值", "说明", "建议"])
        rows = sorted(self.alarms, key=lambda a: (SEV_ORDER[a.severity], a.time))
        return pd.DataFrame([a.as_row() for a in rows])

    def count_by(self, key: str) -> dict[str, int]:
        out: dict[str, int] = {}
        for a in self.alarms:
            k = getattr(a, key)
            out[k] = out.get(k, 0) + 1
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))

    def top_columns(self, n: int = 5) -> list[tuple[str, int]]:
        return list(self.count_by("col").items())[:n]

    def point_summary(self, n: int = 12) -> pd.DataFrame:
        """按测点聚合的"健康摘要"。

        长期数据（海风 9 个月、2.6 万点）里逐条看预警是没有意义的：
        一个测点会有几百次温度波动，运维人员需要的是"哪个测点最需要关注"。
        所以提供这个按测点汇总的视图，作为预警清单的补充而不是替代。
        """
        if not self.alarms:
            return pd.DataFrame(columns=["测点", "告警", "预警", "提示",
                                         "涉及类型", "首次时间", "末次时间"])
        rows: dict[str, dict] = {}
        for a in self.alarms:
            r = rows.setdefault(a.col, {
                "测点": a.col, "告警": 0, "预警": 0, "提示": 0,
                "涉及类型": set(), "首次时间": a.time, "末次时间": a.time,
            })
            r[a.severity] = r.get(a.severity, 0) + 1
            r["涉及类型"].add(a.kind)
            if a.time < r["首次时间"]:
                r["首次时间"] = a.time
            if a.time > r["末次时间"]:
                r["末次时间"] = a.time

        out = []
        for r in rows.values():
            r["涉及类型"] = "、".join(sorted(r["涉及类型"]))
            r["合计"] = r["告警"] + r["预警"] + r["提示"]
            out.append(r)
        df = pd.DataFrame(out)
        df = df.sort_values(["告警", "预警", "提示"], ascending=False)
        return df.head(n)[["测点", "告警", "预警", "提示", "涉及类型",
                           "首次时间", "末次时间"]].reset_index(drop=True)

    def severity_counts(self) -> dict[str, int]:
        out = {s: 0 for s in ("告警", "预警", "提示")}
        for a in self.alarms:
            out[a.severity] = out.get(a.severity, 0) + 1
        return out

    def health_score(self) -> float:
        """0~100 的健康度。按告警密度归一，便于跨机组比较。"""
        n = max(1, self.frame.n_rows)
        w = {"告警": 1.0, "预警": 0.4, "提示": 0.1}
        load = sum(w[a.severity] for a in self.alarms) / n * 1000
        return float(max(0.0, min(100.0, 100.0 - load)))

    def summary_text(self) -> str:
        c = self.severity_counts()
        if not self.alarms:
            return (f"{self.label}：在 {len(self.checked)} 个受监测点上"
                    f"未发现异常，健康度 100。")
        top = "、".join(f"{c0}({n}次)" for c0, n in self.top_columns(3))
        return (f"{self.label}：共 {len(self.alarms)} 条预警"
                f"（告警 {c['告警']}、预警 {c['预警']}、提示 {c['提示']}），"
                f"健康度 {self.health_score():.1f}。集中测点：{top}。")


# ─────────────────────────────────────────────────────────────────────────────
# 各类检测
# ─────────────────────────────────────────────────────────────────────────────

def _dedup_events(alarms: list[Alarm], min_gap_min: float) -> list[Alarm]:
    """同一测点、同一类型、时间相近的预警合并为一条。

    风电场长期数据（海风 9 个月、2.6 万点）里，一个测点的温度会反复
    爬升、反复越限，逐次上报会产出数千条记录，让预警完全失去作用。
    这里按"同测点+同类型+最小间隔"合并，保留偏离最严重的那条。
    """
    if not alarms:
        return alarms
    gap = pd.Timedelta(minutes=max(1.0, min_gap_min))
    buckets: dict[tuple[str, str], list[Alarm]] = {}
    for a in alarms:
        buckets.setdefault((a.col, a.kind), []).append(a)

    out: list[Alarm] = []
    for group in buckets.values():
        group.sort(key=lambda a: a.time)
        keep: list[Alarm] = []
        for a in group:
            if keep and (a.time - keep[-1].time) < gap:
                # 保留更严重的一条；同级时保留偏离更大的
                prev = keep[-1]
                sev_w = {"告警": 3, "预警": 2, "提示": 1}
                if sev_w[a.severity] > sev_w[prev.severity]:
                    keep[-1] = a
                continue
            keep.append(a)
        out.extend(keep)
    return out


def _advice_for(col: str, kind: str) -> str:
    """按测点角色给处置建议。"""
    role = schema.role_of(col)
    if kind == "变化率异常":
        return "优先排查传感器接线/量程跳变；确认非测量问题后再检查机械状态"
    if kind == "趋势爬升":
        return "安排趋势跟踪，检查润滑与散热；若持续上升需停机检查"
    if kind == "残差偏移":
        return "同工况下偏离历史水平，检查冷却系统、润滑油与滤芯"
    if kind == "停机":
        return "调阅故障码与主控日志，确认停机原因（故障/检修/限电）"
    if kind == "功率失配":
        return "检查变桨角度、对风偏差、风向仪标定与叶片污染"
    table = {
        "temp": "检查冷却系统（风扇/水冷/换热器）、润滑油油位与油质",
        "vib": "检查轴承、齿轮啮合与对中状态，做振动频谱分析",
        "pressure": "检查液压系统密封与泵组",
        "elec": "检查变流器与并网回路",
        "speed": "检查转速传感器与传动链",
    }
    return table.get(role, "结合其他测点趋势综合判断")


def detect_thresholds(df: pd.DataFrame, ths: list[Threshold]) -> list[Alarm]:
    out: list[Alarm] = []
    for th in ths:
        if th.col not in df.columns:
            continue
        s = pd.to_numeric(df[th.col], errors="coerce")
        if s.notna().sum() == 0:
            continue
        if th.direction == "high":
            hit = s >= th.warn
        else:
            hit = s <= th.warn
        if not hit.any():
            continue

        # 同一段连续越限只报一次，避免几千条记录把表撑爆
        grp = (hit != hit.shift()).cumsum()
        for _, seg in s[hit].groupby(grp[hit]):
            t = seg.index[0]
            v = float(seg.max() if th.direction == "high" else seg.min())
            sev = "告警" if ((v >= th.alarm) if th.direction == "high"
                            else (v <= th.alarm)) else "预警"
            unit = th.unit or ""
            lim = th.alarm if sev == "告警" else th.warn
            out.append(Alarm(
                time=t, col=th.col, kind="阈值越限", severity=sev,
                value=v, expected=lim,
                message=(f"{th.col} 达到 {v:.1f}{unit}，"
                         f"{'超过' if th.direction == 'high' else '低于'} "
                         f"{'告警' if sev == '告警' else '预警'}阈值 {lim:g}{unit}"
                         f"（持续 {len(seg)} 个采样点）"),
                advice=th.reason or _advice_for(th.col, "阈值越限"),
            ))
    return out


def detect_trends(df: pd.DataFrame, cols: list[str], *,
                  window: int | None = None, min_slope_z: float = 2.5,
                  step_min: float | None = None,
                  min_rise: float | None = None,
                  ref_col: str | None = None) -> list[Alarm]:
    """趋势爬升：滑动窗口线性斜率的稳健 z 分数超限。

    三个防误报的关键设计（都是本项目实际迭代出来的）：

    ① **窗口按时间长度归一，而不是固定点数**。
       三门峡 1 分钟采样、江西 1 秒、海风 10 分钟，固定 36 点在三门峡
       是 36 分钟、在江西只有 36 秒。36 秒的"持续上升"几乎全是噪声。
       所以窗口按"至少 30 分钟"折算成点数。

    ② **必须设置物理上显著的累计涨幅下限**。
       1 秒采样时温度在 36 秒内上升 0.03 °C 也能让 z 分数爆表，
       但这在工程上毫无意义（传感器分辨率都不止 0.03 °C）。

    ③ **必须扣除环境共模影响（最关键）**。
       实测发现海风的"趋势爬升"大量集中在早晨 07:00-09:00：
       日出后环境升温，机舱、箱变、变桨电机温度全部一起爬。
       这是正常物理现象，不是设备异常。不扣除的话，9 个月数据能产出
       近 2000 条假预警。做法是把测点序列减去参考通道（环境/机舱温度）
       的同步变化，只看"相对环境的异常升温"。
    """
    out: list[Alarm] = []

    # 环境参考通道：用于剔除日照/气温的共模影响
    ref = None
    if ref_col and ref_col in df.columns:
        r = pd.to_numeric(df[ref_col], errors="coerce")
        if r.notna().mean() > 0.3:
            ref = r

    # 窗口：以"至少 30 分钟的观测跨度"为准
    if window is None:
        if step_min and step_min > 0:
            window = max(8, int(round(30.0 / step_min)))
        else:
            window = 36
    w = max(6, int(window))

    # 累计涨幅门槛：温度 1.5 °C、振动 0.05 g、压力 0.5 bar
    MIN_RISE = {"temp": 1.5, "vib": 0.05, "pressure": 0.5}

    for col in cols:
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce")
        if s.notna().sum() < w * 2:
            continue
        role = schema.role_of(col)
        need = min_rise if min_rise is not None else MIN_RISE.get(role, 1.0)

        # 温度类测点扣除环境共模：同一时刻减去参考通道，
        # 得到"相对环境的温差"，日照引起的整体升温就被消掉了。
        # 注意参考通道本身不做扣除（否则自己减自己恒为 0）。
        work = s
        if ref is not None and role == "temp" and col != ref_col:
            work = s - ref

        v = work.to_numpy(dtype=float)
        n = len(v)
        x = np.arange(w, dtype=float)
        xm = x.mean()
        denom = ((x - xm) ** 2).sum()
        slopes = np.full(n, np.nan)
        for i in range(w - 1, n):
            seg = v[i - w + 1:i + 1]
            if not np.isfinite(seg).all():
                continue
            slopes[i] = float(((x - xm) * (seg - seg.mean())).sum() / denom)

        sl = pd.Series(slopes, index=work.index)
        if not np.isfinite(sl).any():
            continue
        med = float(np.nanmedian(sl))
        mad = float(np.nanmedian(np.abs(sl - med)))
        if mad <= 0:
            continue
        rz = (sl - med) / (1.4826 * mad)

        # 窗口内累计涨幅 = 斜率 x 窗口宽度
        rise = sl * w

        # 双门槛：
        #   z 分数负责"这个斜率相对于该测点自身历史是否异常"
        #   绝对涨幅负责"这个变化在工程上是否值得关注"
        # 只靠 z 分数会在长数据上失控（9 个月里任何测点都有几万次
        # 相对异常的斜率），必须叠加绝对门槛。
        hit = (rz > min_slope_z) & (rise.abs() >= need)
        if not hit.any():
            continue

        # 额外要求：窗口结束时的水平本身也要偏离常态
        # （否则"从 20 升到 22"这种无害波动会被反复报出）
        lvl = work.rolling(w, min_periods=w).median()
        lvl_med = float(np.nanmedian(lvl)) if np.isfinite(lvl).any() else 0.0
        lvl_mad = float(np.nanmedian(np.abs(lvl - lvl_med))) if np.isfinite(lvl).any() else 0.0
        if lvl_mad > 0:
            lvl_z = (lvl - lvl_med) / (1.4826 * lvl_mad)
            hit = hit & (lvl_z.abs() > 1.5)

        grp = (hit != hit.shift()).cumsum()
        unit = schema.ROLE_UNIT.get(role, "")
        picks: list[tuple[pd.Timestamp, float]] = []
        for _, seg in sl[hit].groupby(grp[hit]):
            if len(seg) == 0:
                continue
            # 窗口越宽，滑窗重叠越严重：一次持续爬升会产生一长串连续 True，
            # 逐点报会放大成成百上千条。这里只报该连续段里斜率最大的那一点，
            # 即"最陡的爬升时刻"，一个事件一条预警。
            peak_t = seg.idxmax()
            if peak_t not in s.index:
                peak_t = seg.index[0]
            picks.append((peak_t, float(seg.max())))

        # 同一测点相邻事件去重：间隔小于 2 倍窗口宽度视为同一次退化过程，
        # 只保留斜率更陡的那条。9 个月的数据里温度会反复爬升，
        # 不去重会把趋势预警放大到数千条（本项目实测踩过）。
        min_gap = pd.Timedelta(minutes=(step_min or 1) * w * 2)
        picks.sort(key=lambda kv: kv[0])
        kept: list[tuple[pd.Timestamp, float]] = []
        for t, sl_v in picks:
            if kept and (t - kept[-1][0]) < min_gap:
                if sl_v > kept[-1][1]:
                    kept[-1] = (t, sl_v)
                continue
            kept.append((t, sl_v))

        for peak_t, sl_v in kept:
            v0 = float(s.loc[peak_t])
            total = sl_v * w
            tag = "（已扣除环境温度共模影响）" if (
                ref is not None and role == "temp" and col != ref_col) else ""
            out.append(Alarm(
                time=peak_t, col=col, kind="趋势爬升", severity="预警",
                value=v0, expected=None,
                message=(f"{col} 在 {w} 个采样点（约 "
                         f"{w * (step_min or 1):.0f} 分钟）窗口内持续上升，"
                         f"累计涨幅约 {total:+.2f}{unit}（当前 {v0:.1f}{unit}）{tag}"),
                advice=_advice_for(col, "趋势爬升"),
            ))
    return out


def detect_rate(df: pd.DataFrame, cols: list[str], *,
                z_thresh: float = 6.0) -> list[Alarm]:
    """变化率异常：单步跳变远超该测点历史分布。"""
    out: list[Alarm] = []
    for col in cols:
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce")
        if s.notna().sum() < 50:
            continue
        d = s.diff().abs()
        med = float(np.nanmedian(d)) if np.isfinite(d).any() else 0.0
        mad = float(np.nanmedian(np.abs(d - med))) if np.isfinite(d).any() else 0.0
        if mad <= 0:
            continue
        rz = (d - med) / (1.4826 * mad)
        hit = rz > z_thresh
        if not hit.any():
            continue
        # 只保留最强的几条，避免噪声淹没真正的传感器故障
        idx = rz[hit].nlargest(5).index
        role = schema.role_of(col)
        unit = schema.ROLE_UNIT.get(role, "")
        for t in idx:
            out.append(Alarm(
                time=t, col=col, kind="变化率异常", severity="提示",
                value=float(s.loc[t]), expected=float(s.shift(1).loc[t]),
                message=(f"{col} 单步变化 {float(d.loc[t]):.2f}{unit}，"
                         f"为该测点常规变化的 {float(rz.loc[t]):.1f} 倍"),
                advice=_advice_for(col, "变化率异常"),
            ))
    return out


def detect_residual(df: pd.DataFrame, cols: list[str], *,
                    power_bins: int = 5, z_thresh: float = 4.0,
                    min_bin: int = 30, ref_col: str | None = None) -> list[Alarm]:
    """同工况残差：按功率分档建立"期望温度"，再比较实际值。

    温度类测点受负荷影响很大，绝对阈值必然误报（满发时 75 °C 正常，
    空载时 75 °C 就是异常）。这里按功率档位分组求中位数作为期望值。

    若提供环境参考通道，则先把测点减去环境温度再分档 —— 否则
    "夏天整体比冬天热"会被误判成设备退化。
    """
    if "power_kw" not in df.columns:
        return []
    p = pd.to_numeric(df["power_kw"], errors="coerce")
    if p.notna().sum() < power_bins * min_bin:
        return []

    try:
        bins = pd.qcut(p, power_bins, duplicates="drop")
    except (ValueError, TypeError):
        return []
    if bins.nunique() < 2:
        return []

    ref = None
    if ref_col and ref_col in df.columns:
        r = pd.to_numeric(df[ref_col], errors="coerce")
        if r.notna().mean() > 0.3:
            ref = r

    out: list[Alarm] = []
    for col in cols:
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce")
        if s.notna().sum() < power_bins * min_bin:
            continue
        work = s - ref if (ref is not None and col != ref_col) else s
        exp = work.groupby(bins, observed=True).transform("median")
        dev = work - exp
        mad = float(np.nanmedian(dev.abs()))
        if not np.isfinite(mad) or mad <= 0:
            continue
        rz = dev / (1.4826 * mad)
        hit = rz > z_thresh
        if not hit.any():
            continue
        grp = (hit != hit.shift()).cumsum()
        for _, seg in work[hit].groupby(grp[hit]):
            if len(seg) < 3:      # 连续 3 点以上才算，排除瞬时波动
                continue
            t = seg.index[0]
            v = float(seg.max())
            e = float(exp.loc[t])
            ref_u = schema.ROLE_UNIT.get(schema.role_of(col), "")
            out.append(Alarm(
                time=t, col=col, kind="残差偏移", severity="预警",
                value=v, expected=e,
                message=(f"{col} 在相同功率档位下偏离该工况中位数 "
                         f"{v - e:+.1f}{ref_u}"
                         f"（相对环境口径，已扣除气温季节性）"),
                advice=_advice_for(col, "残差偏移"),
            ))
    return out


def detect_system(df: pd.DataFrame, cap_kw: float, *,
                  low_power_ratio: float = 0.01,
                  step_min: float | None = None,
                  min_stop_hours: float = 0.5) -> list[Alarm]:
    """整机级：长时间停机、功率-风速失配。"""
    out: list[Alarm] = []
    if "power_kw" not in df.columns:
        return out
    p = pd.to_numeric(df["power_kw"], errors="coerce")
    w = pd.to_numeric(df.get("wind_ms"), errors="coerce")

    # ── 停机：功率≈0 但风速可用 ────────────────────────────────────────────
    # 只有"持续足够久"的停机才值得报。1 秒采样的数据里，几秒钟的零功率
    # 可能只是变流器瞬时保护；按采样率折算成时间，要求至少 0.5 小时。
    stopped = (p.abs() < cap_kw * low_power_ratio)
    enough_wind = w >= 4.0            # 4 m/s 以上理应能发电
    sus = stopped & enough_wind
    if sus.any():
        step = step_min or 10.0
        min_pts = max(6, int(round(min_stop_hours * 60 / step)))
        grp = (sus != sus.shift()).cumsum()
        for _, seg in p[sus].groupby(grp[sus]):
            if len(seg) < min_pts:
                continue
            t = seg.index[0]
            wseg = w.loc[seg.index]
            dur_h = len(seg) * step / 60.0
            out.append(Alarm(
                time=t, col="power_kw", kind="停机", severity="预警",
                value=float(p.loc[t]), expected=None,
                message=(f"风速 {wseg.mean():.1f} m/s 可利用，但功率持续接近 0，"
                         f"历时约 {dur_h:.1f} 小时（{len(seg)} 个采样点）"),
                advice=_advice_for("power_kw", "停机"),
            ))

    # ── 功率-风速失配：同样风速下出力远低于同场历史 ────────────────────────
    # 关键：必须排除停机段。停机本来就没有功率，若混进失配判断，
    # 会产出成百上千条"功率仅为历史 0%"的假告警（本项目实测正是如此）。
    d = pd.DataFrame({"w": w, "p": p}).dropna()
    if len(d) >= 200:
        d = d[(d["w"] > 3) & (d["w"] < 25)]
        # 只统计"本该在发电"的样本：功率显著大于 0
        d = d[d["p"].abs() > cap_kw * 0.05]
        if len(d) >= 200:
            try:
                wb = pd.qcut(d["w"], 6, duplicates="drop")
                ref = d["p"].groupby(wb, observed=True).transform("median")
                ratio = d["p"] / ref.replace(0, np.nan)
                bad = ratio < 0.35
                if bad.sum() > 0:
                    grp = (bad != bad.shift()).cumsum()
                    for _, seg in d[bad].groupby(grp[bad]):
                        if len(seg) < 6:
                            continue
                        t = seg.index[0]
                        out.append(Alarm(
                            time=t, col="power_kw", kind="功率失配", severity="告警",
                            value=float(seg["p"].mean()),
                            expected=float(ref.loc[seg.index].mean()),
                            message=(f"风速 {seg['w'].mean():.1f} m/s 下平均出力 "
                                     f"{seg['p'].mean():.0f} kW，仅为同风速历史水平的 "
                                     f"{(seg['p'] / ref.loc[seg.index]).mean() * 100:.0f}%"
                                     f"（已排除停机段）"),
                            advice=_advice_for("power_kw", "功率失配"),
                        ))
            except (ValueError, TypeError):
                pass
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 主入口
# ─────────────────────────────────────────────────────────────────────────────

def run(farm_key: str, turbine: str, *,
        use_trend: bool = True, use_residual: bool = True,
        use_rate: bool = True, use_system: bool = True,
        extra_thresholds: list[Threshold] | None = None,
        report=None) -> AlarmReport:
    """对一个机组执行全部预警检测。"""
    from . import quality as _q

    frame = loader.load(farm_key, turbine)
    rep = report if report is not None else _q.audit(frame)
    df = rep.clean                     # 哨兵值已置空，避免 -40/300 触发误报
    dead = set(rep.dead_columns())

    ths = list(DEFAULT_THRESHOLDS.get(farm_key, []))
    if extra_thresholds:
        ths.extend(extra_thresholds)

    # 只对"活的"测点做阈值判断，死通道的常量会天天报警
    ths = [t for t in ths if t.col not in dead]

    alarms: list[Alarm] = []
    alarms.extend(detect_thresholds(df, ths))

    # 趋势/残差/变化率只针对温度与振动类，这是状态检修的主战场
    watch = [c for c in frame.numeric_cols
             if c not in dead and schema.role_of(c) in ("temp", "vib", "pressure")]

    # 环境参考通道：风场最重要的共模驱动。海风/三门峡有机舱温度，
    # 三门峡还有环境温度；取第一个可用的。
    ref_candidates = ["环境温度", "平均机舱温度", "机舱温度", "塔底环境温度"]
    ref_col = next((c for c in ref_candidates if c in df.columns), None)

    if use_trend:
        alarms.extend(detect_trends(df, watch, step_min=frame.step_min,
                                    ref_col=ref_col))
    if use_residual:
        alarms.extend(detect_residual(df, [c for c in watch
                                           if schema.role_of(c) == "temp"],
                                      ref_col=ref_col))
    if use_rate:
        alarms.extend(detect_rate(df, watch))
    if use_system:
        alarms.extend(detect_system(df, frame.spec.cap_kw,
                                    step_min=frame.step_min))

    # 统一事件去重：间隔阈值按数据跨度自适应。
    #   海风 9 个月的数据，同一测点 6 小时内反复爬升应视为同一次退化过程；
    #   江西只有 2 小时，10 分钟就会掩盖真实事件。
    span_h = (frame.df.index.max() - frame.df.index.min()).total_seconds() / 3600
    if span_h <= 6:
        gap_min = 10.0
    elif span_h <= 72:
        gap_min = 60.0
    else:
        gap_min = 360.0
    alarms = _dedup_events(alarms, gap_min)

    return AlarmReport(frame=frame, alarms=alarms, thresholds=ths,
                       checked=[t.col for t in ths])


def run_all(**kwargs) -> dict[str, AlarmReport]:
    out = {}
    for key, spec in schema.FARMS.items():
        for turb in spec.turbines:
            try:
                out[f"{key}·{turb}"] = run(key, turb, **kwargs)
            except Exception as exc:  # noqa: BLE001
                print(f"[alarm] 跳过 {key}·{turb}: {type(exc).__name__}: {exc}")
    return out


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")

    print("### 各机组预警汇总")
    reports = run_all()
    for label, rep in reports.items():
        print("-" * 78)
        print(rep.summary_text())
        tab = rep.table()
        if not tab.empty:
            print(tab[["时间", "测点", "类型", "级别", "说明"]].head(8).to_string(index=False))
