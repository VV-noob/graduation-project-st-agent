# -*- coding: utf-8 -*-
"""数据质量体检 —— 对应 GeoSolver 的 "Data Contract" 思路。

原始 SCADA 数据从来不是干净的。本项目在三个风场里实际发现的问题：

  * 哨兵值：海风温度测点用 -40 表示传感器断电、300 表示量程溢出、
    155.55 表示机舱温度的固定异常值。这些值若直接参与统计，
    会把"平均机舱温度"拉低到 39 度而掩盖真实分布。
  * 死传感器：三门峡的 X/Y 方向振动幅度、网侧三相电压整列为 0；
    江西的"机舱左右振动值"整列为 0；海风两台机组的机舱振动 X1/X2/Y1/Y2
    有 99% 以上为 0。这类通道必须标死，不能让预警模块对其设阈值。
  * 结构性缺测：海风 1# 温度类测点有 2% 为 0（0 度在海上机舱不可能），
    7# 的机舱温度出现 -40 到 155.55 的极端跳变。
  * 长断档：7# 振动文件有 3910 分钟（约 2.7 天）的断档。
  * 量纲不一致：江西有功是 W（百万级），其他两场是 kW。

`audit()` 把这些整理成一张可复现的"体检报告"，并把哨兵值转成 NaN，
供下游 query / forecast / alarm 使用。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import schema
from .loader import Frame


# ─────────────────────────────────────────────────────────────────────────────
# 检查结果
# ─────────────────────────────────────────────────────────────────────────────

SEVERITY_ORDER = {"严重": 0, "警告": 1, "提示": 2}


@dataclass
class Issue:
    col: str
    kind: str          # 死传感器 / 哨兵值 / 高缺测 / 常量 / 极端离群 / 长断档 / 量纲可疑
    severity: str      # 严重 / 警告 / 提示
    detail: str
    ratio: float = 0.0     # 受影响比例
    hint: str = ""         # 处理建议

    def as_row(self) -> dict:
        return {
            "测点": self.col,
            "问题类型": self.kind,
            "严重度": self.severity,
            "影响比例": f"{self.ratio * 100:.1f}%",
            "说明": self.detail,
            "建议": self.hint,
        }


@dataclass
class AuditReport:
    frame: Frame
    issues: list[Issue]
    clean: pd.DataFrame       # 哨兵值已置 NaN 的副本
    stats: pd.DataFrame       # 每个测点的统计画像

    @property
    def label(self) -> str:
        return self.frame.label

    def by_severity(self, sev: str) -> list[Issue]:
        return [i for i in self.issues if i.severity == sev]

    def dead_columns(self) -> list[str]:
        return [i.col for i in self.issues if i.kind == "死传感器"]

    def issue_table(self) -> pd.DataFrame:
        if not self.issues:
            return pd.DataFrame(columns=["测点", "问题类型", "严重度", "影响比例", "说明", "建议"])
        rows = sorted(self.issues, key=lambda i: (SEVERITY_ORDER[i.severity], -i.ratio))
        return pd.DataFrame([i.as_row() for i in rows])

    def coverage(self) -> float:
        """数据完整度：活跃测点上的非空比例（0~1）。"""
        dead = set(self.dead_columns())
        live = [c for c in self.frame.numeric_cols if c not in dead]
        if not live:
            return 0.0
        sub = self.clean[live]
        return float(sub.notna().to_numpy().mean())

    def live_ratio(self) -> float:
        """测点可用率：有变化的通道占全部数值通道的比例（0~1）。"""
        cols = [c for c in self.frame.numeric_cols if not c.startswith("power_") and c != "wind_ms"]
        if not cols:
            return 0.0
        dead = set(self.dead_columns())
        return float(sum(1 for c in cols if c not in dead) / len(cols))

    def score(self) -> float:
        """0~100 的可用性评分。

        刻意区分两件事：
          * 测点可用率（有多少通道真的有数据）—— 体现仪表配置水平
          * 数据完整度（活跃通道里有多少时间点有值）—— 体现采集可靠性

        死通道多的风场不等于数据不可用（三门峡 96 个通道里 20 个常量为 0，
        但功率/风速/温度/转速等核心通道完整），所以不能因为死通道多就判 0 分。
        """
        cov = self.coverage()
        live = self.live_ratio()
        return float(round(100.0 * cov * (0.7 + 0.3 * live), 1))

    def worst_columns(self, n: int = 5) -> list[str]:
        """问题最集中的测点（按严重度加权计数）。"""
        w = {"严重": 3.0, "警告": 1.0, "提示": 0.3}
        acc: dict[str, float] = {}
        for i in self.issues:
            if i.col == "(时间轴)":
                continue
            acc[i.col] = acc.get(i.col, 0.0) + w[i.severity]
        return [c for c, _ in sorted(acc.items(), key=lambda kv: -kv[1])[:n]]


# ─────────────────────────────────────────────────────────────────────────────
# 体检主体
# ─────────────────────────────────────────────────────────────────────────────

def audit(frame: Frame, *, z_thresh: float = 8.0) -> AuditReport:
    df = frame.df
    spec = frame.spec
    issues: list[Issue] = []
    clean = df.copy()

    # ── 1. 长断档 ───────────────────────────────────────────────────────────
    segs = frame.segments()
    if len(segs) > 1:
        gaps = [(segs[i + 1][0] - segs[i][1]).total_seconds() / 3600 for i in range(len(segs) - 1)]
        big = [g for g in gaps if g > 24]
        if big:
            issues.append(Issue(
                col="(时间轴)", kind="长断档", severity="警告",
                detail=f"时间轴被切成 {len(segs)} 段，存在 {len(big)} 个 >24h 的断档，"
                       f"最长 {max(big):.0f} 小时",
                ratio=0.0,
                hint="按段单独分析，不要跨断档做滑窗或差分",
            ))

    # 实际缺测率（补点后 NaN 比例）
    na_ratio = df.isna().mean()

    # ── 2. 逐测点检查 ───────────────────────────────────────────────────────
    for col in frame.numeric_cols:
        s = pd.to_numeric(df[col], errors="coerce")
        valid = s.notna()
        if valid.sum() == 0:
            issues.append(Issue(col, "死传感器", "严重", "整列无有效值", 1.0,
                                "从分析中排除该测点"))
            continue

        v = s[valid]
        n = len(v)
        sent = spec.sentinels.get(col, [])
        uniq = v.nunique()

        # 2a. 整列常量 -> 死传感器
        if uniq <= 1:
            val = v.iloc[0]
            issues.append(Issue(
                col, "死传感器", "严重" if val == 0 else "警告",
                f"整列恒为 {val:g}，无变化，传感器未接入或已失效", 1.0,
                "标记为死通道，禁止用于预警阈值判断",
            ))
            continue

        # 2b. 哨兵值占比
        if sent:
            hit = v.isin(sent)
            r = float(hit.mean())
            if r > 0:
                vals = "、".join(f"{x:g}" for x in sent)
                issues.append(Issue(
                    col, "哨兵值", "严重" if r > 0.05 else "警告",
                    f"{r * 100:.2f}% 的值为异常填充值（{vals}），非真实测量",
                    r,
                    "置为缺失值后再统计，否则均值/趋势会被污染",
                ))
                clean.loc[clean[col].isin(sent), col] = np.nan

        # 2c. 零值占比过高（0 度 / 0 功率 在多数场景不合理）
        zr = float((v == 0).mean())
        role = schema.role_of(col)
        if zr > 0.5 and role in {"temp", "vib", "speed"}:
            sev = "严重" if zr > 0.95 else "警告"
            issues.append(Issue(
                col, "死传感器" if zr > 0.95 else "高缺测", sev,
                f"{zr * 100:.1f}% 的值为 0，对{ schema.ROLE_LABEL[role] }类测点不合理",
                zr,
                "视为停机/传感器掉线时段，剔除后再做趋势分析",
            ))
            if zr > 0.95:
                clean.loc[clean[col] == 0, col] = np.nan

        # 2d. 整体缺测率
        r = float(na_ratio.get(col, 0.0))
        if r > 0.3:
            issues.append(Issue(
                col, "高缺测", "严重" if r > 0.6 else "警告",
                f"缺失率 {r * 100:.1f}%（含补点产生的空值）", r,
                "预测建模时需插值或排除该特征",
            ))

        # 2e. 极端离群（用稳健 z 分数，避免被离群值本身影响）
        med = float(v.median())
        mad = float((v - med).abs().median())
        if mad > 0 and n > 100:
            rz = (v - med).abs() / (1.4826 * mad)
            or_ = float((rz > z_thresh).mean())
            if or_ > 0.001:
                hi = float(v.max())
                lo = float(v.min())
                issues.append(Issue(
                    col, "极端离群", "警告" if or_ > 0.01 else "提示",
                    f"{or_ * 100:.2f}% 的点偏离中位数超过 {z_thresh:.0f} 倍稳健标准差"
                    f"（范围 {lo:g} ~ {hi:g}，中位数 {med:g}）",
                    or_,
                    "检查量程溢出与瞬时尖峰；必要时做物理量程裁剪",
                ))

    # ── 3. 量纲一致性检查（跨风场对比前必做）──────────────────────────────
    p = df.get("power_kw")
    if p is not None and p.notna().sum() > 10:
        pmax = float(p.max())
        if pmax > spec.cap_kw * 1.5:
            issues.append(Issue(
                "power_kw", "量纲可疑", "警告",
                f"功率最大值 {pmax:.0f} kW 超过铭牌容量 {spec.cap_kw:.0f} kW 的 1.5 倍",
                0.0,
                "核对原始单位（W 还是 kW）与功率变比",
            ))

    # ── 4. 统计画像 ─────────────────────────────────────────────────────────
    rows = []
    for col in frame.numeric_cols:
        raw = pd.to_numeric(df[col], errors="coerce")
        cle = pd.to_numeric(clean[col], errors="coerce")
        sent = spec.sentinels.get(col, [])
        rows.append({
            "测点": col,
            "角色": schema.ROLE_LABEL[schema.role_of(col)],
            "原始有效": int(raw.notna().sum()),
            "原始缺失率": round(float(raw.isna().mean()), 4),
            "哨兵点数": int(raw.isin(sent).sum()) if sent else 0,
            "清洗后有效": int(cle.notna().sum()),
            "最小": round(float(cle.min()), 3) if cle.notna().any() else None,
            "中位": round(float(cle.median()), 3) if cle.notna().any() else None,
            "最大": round(float(cle.max()), 3) if cle.notna().any() else None,
            "标准差": round(float(cle.std()), 3) if cle.notna().sum() > 1 else None,
        })
    stats = pd.DataFrame(rows)

    report = AuditReport(frame=frame, issues=issues, clean=clean, stats=stats)
    return report


def audit_all() -> dict[str, AuditReport]:
    from . import loader
    return {label: audit(fr) for label, fr in loader.load_all().items()}


def cross_farm_summary() -> pd.DataFrame:
    """跨风场的质量对比表（给 README / UI 首页用）。"""
    rows = []
    for label, rep in audit_all().items():
        rows.append({
            "机组": label,
            "行数": rep.frame.n_rows,
            "测点数": len(rep.frame.numeric_cols) - 2,
            "数据段": rep.frame.n_segments,
            "采样(分)": None if pd.isna(rep.frame.step_min) else round(rep.frame.step_min, 2),
            "测点可用率": f"{rep.live_ratio() * 100:.0f}%",
            "数据完整度": f"{rep.coverage() * 100:.1f}%",
            "严重": len(rep.by_severity("严重")),
            "警告": len(rep.by_severity("警告")),
            "提示": len(rep.by_severity("提示")),
            "可用性评分": rep.score(),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")

    print("### 跨风场质量对比")
    print(cross_farm_summary().to_string(index=False))

    for label, rep in audit_all().items():
        print()
        print("=" * 78)
        print(label, f"| 评分 {rep.score():.1f} | 问题 {len(rep.issues)} 项")
        tab = rep.issue_table()
        if tab.empty:
            print("  未发现问题")
        else:
            print(tab[["测点", "问题类型", "严重度", "影响比例"]].head(20).to_string(index=False))
