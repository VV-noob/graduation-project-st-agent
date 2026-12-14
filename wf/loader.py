# -*- coding: utf-8 -*-
"""统一数据加载层。

要处理的三类"脏活"：

1. GBK 编码 —— 江西/海风 CSV 全是 GBK，直接 utf-8 读会炸。
2. UNIT 编码行 —— 江西 CSV 第 2 行是 `UNIT.CI_GearboxOilSumpTemperature`
   这类测点编码，不是数据，必须跳过并把"中文名 <-> 编码"记下来。
3. 分文件横向合并 —— 海风每台机组拆成 5 个文件（风速/振动/温度/温度2/温度3），
   各自时间轴略有差异（有 20 分钟、70 分钟、3910 分钟的空洞），
   必须外连接后统一成一条时间轴。

输出统一为 `Frame`：
    .df        时间索引 DataFrame（原始列 + 规范列）
    .spec      FarmSpec
    .turbine   机组名
    .code_map  中文列名 -> 原始测点编码（江西才有）
    .missing   合并时被丢弃的列及原因
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import schema
from .schema import FarmSpec


# ─────────────────────────────────────────────────────────────────────────────
# openpyxl 兜底：环境里没装 openpyxl 时，尝试用项目内 _vendor 目录
# ─────────────────────────────────────────────────────────────────────────────

def _ensure_excel_engine() -> None:
    try:
        import openpyxl  # noqa: F401
        return
    except ImportError:
        pass
    vendor = Path(__file__).resolve().parent.parent / "_vendor"
    if vendor.is_dir() and str(vendor) not in sys.path:
        sys.path.insert(0, str(vendor))
    try:
        import openpyxl  # noqa: F401
    except ImportError:  # pragma: no cover
        raise ImportError(
            "读取 xlsx 需要 openpyxl。请执行：\n"
            "    pip install openpyxl\n"
            "或把 openpyxl 放入 风电/_vendor/ 目录后重试。"
        ) from None


# ─────────────────────────────────────────────────────────────────────────────
# 结果容器
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Frame:
    spec: FarmSpec
    turbine: str
    df: pd.DataFrame
    code_map: dict[str, str] = field(default_factory=dict)
    dropped: list[str] = field(default_factory=list)

    # ── 便捷属性 ────────────────────────────────────────────────────────────
    @property
    def label(self) -> str:
        return f"{self.spec.key}·{self.turbine}"

    @property
    def n_rows(self) -> int:
        return len(self.df)

    @property
    def t0(self) -> pd.Timestamp:
        return self.df.index.min()

    @property
    def t1(self) -> pd.Timestamp:
        return self.df.index.max()

    @property
    def span_hours(self) -> float:
        return (self.t1 - self.t0).total_seconds() / 3600.0

    @property
    def step_min(self) -> float:
        """主导采样间隔（分钟）。"""
        if len(self.df) < 3:
            return np.nan
        d = pd.Series(self.df.index).diff().dt.total_seconds().div(60).dropna()
        if d.empty:
            return np.nan
        return float(d.mode().iloc[0])

    @property
    def numeric_cols(self) -> list[str]:
        return [c for c in self.df.columns if pd.api.types.is_numeric_dtype(self.df[c])]

    def col_role(self, col: str) -> str:
        return schema.role_of(col)

    def cols_by_role(self, role: str) -> list[str]:
        return [c for c in self.numeric_cols if schema.role_of(c) == role]

    def segments(self, gap_hours: float | None = None) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
        """按大断档把时间轴切成若干连续段。

        三门峡是 2025 与 2026 各 3 天，中间隔了 363 天，直接算"跨度"
        会得到 8832 小时这个误导性数字，所以需要分段。
        默认阈值 = max(采样间隔 x 12, 6 小时)。
        """
        if len(self.df) < 2:
            return [(self.t0, self.t1)]
        if gap_hours is None:
            step_h = (self.step_min or 10) / 60.0
            gap_hours = max(step_h * 12, 6.0)
        d = pd.Series(self.df.index).diff()
        brk = d > pd.Timedelta(hours=gap_hours)
        seg_id = brk.cumsum().to_numpy()
        out = []
        idx = self.df.index
        for sid in pd.unique(seg_id):
            mask = seg_id == sid
            out.append((idx[mask][0], idx[mask][-1]))
        return out

    @property
    def n_segments(self) -> int:
        return len(self.segments())

    @property
    def span_hours_effective(self) -> float:
        """有效跨度：各连续段跨度之和（剔除长间断）。"""
        return sum((b - a).total_seconds() / 3600.0 for a, b in self.segments())

    def summary(self) -> dict:
        segs = self.segments()
        return {
            "风场": self.spec.key,
            "机组": self.turbine,
            "行数": self.n_rows,
            "列数": self.df.shape[1],
            "起": str(self.t0),
            "止": str(self.t1),
            "跨度(小时)": round(self.span_hours, 2),
            "有效跨度(小时)": round(self.span_hours_effective, 2),
            "数据段数": len(segs),
            "采样间隔(分)": None if pd.isna(self.step_min) else round(self.step_min, 2),
            "功率单位": self.spec.power_unit,
        }


# ─────────────────────────────────────────────────────────────────────────────
# 读取原始文件
# ─────────────────────────────────────────────────────────────────────────────

def _read_csv(path: Path, spec: FarmSpec) -> tuple[pd.DataFrame, dict[str, str]]:
    """读 GBK CSV，处理 UNIT 编码行，返回 (数据, 中文名->编码)。"""
    code_map: dict[str, str] = {}
    skip = [1] if spec.unit_row else None

    if spec.unit_row:
        # 先单独把编码行读出来，建立映射
        codes = pd.read_csv(path, encoding=spec.encoding, nrows=1, dtype=str)
        for c in codes.columns:
            v = codes.iloc[0][c]
            if isinstance(v, str) and v.startswith("UNIT."):
                code_map[str(c)] = v

    df = pd.read_csv(path, encoding=spec.encoding, skiprows=skip)
    return df, code_map


def _read_xlsx(path: Path) -> pd.DataFrame:
    _ensure_excel_engine()
    return pd.read_excel(path, header=0)


def _to_datetime(series: pd.Series) -> pd.Series:
    """稳健时间解析：先直接转，失败再按混合格式转。"""
    t = pd.to_datetime(series, errors="coerce")
    if t.isna().mean() > 0.2:
        t = pd.to_datetime(series, errors="coerce", format="mixed")
    return t


def _harmonise(df: pd.DataFrame, spec: FarmSpec, turbine: str) -> pd.DataFrame:
    """统一成 时间索引 + 数值列，并派生规范列。"""
    tcol = spec.time_col
    if tcol is None:
        tcol = df.columns[0]
    if tcol not in df.columns:
        raise KeyError(f"{turbine}: 找不到时间列 {tcol!r}，实际列：{list(df.columns)[:6]}")

    t = _to_datetime(df[tcol])
    out = df.drop(columns=[tcol]).copy()
    out.index = pd.DatetimeIndex(t)
    out = out[out.index.notna()]
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")]

    # 全列转数值；无法转的（如"风机"机组名列）单独保留为字符串列
    for c in out.columns:
        if pd.api.types.is_numeric_dtype(out[c]):
            continue
        conv = pd.to_numeric(out[c], errors="coerce")
        # 超过一半能转成数字才认为是数值测点
        if conv.notna().mean() >= 0.5:
            out[c] = conv
        else:
            out[c] = out[c].astype("string")

    return out


def _add_canonical(df: pd.DataFrame, spec: FarmSpec) -> pd.DataFrame:
    """派生规范列 power_kw / wind_ms，让上层不关心风场差异。"""
    df = df.copy()

    if spec.power_col in df.columns:
        df["power_kw"] = pd.to_numeric(df[spec.power_col], errors="coerce") * spec.power_scale
    else:
        df["power_kw"] = np.nan

    if spec.wind_col in df.columns:
        df["wind_ms"] = pd.to_numeric(df[spec.wind_col], errors="coerce")
    else:
        df["wind_ms"] = np.nan

    # 风速为负/离谱值置空（海风最大风速出现 76 m/s 的尖峰，保留但在质检里标注）
    w = df["wind_ms"]
    df.loc[(w < 0) | (w > 60), "wind_ms"] = np.nan

    df["power_kw"] = df["power_kw"].clip(lower=-0.1 * spec.cap_kw)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 对外主入口
# ─────────────────────────────────────────────────────────────────────────────

@lru_cache(maxsize=32)
def load(farm_key: str, turbine: str) -> Frame:
    """读入一个机组的全部数据，合并、统一、派生规范列。"""
    spec = schema.farm(farm_key)
    if turbine not in spec.turbines:
        raise KeyError(f"{farm_key} 没有机组 {turbine!r}，可选：{list(spec.turbines)}")

    files = spec.files_of(turbine)
    missing_files = [f.name for f in files if not f.exists()]
    if missing_files:
        raise FileNotFoundError(f"{spec.key}/{turbine} 缺少文件：{missing_files}")

    parts: list[pd.DataFrame] = []
    code_map: dict[str, str] = {}
    dropped: list[str] = []

    for p in files:
        if spec.fmt == "xlsx":
            raw = _read_xlsx(p)
            cm: dict[str, str] = {}
        else:
            raw, cm = _read_csv(p, spec)

        block = _harmonise(raw, spec, turbine)
        # 同一机组多个文件（如三门峡 2025/2026）直接纵向拼接
        parts.append(block)
        for k, v in cm.items():
            code_map.setdefault(k, v)

    if len(parts) == 1:
        df = parts[0]
    else:
        # 分文件横向合并（海风）；三门峡是同结构纵向拼接
        same_shape = all(set(p.columns) == set(parts[0].columns) for p in parts)
        if same_shape:
            df = pd.concat(parts, axis=0)
            df = df[~df.index.duplicated(keep="last")].sort_index()
        else:
            df = parts[0]
            for p in parts[1:]:
                dup = [c for c in p.columns if c in df.columns]
                if dup:
                    dropped.extend(dup)
                    p = p.drop(columns=dup)
                df = df.join(p, how="outer", rsuffix="_dup")
            df = df.sort_index()

    # 海风有 3910 分钟的断档，按主导采样率补成规则时间轴，
    # 让"缺测率"可计算，也让预测/预警的滑窗有意义。
    df = _regularise(df)

    df = _add_canonical(df, spec)
    df.attrs["farm"] = spec.key
    df.attrs["turbine"] = turbine

    return Frame(spec=spec, turbine=turbine, df=df,
                 code_map=code_map, dropped=sorted(set(dropped)))


def _regularise(df: pd.DataFrame) -> pd.DataFrame:
    """按主导采样间隔重建规则时间轴（只补索引，不填值）。"""
    if len(df) < 10:
        return df
    d = pd.Series(df.index).diff().dt.total_seconds().dropna()
    if d.empty:
        return df
    step = d.mode()
    if step.empty:
        return df
    step_s = float(step.iloc[0])
    if step_s <= 0 or step_s > 86400:
        return df

    # 跨度太大而点数太少时不做补点（避免生成上百万行）
    span_s = (df.index.max() - df.index.min()).total_seconds()
    expected = span_s / step_s + 1
    if expected > len(df) * 3 or expected > 2_000_000:
        return df

    freq = pd.Timedelta(seconds=step_s)
    full = pd.date_range(df.index.min(), df.index.max(), freq=freq, name=df.index.name)
    out = df.reindex(full)
    out.attrs.update(df.attrs)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 批量 / 缓存
# ─────────────────────────────────────────────────────────────────────────────

def load_all() -> dict[str, Frame]:
    """加载全部机组，键为 '风场·机组'。"""
    out = {}
    for k, spec in schema.FARMS.items():
        for t in spec.turbines:
            try:
                out[f"{k}·{t}"] = load(k, t)
            except Exception as exc:  # noqa: BLE001
                print(f"[loader] 跳过 {k}·{t}: {type(exc).__name__}: {exc}")
    return out


def inventories() -> pd.DataFrame:
    """所有机组的数据概览表（供 UI 展示）。"""
    rows = []
    for label, fr in load_all().items():
        s = fr.summary()
        s["唯一测点"] = len(fr.numeric_cols) - 2
        s["主导角色"] = "、".join(
            schema.ROLE_LABEL[r] for r in
            sorted({schema.role_of(c) for c in fr.numeric_cols if schema.role_of(c) != "other"})
        )
        rows.append(s)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for label, fr in load_all().items():
        print("=" * 72)
        print(label, "| 源:", fr.spec.name)
        print("  行数", fr.n_rows, "列数", fr.df.shape[1],
              "跨度h", round(fr.span_hours, 1), "步长min", fr.step_min)
        print("  时间", fr.t0, "->", fr.t1)
        print("  code_map 条数", len(fr.code_map), "| 丢弃重复列", len(fr.dropped))
        print("  power_kw", round(float(fr.df.power_kw.median()), 1),
              "| wind_ms", round(float(fr.df.wind_ms.median()), 2))
