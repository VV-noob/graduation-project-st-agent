# -*- coding: utf-8 -*-
"""风电场数据集注册表：把三份异构数据统一描述成同一套元数据。

三份数据的差异（这正是本项目要处理的核心难点）：

| 风场   | 格式 | 编码 | 采样   | 列数 | 时间跨度           | 功率量纲 |
|--------|------|------|--------|------|--------------------|----------|
| 三门峡 | xlsx | -    | 1 分钟 | 98   | 3 天 x 2 个年度    | kW       |
| 江西   | csv  | GBK  | 1 秒   | 18   | 2 小时             | W        |
| 海风   | csv  | GBK  | 10 分钟| 5~11 | 9 个月（分文件）   | kW       |

所以本文件提供 `FarmSpec` 描述每个风场，`loader.py` 依据它读成统一的
"时间索引 + 规范列（power_kw / wind_ms）+ 原始列" 的 DataFrame。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent      # 风电/
DATA_DIR = BASE_DIR / "DATA"
CACHE_DIR = BASE_DIR / "cache"
ARTIFACT_DIR = BASE_DIR / "artifacts"


# ─────────────────────────────────────────────────────────────────────────────
# 字段角色：用列名模式把 100+ 个测点归类，避免逐个手写
# ─────────────────────────────────────────────────────────────────────────────

ROLE_PATTERNS: list[tuple[str, str]] = [
    ("power",    r"功率|有功|无功|发电量|耗电量|功率因数|限功率"),
    ("wind",     r"风速|风向"),
    ("speed",    r"转速"),
    ("temp",     r"温度|油温|轴温"),
    ("vib",      r"振动|加速度"),
    ("elec",     r"电流|电压|频率"),
    ("angle",    r"角度|位置"),
    ("pressure", r"压力|油压"),
    ("state",    r"状态|反馈|设定"),
]

ROLE_UNIT = {
    "power": "kW",
    "wind": "m/s",
    "speed": "rpm",
    "temp": "°C",
    "vib": "g",
    "elec": "",
    "angle": "°",
    "pressure": "bar",
    "state": "",
}

ROLE_LABEL = {
    "power": "功率电量",
    "wind": "风速风向",
    "speed": "转速",
    "temp": "温度",
    "vib": "振动",
    "elec": "电气量",
    "angle": "角度位置",
    "pressure": "压力",
    "state": "状态标志",
    "other": "其他",
}


def role_of(col: str) -> str:
    """按列名猜测测点角色。"""
    for role, pat in ROLE_PATTERNS:
        if re.search(pat, str(col)):
            return role
    return "other"


# ─────────────────────────────────────────────────────────────────────────────
# 风场描述
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class FarmSpec:
    key: str                       # 短键，如 "海风"
    name: str                      # 全名
    fmt: str                       # "csv" | "xlsx"
    encoding: str | None           # csv 编码；xlsx 为 None
    unit_row: bool                 # CSV 第 2 行是否为 UNIT.* 编码行（需跳过）
    time_col: str | None           # 时间列名；None 表示用第一列
    turbines: dict[str, list[Path]]  # 机组名 -> 原始文件列表
    power_col: str                 # 有功功率原始列名
    power_unit: str                # 原始量纲 "kW" / "W"
    wind_col: str                  # 风速原始列名
    cap_kw: float                  # 该机型铭牌容量（kW），用于限功率/异常判定
    sentinels: dict[str, list[float]] = field(default_factory=dict)
    note: str = ""

    @property
    def power_scale(self) -> float:
        """原始功率值 -> kW 的乘数。"""
        return 1.0 if self.power_unit == "kW" else 1e-3

    def files_of(self, turbine: str) -> list[Path]:
        return self.turbines[turbine]


SMNX_DIR = DATA_DIR / "三门峡风电场"
JX_DIR = DATA_DIR / "江西风电场"
HF_DIR = DATA_DIR / "海风风电场"

FARMS: dict[str, FarmSpec] = {
    "三门峡": FarmSpec(
        key="三门峡",
        name="三门峡风电场（上渠）",
        fmt="xlsx",
        encoding=None,
        unit_row=False,
        time_col="时间",
        turbines={
            "上渠12号": [
                SMNX_DIR / "上渠12号风机数据导出 (2025年).xlsx",
                SMNX_DIR / "上渠12号风机数据导出 (2026年).xlsx",
            ],
        },
        power_col="有功功率",
        power_unit="kW",
        wind_col="环境风速",
        cap_kw=3200.0,
        sentinels={
            # 振动幅度通道整列为 0，判定为死传感器
            "X方向振动幅度": [0.0],
            "Y方向振动幅度": [0.0],
            # 网侧三相电压整列为 0
            "网侧A相电压": [0.0],
            "网侧B相电压": [0.0],
            "网侧C相电压": [0.0],
        },
        note="1 分钟 SCADA，98 列，含完整齿轮箱/发电机/变桨/偏航/振动测点。"
             "仅有 2025、2026 各 3 天（6/10-6/12），适合跨年度同口径对比。",
    ),
    "江西": FarmSpec(
        key="江西",
        name="江西风电场（A 区）",
        fmt="csv",
        encoding="gbk",
        unit_row=True,
        time_col=None,
        turbines={
            "A01": [JX_DIR / "A01.csv"],
            "A02": [JX_DIR / "A02.csv"],
        },
        power_col="电能质量模块检测有功",
        power_unit="W",
        wind_col="风速1",
        cap_kw=2100.0,
        sentinels={
            "机舱左右振动值": [0.0],   # 整列为 0
        },
        note="1 秒高采样，仅 2 小时（2026-07-03 00:00-02:00），18 列。"
             "时间太短无法做功率预测，但适合做高频振动/温度耦合诊断与数据质检。",
    ),
    "海风": FarmSpec(
        key="海风",
        name="海风风电场（1#/7# 机组）",
        fmt="csv",
        encoding="gbk",
        unit_row=False,
        time_col="时间",
        turbines={
            "1号": [
                HF_DIR / "1号" / "1#风速.csv",
                HF_DIR / "1号" / "1#振动 转速自由趋势_单机多点分析.csv",
                HF_DIR / "1号" / "1#温度自由趋势_单机多点分析.csv",
                HF_DIR / "1号" / "1#温度2自由趋势_单机多点分析.csv",
                HF_DIR / "1号" / "1#温度3.csv",
            ],
            "7号": [
                HF_DIR / "7号" / "7#风速.csv",
                HF_DIR / "7号" / "7#振动.csv",
                HF_DIR / "7号" / "7#温度.csv",
                HF_DIR / "7号" / "7#温度2.csv",
                HF_DIR / "7号" / "7#温度3.csv",
            ],
        },
        power_col="平均电网有功功率",
        power_unit="kW",
        wind_col="平均风速",
        cap_kw=12000.0,
        sentinels={
            # 温度类测点的异常填充值：-40 为传感器断电默认值，300 为量程溢出，
            # 155.55 为机舱温度出现的固定异常值
            "平均轮毂温度": [-40.0],
            "平均机舱温度": [-40.0, 155.55],
            "平均轴1电池箱温度": [-40.0],
            "平均轴2电池箱温度": [-40.0],
            "平均轴3电池箱温度": [-40.0],
            "平均轴1轴箱温度": [-40.0],
            "平均轴2轴箱温度": [-40.0],
            "平均轴3轴箱温度": [-40.0],
            "平均轴1电机温度": [-40.0],
            "平均轴2电机温度": [-40.0],
            "平均轴3电机温度": [-40.0],
            "平均发电机绕组温度1": [300.0],
            "平均发电机绕组温度2": [300.0],
            "平均发电机绕组温度3": [300.0],
            "平均机舱低压柜温度": [300.0],
            "平均齿轮箱主轴承温度": [100.0],
        },
        note="10 分钟采样，每机组拆成 5 个分文件（风速/振动/温度/温度2/温度3），"
             "需按时间横向合并。跨度 2025-03-26 至 2025-12-31，约 2.6 万点。"
             "含大量 -40/300 哨兵值，是数据质量体检与预警的主要素材。",
    ),
}


def farm(key: str) -> FarmSpec:
    if key not in FARMS:
        raise KeyError(f"未知风场 {key!r}，可选：{list(FARMS)}")
    return FARMS[key]


def farm_keys() -> list[str]:
    return list(FARMS)


def turbine_keys(key: str) -> list[str]:
    return list(FARMS[key].turbines)


def dataset_table() -> list[dict]:
    """给 UI / README 用的数据集清单。"""
    rows = []
    for k, spec in FARMS.items():
        for t, files in spec.turbines.items():
            rows.append({
                "风场": k,
                "风场全名": spec.name,
                "机组": t,
                "文件数": len(files),
                "格式": spec.fmt,
                "编码": spec.encoding or "-",
                "功率列": spec.power_col,
                "功率单位": spec.power_unit,
                "风速列": spec.wind_col,
                "铭牌容量(kW)": spec.cap_kw,
                "说明": spec.note,
            })
    return rows


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    for r in dataset_table():
        print(f"{r['风场']:6s} {r['机组']:8s} {r['文件数']}文件 "
              f"{r['格式']:4s} {r['功率单位']:2s} {r['铭牌容量(kW)']:.0f}kW")
