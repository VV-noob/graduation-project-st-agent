# -*- coding: utf-8 -*-
"""自然语言智能查询。

设计要点（与 GeoSolver 的 CodeAct 对比）：
GeoSolver 让 LLM 直接生成并执行 Python 代码，灵活但不可复现、有沙箱风险。
风电场运维查询的问题空间其实高度收敛（时序统计、对比、排序、趋势、相关），
所以这里用一个"解析 -> 计划 -> 执行"的管线：

    自然语言
      │ ① 意图识别（统计 / 极值 / 对比 / 趋势 / 相关 / 排名 / 质量）
      │ ② 实体抽取（机组、时间区间、测点、聚合方式、分组）
      ▼
    QueryPlan（可打印、可复现、可人工修正）
      │ ③ 执行器（纯 pandas，无 eval / exec）
      ▼
    QueryResult（数据表 + 结论文字 + 图配置）

好处是：查询路径 100% 可审计，同样的问句永远得到同样的结果，
且不需要 API key。`llm.py` 只负责在规则失配时做兜底改写，
主路径不依赖网络。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from . import loader, schema
from .timeparse import TimeRange, parse_time_range


# ─────────────────────────────────────────────────────────────────────────────
# 计划 / 结果
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class QueryPlan:
    intent: str                       # stat / extreme / compare / trend / corr / rank / quality / list
    farm: str | None = None
    turbine: str | None = None
    columns: list[str] = field(default_factory=list)
    timerange: TimeRange | None = None
    agg: str = "mean"                 # mean / max / min / sum / count / std
    groupby: str | None = None        # hour / day / month / null
    top_n: int = 5
    direction: str = "desc"           # desc / asc
    # 问句里是否"明确"点名了风场/机组。这决定排名、对比类查询
    # 是走"跨机组"分支还是"单机组"分支 —— 不能靠 farm is None 判断，
    # 因为解析后总会兜底填入默认机组。
    farm_explicit: bool = False
    turbine_explicit: bool = False

    def describe(self) -> str:
        parts = [f"意图={self.intent}"]
        if self.farm:
            parts.append(f"风场={self.farm}")
        if self.turbine:
            parts.append(f"机组={self.turbine}")
        if self.columns:
            parts.append(f"测点={'、'.join(self.columns[:4])}"
                         + ("…" if len(self.columns) > 4 else ""))
        if self.timerange and self.timerange.ok:
            parts.append(f"时间={self.timerange.label()}")
        parts.append(f"聚合={self.agg}")
        if self.groupby:
            parts.append(f"分组={self.groupby}")
        return " | ".join(parts)

    def as_dict(self) -> dict:
        d = {
            "intent": self.intent,
            "farm": self.farm,
            "turbine": self.turbine,
            "columns": self.columns,
            "agg": self.agg,
            "groupby": self.groupby,
            "top_n": self.top_n,
            "direction": self.direction,
            "farm_explicit": self.farm_explicit,
            "turbine_explicit": self.turbine_explicit,
        }
        if self.timerange:
            d["time_start"] = str(self.timerange.start) if self.timerange.start else None
            d["time_end"] = str(self.timerange.end) if self.timerange.end else None
        return d


@dataclass
class QueryResult:
    plan: QueryPlan
    table: pd.DataFrame
    answer: str
    chart: dict | None = None
    notes: list[str] = field(default_factory=list)

    def to_text(self) -> str:
        lines = [self.answer]
        if self.notes:
            lines.append("")
            lines.append("说明：")
            lines.extend(f"  · {n}" for n in self.notes)
        return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# 词表
# ─────────────────────────────────────────────────────────────────────────────

AGG_WORDS = [
    ("mean", r"平均|均值|平均值|均"),
    ("max", r"最大|最高|峰值|极峰"),
    ("min", r"最小|最低|谷值"),
    ("sum", r"总和|累计|合计|总"),
    ("std", r"标准差|波动|方差|离散"),
    ("count", r"次数|多少条|计数|条数|点数"),
]

FARM_WORDS = {
    "三门峡": r"三门峡|上渠|河南",
    "江西": r"江西|A0[12]",
    "海风": r"海风|海上|1号|7号|1#|7#",
}

STOPWORDS = r"[的是了在和与及或吗呢啊，。？?！!、,.\s]"


def _norm(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


# ─────────────────────────────────────────────────────────────────────────────
# 实体抽取
# ─────────────────────────────────────────────────────────────────────────────

def resolve_turbine(text: str, farm: str | None) -> tuple[str | None, str | None, bool, bool]:
    """从问句里定位 (风场, 机组, 风场是否明确, 机组是否明确)。"""
    t = _norm(text)

    # 明确的机组号（同时锁定风场）
    if re.search(r"上渠|12号|12#", t):
        return "三门峡", "上渠12号", True, True
    if re.search(r"A01", t):
        return "江西", "A01", True, True
    if re.search(r"A02", t):
        return "江西", "A02", True, True
    if re.search(r"7号|7#", t):
        return "海风", "7号", True, True
    if re.search(r"1号|1#", t):
        return "海风", "1号", True, True
    if re.search(r"三门峡|上渠", t):
        return "三门峡", None, True, False
    if re.search(r"江西", t):
        return "江西", None, True, False
    if re.search(r"海风|海上", t):
        return "海风", None, True, False

    return farm, None, False, False


def resolve_columns(text: str, frame: loader.Frame) -> list[str]:
    """把问句里的测点说法映射到实际列名。

    三级匹配，顺序很重要：
      ① 角色词（温度/风速/功率…）—— 因为运维问法几乎都是"温度怎么样"，
         而不是背出"平均轴3轴箱温度"这种全名。角色词命中后，
         在该角色内部再按问句里出现的更具体词做细化。
      ② 精确列名（含"平均"前缀可省）。
      ③ 长名优先，避免"温度"命中一堆却漏掉用户真正想看的那个。
    """
    t = _norm(text)
    cols = frame.numeric_cols

    role_map = {
        "power": r"功率|有功|无功|发电量|电量|出力",
        "wind": r"风速|风向",
        "temp": r"温度|油温|轴温|绕组|发热",
        "vib": r"振动|震动|加速度",
        "speed": r"转速|转数",
        "elec": r"电流|电压|频率",
        "pressure": r"压力|油压",
        "angle": r"角度|桨距|对桨|对风",
    }

    # ① 先看问句里明确出现了哪些角色的词
    roles_hit = [r for r, pat in role_map.items() if re.search(pat, t)]

    if roles_hit:
        picked: list[str] = []
        for role in roles_hit:
            cand = frame.cols_by_role(role)
            if not cand:
                continue
            # 在角色内部细化：问句里若出现候选列名的任意连续片段，优先它
            refined = [c for c in cand if _norm(c) in t]
            if not refined:
                refined = [c for c in cand if _strip_prefix(c) and _strip_prefix(c) in t]
            picked.extend(refined or _refine_role(cand, role))
        if picked:
            return _dedup(picked)

    # ② 精确列名（原始列名或去前缀列名出现在问句里）
    hits = [c for c in cols if _norm(c) in t]
    hits += [c for c in cols if _strip_prefix(c) and _strip_prefix(c) in t and c not in hits]
    if hits:
        return _dedup(sorted(hits, key=len, reverse=True))

    return []


def _strip_prefix(col: str) -> str:
    """去掉 '平均/最大/最小/十分钟' 等前缀，得到核心测点名。"""
    return re.sub(r"^(平均|最大|最小|十分钟平均|十分钟最大|十分钟最小)", "", str(col))


def _refine_role(cand: list[str], role: str) -> list[str]:
    """同一个角色下候选列太多时收窄到一个主指标。

    典型场景：海风的功率类有 4 个近义列（最大/最小/平均电网有功功率、
    平均机组限功率），把 4 个都摊给用户没有意义，只需要主指标。
    """
    if role != "power":
        return cand
    pref = [c for c in cand if "平均" in c and "限" not in c]
    if not pref:
        pref = [c for c in cand if "平均" in c]
    if not pref:
        pref = [c for c in cand if not re.search(r"最大|最小|限功率|设定|无功|因数|发电量|耗电量", c)]
    return pref[:2] or cand[:2]


def _dedup(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for c in items:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


# 能体现"这是一句运维数据查询"的意图词。用于区分两类失败：
#   ① 用户想查但没提到具体测点/机组（应带默认值执行，并在计划里说明假设）
#   ② 这句话根本不是查询（"你好" / "什么???" / "asdfgh"），必须拒绝而非硬答
INTENT_WORDS = (
    r"质量|缺测|缺失|脏|异常值|哨兵|死传感|可用性|体检"
    r"|相关|关联|关系|影响|耦合"
    r"|趋势|走势|变化|曲线|随时间"
    r"|对比|比较|相比|vs|VS|差异|哪个更"
    r"|排名|排序|top|Top|TOP|前\d|最高|最低|哪台|哪几个|哪个"
    r"|有哪些|列一下|清单|字段|测点|列名|包含什么|能查什么"
    r"|统计|概况|汇总|分布|概览|情况|表现"
    r"|平均|均值|最大|最小|峰值|谷值|累计|合计|总和|总和|标准差|波动|方差"
    r"|次数|多少条|计数|条数|点数|多少|几"
    r"|停机|运行|发电|出力|负荷|容量系数"
    r"|数据|记录|时段|区间"
)


def is_recognizable(text: str, frame: loader.Frame | None = None) -> bool:
    """这句话是否是一句可以执行的运维数据查询。

    判定为"可识别"的充分条件（满足任一即可）：
      · 点名了风场或机组（"海风7号" / "三门峡" / "A01"）
      · 点名了测点角色或具体列（"温度" / "风速" / "齿轮箱油温"）
      · 提到了时间（"2025年10月" / "最近7天"）
      · 出现了聚合/意图词（"平均" / "最大" / "趋势" / "有多少条"）

    都不满足时判为不可识别 —— 典型就是"你好"、"什么???"、"asdfgh"。
    这类输入此前会被静默当成"查默认机组全时段平均功率"并给出一个
    看起来很确定的数字，属于严重误导，必须显式拒绝。
    """
    t = _norm(text)
    if not t:
        return False

    # 至少要有中文字或字母/数字，纯标点直接否掉
    if not re.search(r"[0-9A-Za-z\u4e00-\u9fff]", t):
        return False

    # 纯算术式（1+1、3*5 之类）：没有任何业务词时一律不算运维查询。
    # 单靠词表拦不住 —— "1+1等于几" 会因为"几"而命中意图词。
    # 字符类里带上"几/多/少"，覆盖"等于几""等于多少"这类问法；
    # 真正的运维问句（"12号机组有多少条数据"）含"号机组有"等字，不会整句命中。
    if re.fullmatch(r"[\d\s+\-*/×÷=()？?几多少]*(?:等于|是)?[\d\s+\-*/×÷=()？?几多少]*", t) \
            and re.search(r"\d", t) and re.search(r"[+\-*/×÷=]", t):
        return False

    # 明确与风电场运维无关的话题，直接否掉，避免被"多少/几"等宽词放行
    if re.search(r"天气|气温预报|股票|彩票|写诗|写一首|翻译|笑话|菜谱|几点|星期几|你是|你是谁", t):
        return False

    _, _, f_exp, t_exp = resolve_turbine(t, None)
    if f_exp or t_exp:
        return True

    if frame is not None:
        if resolve_columns(t, frame):
            return True
    if re.search(INTENT_WORDS, t, re.IGNORECASE):
        return True

    # 时间表达。这里不依赖具体数据（可能还没加载），所以只做形态识别：
    # 显式年月日、"最近N天"、"全部/全年" 都算用户已经说明要看哪段。
    if re.search(r"20\d{2}年|\d{1,2}月\d{1,2}日|\d{1,2}月份?", t):
        return True
    if re.search(r"(?:最近|近|过去|前)[0-9一二两三四五六七八九十]+(?:天|日|周|星期|个月|小时)", t):
        return True
    if re.search(r"全年|整年|所有|全部|整个", t):
        return True

    return False


def detect_intent(text: str, frame: loader.Frame | None = None) -> str:
    t = _norm(text)

    if re.search(r"质量|缺测|缺失|脏|异常值|哨兵|死传感|可用性|体检", t):
        return "quality"
    if re.search(r"相关|关联|关系|影响|耦合", t):
        return "corr"
    if re.search(r"趋势|走势|变化|曲线|随时间", t):
        return "trend"
    if re.search(r"对比|比较|相比|vs|VS|差异|哪个更", t):
        return "compare"
    if re.search(r"排名|排序|top|Top|TOP|前\d|最高|最低|哪台|哪几个|哪个", t):
        return "extreme"
    if re.search(r"有哪些|列一下|清单|字段|测点|列名|包含什么|能查什么", t):
        return "list"
    return "stat"


def detect_agg(text: str) -> str:
    t = _norm(text)
    for name, pat in AGG_WORDS:
        if re.search(pat, t):
            return name
    return "mean"


def detect_groupby(text: str, intent: str) -> str | None:
    t = _norm(text)
    if re.search(r"逐小时|每小时|分时|按小时|小时", t):
        return "hour"
    if re.search(r"逐日|每天|按天|日平均|每日", t):
        return "day"
    if re.search(r"逐月|每月|按月|月平均|月度", t):
        return "month"
    if intent == "trend":
        return "auto"
    return None


# ─────────────────────────────────────────────────────────────────────────────
# 解析主函数
# ─────────────────────────────────────────────────────────────────────────────

def parse(text: str, frame: loader.Frame) -> QueryPlan:
    """把自然语言解析成 QueryPlan（不执行）。"""
    farm, turbine, f_exp, t_exp = resolve_turbine(text, frame.spec.key)
    intent = detect_intent(text, frame)
    cols = resolve_columns(text, frame)
    tr = parse_time_range(text, frame.df)
    agg = detect_agg(text)
    gb = detect_groupby(text, intent)

    m = re.search(r"(?:前|top)\s*(\d+)", text, re.IGNORECASE)
    top_n = int(m.group(1)) if m else 5

    direction = "asc" if re.search(r"最低|最小|最少|最差", text) else "desc"

    return QueryPlan(
        intent=intent, farm=farm, turbine=turbine, columns=cols,
        timerange=tr, agg=agg, groupby=gb, top_n=top_n, direction=direction,
        farm_explicit=f_exp, turbine_explicit=t_exp,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 执行
# ─────────────────────────────────────────────────────────────────────────────

AGG_FUNC = {
    "mean": "mean", "max": "max", "min": "min",
    "sum": "sum", "std": "std", "count": "count",
}

AGG_CN = {"mean": "平均", "max": "最大", "min": "最小",
          "sum": "累计", "std": "标准差", "count": "计数"}

GROUP_FREQ = {"hour": "h", "day": "D", "month": "MS"}


def _core_columns(frame: loader.Frame, cols: list[str]) -> list[str]:
    """未指定测点时，给一组有业务意义的默认核心测点。"""
    if cols:
        return cols
    core = []
    for c in ["power_kw", "wind_ms"]:
        if c in frame.df.columns:
            core.append(c)
    for role in ("temp", "speed"):
        cand = [c for c in frame.cols_by_role(role)][:2]
        core.extend(cand)
    return core


# 规范列 -> 角色。跨机组的查询不能直接用某一台的原始列名，
# 因为三台风机的列名完全不同（avg 电网有功功率 / 有功功率 / 电能质量模块检测有功）。
CANON_ROLE = {"power_kw": "power", "wind_ms": "wind"}


def _role_from_plan(plan: QueryPlan, fallback: list[str]) -> list[str]:
    """从用户点名的测点推断"想要哪一类测点"。"""
    roles = []
    for c in plan.columns:
        r = CANON_ROLE.get(c) or schema.role_of(c)
        if r not in roles:
            roles.append(r)
    return roles or fallback


def _pick_for_frame(plan: QueryPlan, fr: loader.Frame, roles: list[str]) -> list[str]:
    """按"角色"在指定机组里挑出对应的实际列名。

    跨机组排名/对比必须走这条路径：先说"我要功率"，
    再由每台机组各自决定它的功率列叫什么。
    """
    out: list[str] = []
    for role in roles:
        canon = f"{role}_kw" if role == "power" else ("wind_ms" if role == "wind" else None)
        if canon and canon in fr.df.columns:
            out.append(canon)
            continue
        cand = fr.cols_by_role(role)
        if role == "power":
            # 功率类列名很杂（最大/最小/平均/设定/限功率），
            # 优先取"平均"口径，其次取不带"最大/最小/限/设定"的
            pref = [c for c in cand if "平均" in c]
            if not pref:
                pref = [c for c in cand
                        if not re.search(r"最大|最小|限功率|设定|无功|因数|发电量|耗电量", c)]
            cand = pref or cand
        if cand:
            out.append(cand[0])
    return _dedup(out)


def execute(plan: QueryPlan, frame: loader.Frame,
            report: Any | None = None) -> QueryResult:
    """按计划执行查询，返回结果表 + 自然语言结论 + 图配置。"""
    df = frame.df
    if report is not None:
        df = report.clean      # 用清洗后的数据（哨兵值已置 NaN）

    if plan.timerange and plan.timerange.ok:
        df = plan.timerange.apply(df)

    notes: list[str] = []
    if df.empty:
        return QueryResult(
            plan=plan, table=pd.DataFrame(),
            answer=f"在指定时间范围内没有数据（{frame.label}）。",
            notes=["请放宽时间范围，或确认该机组在此区间内是否有采集记录"],
        )

    cols = _core_columns(frame, plan.columns)
    cols = [c for c in cols if c in df.columns]
    if not cols:
        return QueryResult(plan=plan, table=pd.DataFrame(),
                           answer="没有找到匹配的测点。",
                           notes=[f"该机组可用测点：{'、'.join(frame.numeric_cols[:15])}…"])

    intent = plan.intent

    # ── 清单类 ──────────────────────────────────────────────────────────────
    if intent == "list":
        rows = []
        dead = set(report.dead_columns()) if report is not None else set()
        for c in frame.numeric_cols:
            if c in ("power_kw", "wind_ms"):
                continue
            role = schema.role_of(c)
            s = pd.to_numeric(df[c], errors="coerce")
            rows.append({
                "测点": c,
                "角色": schema.ROLE_LABEL[role],
                "单位": schema.ROLE_UNIT.get(role, ""),
                "有效点数": int(s.notna().sum()),
                "中位值": round(float(s.median()), 3) if s.notna().any() else None,
                "状态": "死通道" if c in dead else "正常",
            })
        table = pd.DataFrame(rows)
        return QueryResult(
            plan=plan, table=table,
            answer=f"{frame.label} 共有 {len(table)} 个测点，其中 "
                   f"{int((table['状态'] == '死通道').sum())} 个为死通道。",
            notes=[f"数据范围 {frame.t0} ~ {frame.t1}"],
        )

    # ── 质量类 ──────────────────────────────────────────────────────────────
    if intent == "quality":
        if report is None:
            from . import quality as _q
            report = _q.audit(frame)
        table = report.issue_table()
        return QueryResult(
            plan=plan, table=table,
            answer=f"{frame.label} 数据可用性评分 {report.score():.1f} 分，"
                   f"共发现 {len(report.issues)} 项问题"
                   f"（严重 {len(report.by_severity('严重'))}、"
                   f"警告 {len(report.by_severity('警告'))}、"
                   f"提示 {len(report.by_severity('提示'))}）。",
            notes=["可用性评分 = 数据完整度 x (0.7 + 0.3 x 测点可用率)"],
        )

    # ── 相关类 ──────────────────────────────────────────────────────────────
    if intent == "corr":
        # 相关性分析的对象是"整机所有测点"，不是用户点名的两三个测点，
        # 否则算不出"谁和功率最相关"。所以这里改用全量数值列。
        allcols = [c for c in frame.numeric_cols if c not in ("power_kw", "wind_ms")]
        allcols = ["power_kw"] + allcols if "power_kw" in frame.numeric_cols else allcols
        sub = df[allcols].apply(pd.to_numeric, errors="coerce")
        sub = sub.loc[:, sub.notna().sum() > len(sub) * 0.3]
        sub = sub.dropna(how="all")
        if len(sub) < 10 or sub.shape[1] < 2:
            return QueryResult(plan=plan, table=pd.DataFrame(),
                               answer="有效样本或可用测点不足，无法计算相关性。",
                               notes=["相关性分析需要至少 2 个测点、10 个有效样本"])
        corr = sub.corr(method="spearman")
        target = "power_kw" if "power_kw" in corr.columns else corr.columns[0]
        s = corr[target].drop(labels=[target], errors="ignore").dropna()
        s = s.reindex(s.abs().sort_values(ascending=False).index)
        table = pd.DataFrame({
            "测点": list(s.index),
            "与目标相关系数": [round(float(v), 3) for v in s.values],
            "强度": [_corr_strength(abs(float(v))) for v in s.values],
        })
        top = table.head(3)
        desc = "、".join(f"{r['测点']}({r['与目标相关系数']:+.2f})"
                        for _, r in top.iterrows())
        tgt_cn = "有功功率" if target == "power_kw" else target
        return QueryResult(
            plan=plan, table=table,
            answer=f"与{tgt_cn}相关性最强的测点依次为：{desc}。",
            chart={"kind": "bar", "x": "测点", "y": "与目标相关系数", "data": table},
            notes=[f"采用 Spearman 秩相关，样本 {len(sub)} 个、测点 {sub.shape[1]} 个；"
                   f"|r|>0.7 强相关，0.4~0.7 中等，<0.4 弱"],
        )

    # ── 趋势类 ──────────────────────────────────────────────────────────────
    if intent == "trend" or plan.groupby in ("hour", "day", "month"):
        freq = GROUP_FREQ.get(plan.groupby) if plan.groupby in GROUP_FREQ else None
        if freq is None:
            # 自动选：跨度 < 2 天用小时，< 90 天用日，否则用月
            hrs = (df.index.max() - df.index.min()).total_seconds() / 3600
            freq = "h" if hrs <= 48 else ("D" if hrs <= 2160 else "MS")
        agg = AGG_FUNC.get(plan.agg, "mean")
        res = df[cols].apply(pd.to_numeric, errors="coerce").resample(freq).agg(agg)
        res = res.dropna(how="all")
        table = res.reset_index().rename(columns={"index": "时间"})
        table.columns = ["时间"] + [f"{c}_{AGG_CN.get(plan.agg, plan.agg)}" for c in cols]
        unit = "（%s 粒度）" % {"h": "小时", "D": "天", "MS": "月"}[freq]
        return QueryResult(
            plan=plan, table=table,
            answer=f"{frame.label} 共 {len(table)} 个时间点{unit}，"
                   f"涉及测点：{'、'.join(cols[:4])}。",
            chart={"kind": "line", "x": table.columns[0],
                   "y": list(table.columns[1:]), "data": table},
            notes=[f"聚合方式：{AGG_CN.get(plan.agg, plan.agg)}"],
        )

    # ── 极值 / 排名类 ───────────────────────────────────────────────────────
    if intent == "extreme":
        # 跨机组排名：仅当问句没有明确点名某台机组时
        if not plan.turbine_explicit:
            roles = _role_from_plan(plan, ["power"])
            # 排名只按一个指标比，否则不同机组测点名不同无法成表
            metric_role = roles[0]
            rows = []
            for lab, fr in loader.load_all().items():
                if plan.farm_explicit and fr.spec.key != plan.farm:
                    continue
                d = fr.df
                if plan.timerange and plan.timerange.ok:
                    d = plan.timerange.apply(d)
                if report is not None and fr.label == frame.label:
                    d = report.clean
                cand = _pick_for_frame(plan, fr, [metric_role])
                c = cand[0] if cand else None
                if c is None or c not in d.columns:
                    continue
                s = pd.to_numeric(d[c], errors="coerce")
                if s.notna().sum() == 0:
                    continue
                rows.append({
                    "机组": lab,
                    "测点": c,
                    AGG_CN[plan.agg]: round(float(s.agg(AGG_FUNC[plan.agg])), 2),
                })
            table = pd.DataFrame(rows)
            if table.empty:
                return QueryResult(plan=plan, table=table, answer="没有可用于排名的数据。")
            valcol = table.columns[-1]
            table = table.sort_values(valcol, ascending=(plan.direction == "asc"))
            table = table.head(plan.top_n).reset_index(drop=True)
            best = table.iloc[0]
            rolename = schema.ROLE_LABEL.get(metric_role, metric_role)
            return QueryResult(
                plan=plan, table=table,
                answer=f"按{AGG_CN[plan.agg]}{rolename}排序，"
                       f"{'最高' if plan.direction == 'desc' else '最低'}的是 "
                       f"{best['机组']}（{best[valcol]:.2f}）。",
                chart={"kind": "bar", "x": "机组", "y": valcol, "data": table},
                notes=[f"各机组该指标的原始列名为："
                       + "；".join(f"{r['机组']}={r['测点']}" for _, r in table.iterrows()),
                       "跨机组比较时各机组的测点命名不同，此处按测点角色统一取用"],
            )

        # 单机组内的时间极值
        col = cols[0]
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if s.empty:
            return QueryResult(plan=plan, table=pd.DataFrame(), answer=f"{col} 无有效数据。")
        if plan.direction == "desc":
            idx = s.nlargest(min(plan.top_n, len(s))).index
        else:
            idx = s.nsmallest(min(plan.top_n, len(s))).index
        table = pd.DataFrame({"时间": idx, col: [round(float(v), 3) for v in s.loc[idx]]})
        table = table.sort_values(col, ascending=(plan.direction == "asc")).reset_index(drop=True)
        head = table.iloc[0]
        return QueryResult(
            plan=plan, table=table,
            answer=f"{frame.label} 的 {col} "
                   f"{'最大' if plan.direction == 'desc' else '最小'}值为 "
                   f"{head[col]:.3f}，出现在 {head['时间']}。",
            chart={"kind": "line", "x": "时间", "y": [col],
                   "data": pd.DataFrame({"时间": df.index,
                                         col: pd.to_numeric(df[col], errors="coerce")})},
            notes=[f"共取 {len(table)} 个极值点"],
        )

    # ── 对比类 ──────────────────────────────────────────────────────────────
    if intent == "compare":
        # 对比只有在"明确点名了单台机组"时才限制范围，否则遍历全部机组。
        # 否则"对比三个风电场的功率表现"会被解析出的默认机组卡死成一个。
        only = frame.label if plan.turbine_explicit else None
        roles = _role_from_plan(plan, ["power"])

        rows = []
        for lab, fr in loader.load_all().items():
            if only and fr.label != only:
                continue
            if only is None and plan.farm_explicit and fr.spec.key != plan.farm:
                continue
            d = fr.df
            if plan.timerange and plan.timerange.ok:
                d = plan.timerange.apply(d)
            if report is not None and fr.label == frame.label:
                d = report.clean
            # 每台机组按角色取自己的列名
            picked = _pick_for_frame(plan, fr, roles)
            for c in picked:
                if c not in d.columns:
                    continue
                s = pd.to_numeric(d[c], errors="coerce")
                if s.notna().sum() == 0:
                    continue
                rows.append({
                    "机组": lab,
                    "角色": schema.ROLE_LABEL.get(schema.role_of(c), "其他")
                            if c not in CANON_ROLE else
                            ("功率电量" if c == "power_kw" else "风速风向"),
                    "测点": c,
                    "均值": round(float(s.mean()), 3),
                    "最大": round(float(s.max()), 3),
                    "最小": round(float(s.min()), 3),
                    "标准差": round(float(s.std()), 3),
                    "有效点数": int(s.notna().sum()),
                })
        table = pd.DataFrame(rows)
        if table.empty:
            return QueryResult(plan=plan, table=table, answer="没有可对比的数据。")

        pc = table[table["测点"] == "power_kw"]
        if not pc.empty:
            best = pc.loc[pc["均值"].idxmax()]
            answer = (f"对比了 {pc['机组'].nunique()} 台机组的有功功率："
                      f"均值最高的是 {best['机组']}（{best['均值']:.1f} kW）。")
            chart = {"kind": "bar", "x": "机组", "y": "均值", "data": pc}
        else:
            answer = (f"对比了 {table['机组'].nunique()} 台机组、"
                      f"{table['测点'].nunique()} 个测点。")
            chart = {"kind": "bar", "x": "机组", "y": "均值", "data": table}

        return QueryResult(
            plan=plan, table=table, answer=answer, chart=chart,
            notes=["功率已统一换算为 kW；江西原始数据为 W，已按 1/1000 折算",
                   "各机组时空覆盖不同（海风 9 个月、三门峡 2x3 天、江西 2 小时），"
                   "均值对比仅供参考"],
        )

    # ── 默认：统计类 ────────────────────────────────────────────────────────
    rows = []
    for c in cols:
        s = pd.to_numeric(df[c], errors="coerce")
        if s.notna().sum() == 0:
            rows.append({"测点": c, "有效点数": 0, "缺失率": "100%",
                         "均值": None, "中位": None, "最大": None,
                         "最小": None, "标准差": None})
            continue
        rows.append({
            "测点": c,
            "有效点数": int(s.notna().sum()),
            "缺失率": f"{s.isna().mean() * 100:.1f}%",
            "均值": round(float(s.mean()), 3),
            "中位": round(float(s.median()), 3),
            "最大": round(float(s.max()), 3),
            "最小": round(float(s.min()), 3),
            "标准差": round(float(s.std()), 3),
        })
    table = pd.DataFrame(rows)

    tr_txt = plan.timerange.label() if plan.timerange and plan.timerange.ok else "全部时段"
    main = table.iloc[0]
    if main["有效点数"] == 0:
        answer = f"{frame.label} 在 {tr_txt} 内 {main['测点']} 无有效数据。"
    else:
        answer = (f"{frame.label} 在 {tr_txt} 内，{main['测点']} 的"
                  f"均值为 {main['均值']}、中位数 {main['中位']}、"
                  f"范围 {main['最小']} ~ {main['最大']}（{main['有效点数']} 个有效点）。")

    # 全零通道是数据缺陷，不是"功率为 0"这个业务事实，必须显式提示
    warn: list[str] = []
    for _, r in table.iterrows():
        if r["有效点数"] and r["最大"] is not None and r["最小"] is not None \
                and float(r["最大"]) == 0.0 and float(r["最小"]) == 0.0:
            warn.append(r["测点"])
    if warn:
        notes_extra = [f"注意：{'、'.join(warn)} 在该时段内恒为 0，"
                       f"属于测点未接入或采集异常，不应解读为设备真实出力为 0"]
    else:
        notes_extra = []

    return QueryResult(
        plan=plan, table=table, answer=answer,
        chart={"kind": "line", "x": "时间", "y": cols,
               "data": df[cols].apply(pd.to_numeric, errors="coerce").reset_index()
                      .rename(columns={"index": "时间"})},
        notes=[f"时间范围：{tr_txt}", "缺失率已剔除哨兵值（如 -40 / 300）"] + notes_extra,
    )


def _corr_strength(r: float) -> str:
    if r >= 0.7:
        return "强"
    if r >= 0.4:
        return "中等"
    if r >= 0.2:
        return "弱"
    return "几乎无关"


# ─────────────────────────────────────────────────────────────────────────────
# 一站式入口
# ─────────────────────────────────────────────────────────────────────────────

class QueryNotUnderstood(ValueError):
    """输入无法被识别成一句运维数据查询。

    继承 ValueError，调用方若只捕获 ValueError 也能兜住。
    单独定义是为了让 UI 能区分"没看懂问题"和"数据/执行出错"，
    分别给出不同的提示。
    """

    def __init__(self, text: str, hint: str = ""):
        self.text = text
        self.hint = hint
        super().__init__(hint or f"没能理解这个问题：{text}")


def ask(text: str, *, farm: str | None = None, turbine: str | None = None) -> QueryResult:
    """对一句话查询做解析 + 执行。

    无法识别成运维查询时抛 QueryNotUnderstood，而不是套用默认值硬答。
    """
    text = (text or "").strip()
    if not text:
        raise ValueError("请先输入查询内容")

    # 记录调用方是否显式指定了范围（UI 侧边栏选风场/机组时会有值）。
    # 显式指定意味着"用户已经表明了要看哪份数据"，即使问句本身很含糊，
    # 也不该当作"没看懂"拒绝 —— 那种情况走默认测点是有意义的。
    caller_specified = farm is not None or turbine is not None

    # 先用问句定位机组，问句里没有再用参数
    f2, t2, f_exp, t_exp = resolve_turbine(text, farm)
    farm = f2 or farm
    turbine = t2 or turbine

    # 问句里没指定机组时，默认取第一个（通常是三门峡·上渠12号）
    if farm is None:
        farm = schema.farm_keys()[0]
    if turbine is None:
        turbine = schema.turbine_keys(farm)[0]

    frame = loader.load(farm, turbine)

    # 可识别性检查：必须在拿到 frame 之后（要查测点列），
    # 但在 parse 之前 —— 避免把"什么???"解析成一个合法的统计计划。
    if not is_recognizable(text, frame) and not caller_specified:
        raise QueryNotUnderstood(text, _not_understood_hint(text))

    plan = parse(text, frame)
    plan.farm, plan.turbine = farm, turbine
    plan.farm_explicit = f_exp or bool(plan.farm_explicit)
    plan.turbine_explicit = t_exp or bool(plan.turbine_explicit)

    from . import quality as _q
    report = _q.audit(frame)
    return execute(plan, frame, report)


def _not_understood_hint(text: str) -> str:
    """给"没看懂"配一条能立刻照做的提示。"""
    sample = "、".join(f"「{e}」" for e in EXAMPLES[:3])
    return (
        f"没能把「{text}」识别成一句运维数据查询。\n"
        f"请至少说明要看什么——机组、测点、时间或统计方式，四者有其一即可。\n"
        f"例如：{sample}"
    )



# ─────────────────────────────────────────────────────────────────────────────
# 示例问句（UI / README 用）
# ─────────────────────────────────────────────────────────────────────────────

EXAMPLES = [
    "三门峡上渠12号2025年6月的有功功率均值是多少？",
    "海风7号机组2025年10月的平均风速和功率",
    "海风1号最近7天的机舱温度趋势",
    "江西A01的齿轮箱油槽温度统计",
    "哪个机组功率最高？前3名",
    "海风7号功率最大的是哪几个时刻",
    "三门峡的有功功率和风速相关性如何",
    "海风7号数据质量怎么样？有哪些死通道",
    "对比三个风电场的功率表现",
    "列出海风1号所有测点",
    "江西A02发电机轴承A温度逐小时变化",
    "上渠12号2026年6月10日到12日的齿轮箱油温",
]


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    from . import quality as _q

    print("### 示例问句自测")
    for q in EXAMPLES:
        print("-" * 78)
        print("Q:", q)
        try:
            r = ask(q)
            print("  计划:", r.plan.describe())
            print("  回答:", r.answer)
            if not r.table.empty:
                print("  结果表:", r.table.shape,
                      "|", list(r.table.columns)[:6])
        except Exception as exc:  # noqa: BLE001
            print("  [失败]", type(exc).__name__, exc)
