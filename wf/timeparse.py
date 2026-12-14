# -*- coding: utf-8 -*-
"""时间解析：把"2025年10月""最近7天""6月10日到12日"这类说法变成时间区间。

只服务本项目的数据范围，不追求通用自然语言时间解析器的完备性，
但覆盖风电场运维场景里的常见问法。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd


@dataclass
class TimeRange:
    start: pd.Timestamp | None
    end: pd.Timestamp | None
    text: str = ""

    @property
    def ok(self) -> bool:
        return self.start is not None or self.end is not None

    def label(self) -> str:
        def f(x):
            return "-" if x is None else pd.Timestamp(x).strftime("%Y-%m-%d %H:%M")
        return f"{f(self.start)} ~ {f(self.end)}"

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df
        if self.start is not None:
            out = out[out.index >= self.start]
        if self.end is not None:
            out = out[out.index <= self.end]
        return out


_CN_NUM = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
           "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
           "十一": 11, "十二": 12}


def _num(tok: str) -> int | None:
    tok = tok.strip()
    if tok.isdigit():
        return int(tok)
    return _CN_NUM.get(tok)


def parse_time_range(text: str, ref: pd.DataFrame | pd.Series) -> TimeRange:
    """解析查询中的时间表达。

    ref 提供数据的实际起止时间，用于把"最近7天"锚定到数据末端
    （而不是今天——数据可能是一年前的）。
    """
    if isinstance(ref, pd.DataFrame):
        if len(ref.index) == 0:
            return TimeRange(None, None, text)
        t0, t1 = ref.index.min(), ref.index.max()
    else:
        if len(ref) == 0:
            return TimeRange(None, None, text)
        t0, t1 = ref.index.min(), ref.index.max()

    s = text.replace(" ", "")

    # 问句里一旦显式写了年份（"2026年6月10日"），后续所有日期解析都用它，
    # 否则 _pick_year 会按"数据里最早出现该月份"来猜，容易猜成另一个年份。
    m_year = re.search(r"(20\d{2})年", s)
    forced_year = int(m_year.group(1)) if m_year else None

    # ── 相对范围 ────────────────────────────────────────────────────────────
    m = re.search(r"(?:最近|近|过去|前)([0-9一二两三四五六七八九十]+)(天|日|周|星期|个月|小时)", s)
    if m:
        n = _num(m.group(1))
        unit = m.group(2)
        if n:
            hours = {"天": 24, "日": 24, "周": 168, "星期": 168,
                     "个月": 720, "小时": 1}[unit] * n
            return TimeRange(t1 - pd.Timedelta(hours=hours), t1, m.group(0))

    if re.search(r"全年|整年|所有|全部|整个", s):
        return TimeRange(t0, t1, "全部")

    # ── 日期区间（必须排在"月份"之前，否则"6月10日到12日"会被当成整月）──
    # 中文区间："6月10日到12日" / "6月10日-6月12日"
    m = re.search(r"([0-9]{1,2})月([0-9]{1,2})日?[到至\-~](?:([0-9]{1,2})月)?([0-9]{1,2})日?", s)
    if m:
        mon = int(m.group(1))
        d1 = int(m.group(2))
        mon2 = int(m.group(3)) if m.group(3) else mon
        d2 = int(m.group(4))
        year = forced_year or _pick_year(ref, t0, mon)
        try:
            start = pd.Timestamp(year=year, month=mon, day=d1)
            end = pd.Timestamp(year=year, month=mon2, day=d2) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
            if end >= start:
                return TimeRange(start, end, m.group(0))
        except ValueError:
            pass

    # ISO 区间
    iso = re.findall(r"(\d{4}-\d{1,2}-\d{1,2})", s)
    if len(iso) >= 2:
        a, b = pd.Timestamp(iso[0]), pd.Timestamp(iso[1])
        return TimeRange(a, b + pd.Timedelta(days=1) - pd.Timedelta(seconds=1),
                         f"{iso[0]}~{iso[1]}")
    if len(iso) == 1:
        a = pd.Timestamp(iso[0])
        return TimeRange(a, a + pd.Timedelta(days=1) - pd.Timedelta(seconds=1), iso[0])

    # ── 月份："2025年10月" / "10月" ─────────────────────────────────────────
    m = re.search(r"(?:(\d{4})年)?([0-9一二三四五六七八九十]{1,2})月(?:份)?", s)
    if m:
        year = int(m.group(1)) if m.group(1) else None
        mon = _num(m.group(2))
        if mon and 1 <= mon <= 12:
            if year is None:
                year = forced_year or _pick_year(ref, t0, mon)
            start = pd.Timestamp(year=year, month=mon, day=1)
            end = start + pd.offsets.MonthEnd(0) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
            return TimeRange(start, end, m.group(0))

    # ── 单个日期："6月10日" / "10日" ────────────────────────────────────────
    m = re.search(r"([0-9]{1,2})月([0-9]{1,2})日", s)
    if m:
        mon, day = int(m.group(1)), int(m.group(2))
        year = forced_year or _pick_year(ref, t0, mon)
        try:
            start = pd.Timestamp(year=year, month=mon, day=day)
            return TimeRange(start, start + pd.Timedelta(days=1) - pd.Timedelta(seconds=1), m.group(0))
        except ValueError:
            pass

    # ── 年份 ────────────────────────────────────────────────────────────────
    m = re.search(r"(20\d{2})年?", s)
    if m:
        year = int(m.group(1))
        start = pd.Timestamp(year=year, month=1, day=1)
        end = pd.Timestamp(year=year, month=12, day=31, hour=23, minute=59, second=59)
        return TimeRange(start, end, m.group(0))

    return TimeRange(None, None, "")


def _month_has(df: pd.DataFrame, year: int, month: int) -> bool:
    try:
        sub = df.loc[f"{year}-{month:02d}"]
        return len(sub) > 0
    except KeyError:
        return False


def _pick_year(df: pd.DataFrame, t0: pd.Timestamp, month: int) -> int:
    """给定月份、未指定年份时，挑数据里真实存在的那个年份。

    三门峡同时有 2025-06 和 2026-06 的数据，若不指定年份，
    取较早的那个（与"上渠12号2025年6月"的习惯一致）。
    """
    years = sorted({t.year for t in (df.index.min(), df.index.max())})
    hit = [y for y in years if _month_has(df, y, month)]
    if hit:
        return hit[0]
    return t0.year


def humanize(td: pd.Timedelta) -> str:
    secs = abs(td.total_seconds())
    if secs < 120:
        return f"{secs:.0f} 秒"
    if secs < 7200:
        return f"{secs / 60:.0f} 分钟"
    if secs < 172800:
        return f"{secs / 3600:.1f} 小时"
    return f"{secs / 86400:.1f} 天"
