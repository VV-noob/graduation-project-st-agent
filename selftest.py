# -*- coding: utf-8 -*-
"""端到端自检：不依赖 Streamlit 界面，直接验证四个核心功能的输出。

用法：
    cd 风电
    python selftest.py
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

sys.stdout.reconfigure(encoding="utf-8")

PASS, FAIL = [], []


def check(name: str, fn):
    print("=" * 78)
    print(f"[{name}]")
    try:
        msg = fn()
        PASS.append(name)
        if msg:
            print(msg)
    except Exception as exc:  # noqa: BLE001
        FAIL.append((name, exc))
        print(f"  FAILED: {type(exc).__name__}: {exc}")
        traceback.print_exc(limit=3)


def t_loader():
    from wf import loader, schema
    frames = loader.load_all()
    assert len(frames) == 5, f"应有 5 台机组，实际 {len(frames)}"
    for lab, fr in frames.items():
        assert fr.n_rows > 1000, f"{lab} 行数异常 {fr.n_rows}"
        assert "power_kw" in fr.df.columns
        assert "wind_ms" in fr.df.columns
    lines = [f"  {lab:16s} {fr.n_rows:6d} 行 x {fr.df.shape[1]:3d} 列  "
             f"步长 {fr.step_min:.2f} 分  段数 {fr.n_segments}"
             for lab, fr in frames.items()]
    return "\n".join(lines)


def t_quality():
    from wf import quality
    tab = quality.cross_farm_summary()
    assert len(tab) == 5
    for _, r in tab.iterrows():
        assert 0 <= r["可用性评分"] <= 100
    return tab.to_string(index=False)


def t_query():
    from wf import query
    ok = 0
    msgs = []
    for q in query.EXAMPLES:
        r = query.ask(q)
        assert isinstance(r.answer, str) and r.answer
        ok += 1
        msgs.append(f"  Q: {q}\n     -> {r.answer[:80]}")
    assert ok == len(query.EXAMPLES)
    return "\n".join(msgs)


def t_forecast():
    from wf import forecast
    out = []
    for h in (1, 6, 36):
        r = forecast.run("海风", "1号", horizon=h)
        assert len(r.metrics) >= 2, "指标表应至少含基线与一个模型"
        assert not r.pred.empty
        b = r.metrics[r.metrics["模型"] == forecast.BASELINE_NAME]
        assert not b.empty, "缺少持久性基线"
        out.append(f"  horizon={h:3d} 步: 最优={r.best:12s} "
                   f"RMSE={r.metrics[r.metrics['模型'] == r.best].iloc[0]['RMSE']:8.1f}  "
                   f"基线RMSE={b.iloc[0]['RMSE']:8.1f}")
    return "\n".join(out)


def t_alarm():
    from wf import alarm
    out = []
    for lab in ["三门峡·上渠12号", "江西·A01", "海风·1号", "海风·7号"]:
        k, t = lab.split("·")
        r = alarm.run(k, t)
        assert r.health_score() >= 0
        out.append(f"  {lab:16s} {len(r.alarms):5d} 条  健康度 {r.health_score():5.1f}")
    return "\n".join(out)


def t_kb():
    from wf import kb
    out = []
    for q in ["齿轮箱油温太高", "发电机绕组温度报警", "振动大", "数据里出现-40"]:
        a = kb.ask(q, farm="海风", turbine="7号", top_k=1)
        assert a.has_answer(), f"「{q}」无匹配"
        out.append(f"  Q: {q:16s} -> {a.articles[0][0].title}"
                   f"（联动 {len(a.linkage)} 组数据）")
    return "\n".join(out)


def t_power_curve():
    from wf import forecast, loader, quality
    fr = loader.load("海风", "1号")
    rep = quality.audit(fr)
    pc = forecast.power_curve(fr, rep.clean)
    assert not pc.empty
    av = forecast.availability(rep.clean, fr.spec.cap_kw)
    assert "容量系数" in av
    return (f"  功率曲线 {len(pc)} 个风速分箱\n"
            f"  运行指标: {av}")


def main():
    check("1. 统一数据加载层", t_loader)
    check("2. 数据质量体检", t_quality)
    check("3. 自然语言查询", t_query)
    check("4. 功率预测", t_forecast)
    check("5. 异常预警", t_alarm)
    check("6. 维修问答", t_kb)
    check("7. 功率曲线与运行指标", t_power_curve)

    print()
    print("=" * 78)
    print(f"通过 {len(PASS)} 项，失败 {len(FAIL)} 项")
    if FAIL:
        for n, e in FAIL:
            print(f"  ✗ {n}: {type(e).__name__}: {e}")
        return 1
    print("全部通过 ✓")
    return 0


if __name__ == "__main__":
    sys.exit(main())
