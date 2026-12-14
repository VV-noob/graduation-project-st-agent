# -*- coding: utf-8 -*-
"""风电场运维数据智能体 —— Streamlit 界面。

五个页签：
    📊 数据总览   —— 机组清单、质量体检、跨场对比
    💬 智能查询   —— 自然语言 -> 查询计划 -> 结果表 + 图 + 结论
    📈 功率预测   —— 多模型对比、时序切分、技能分
    🚨 异常预警   —— 阈值/趋势/残差/停机，按测点聚合
    🔧 维修问答   —— 知识条目 + 本机组实测数据联动

启动：
    cd 风电
    python -m streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# 允许直接 `streamlit run app.py`（此时 __file__ 在 sys.path 里）
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from wf import alarm as wf_alarm
from wf import forecast as wf_forecast
from wf import kb as wf_kb
from wf import loader, quality, query as wf_query, schema


# ─────────────────────────────────────────────────────────────────────────────
# 页面配置
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="风电场运维数据智能体",
    page_icon="🌬️",
    layout="wide",
)

PLOT_CFG = {"displayModeBar": False}


# ─────────────────────────────────────────────────────────────────────────────
# 缓存包装（Streamlit 的 cache 需要可哈希参数，这里统一转成基本类型）
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def cached_inventory() -> pd.DataFrame:
    return loader.inventories()


@st.cache_data(show_spinner=False)
def cached_quality_summary() -> pd.DataFrame:
    return quality.cross_farm_summary()


@st.cache_data(show_spinner=False)
def cached_issues(farm: str, turbine: str) -> pd.DataFrame:
    rep = quality.audit(loader.load(farm, turbine))
    return rep.issue_table()


@st.cache_data(show_spinner=False)
def cached_quality_score(farm: str, turbine: str) -> tuple[float, int, float]:
    rep = quality.audit(loader.load(farm, turbine))
    return rep.score(), len(rep.issues), rep.coverage()


@st.cache_data(show_spinner=False)
def cached_alarm_summary(farm: str, turbine: str) -> dict:
    rep = wf_alarm.run(farm, turbine)
    return {
        "summary": rep.summary_text(),
        "kind": rep.count_by("kind"),
        "sev": rep.severity_counts(),
        "health": rep.health_score(),
        "n": len(rep.alarms),
    }


@st.cache_data(show_spinner=False)
def cached_alarm_tables(farm: str, turbine: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rep = wf_alarm.run(farm, turbine)
    return rep.table(), rep.point_summary(20)


@st.cache_data(show_spinner=False)
def cached_forecast(farm: str, turbine: str, horizon: int,
                    running_only: bool) -> dict:
    r = wf_forecast.run(farm, turbine, horizon=horizon,
                        running_only=running_only)
    return {
        "summary": r.summary_text(),
        "metrics": r.metrics,
        "pred": r.pred,
        "importance": r.importance,
        "notes": r.notes,
        "best": r.best,
    }


@st.cache_data(show_spinner=False)
def cached_series(farm: str, turbine: str, cols: tuple[str, ...],
                  max_points: int = 3000) -> pd.DataFrame:
    """取清洗后的时序，用于画图（自动降采样）。"""
    fr = loader.load(farm, turbine)
    rep = quality.audit(fr)
    df = rep.clean
    keep = [c for c in cols if c in df.columns]
    if not keep:
        return pd.DataFrame()
    out = df[keep].copy()
    if len(out) > max_points:
        step = max(1, len(out) // max_points)
        out = out.iloc[::step]
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 通用组件
# ─────────────────────────────────────────────────────────────────────────────

def turbine_picker(key_prefix: str) -> tuple[str, str]:
    """风场 + 机组选择器。"""
    farms = schema.farm_keys()
    c1, c2 = st.columns(2)
    with c1:
        farm = st.selectbox("风场", farms, key=f"{key_prefix}_farm")
    with c2:
        turbines = schema.turbine_keys(farm)
        turb = st.selectbox("机组", turbines, key=f"{key_prefix}_turb")
    return farm, turb


def line_chart(df: pd.DataFrame, cols: list[str], title: str,
               height: int = 380) -> go.Figure:
    fig = go.Figure()
    for c in cols:
        if c not in df.columns:
            continue
        fig.add_trace(go.Scatter(
            x=df.index, y=pd.to_numeric(df[c], errors="coerce"),
            mode="lines", name=c, line={"width": 1.4},
        ))
    fig.update_layout(
        title=title, height=height,
        margin={"l": 10, "r": 10, "t": 40, "b": 10},
        legend={"orientation": "h", "y": -0.18},
        hovermode="x unified",
    )
    return fig


def bar_chart(df: pd.DataFrame, x: str, y: str, title: str,
              height: int = 380) -> go.Figure:
    fig = go.Figure(go.Bar(x=df[x], y=df[y]))
    fig.update_layout(
        title=title, height=height,
        margin={"l": 10, "r": 10, "t": 40, "b": 10},
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 侧边栏
# ─────────────────────────────────────────────────────────────────────────────

st.sidebar.title("🌬️ 风电场运维数据智能体")
st.sidebar.caption("智能查询 · 功率预测 · 异常预警 · 维修问答")

page = st.sidebar.radio(
    "功能",
    ["📊 数据总览", "💬 智能查询", "📈 功率预测", "🚨 异常预警", "🔧 维修问答"],
    label_visibility="collapsed",
)

st.sidebar.divider()
st.sidebar.markdown("**数据源**")
for k, spec in schema.FARMS.items():
    n_files = sum(len(v) for v in spec.turbines.values())
    st.sidebar.markdown(f"- **{k}**：{len(spec.turbines)} 机组 / {n_files} 文件")
st.sidebar.caption(f"根目录：`{schema.DATA_DIR}`")

st.sidebar.divider()
st.sidebar.caption(
    "本工具面向风电场运维数据，"
    "所有阈值与经验值为行业通用参考，"
    "实际处置须以设备厂家手册为准。"
)


# ═════════════════════════════════════════════════════════════════════════════
# 页面 1：数据总览
# ═════════════════════════════════════════════════════════════════════════════

if page == "📊 数据总览":
    st.title("📊 数据总览与质量体检")

    st.markdown(
        "三份风电场数据格式、采样率、时间跨度完全不同："
        "三门峡是 1 分钟 xlsx（98 列）、江西是 1 秒 GBK CSV（18 列）、"
        "海风是 10 分钟 GBK CSV（按测点拆成 5 个文件）。"
        "统一数据层把它们规范成同一套接口后再做分析。"
    )

    with st.spinner("加载机组清单…"):
        inv = cached_inventory()

    st.subheader("机组清单")
    st.dataframe(inv, use_container_width=True, hide_index=True)

    st.subheader("数据质量体检")
    st.markdown(
        "可用性评分 = 数据完整度 × (0.7 + 0.3 × 测点可用率)。"
        "完整度反映采集可靠性，测点可用率反映仪表配置水平——"
        "死通道多不等于数据不可用（三门峡 96 个通道里 20 个恒为 0，"
        "但功率/风速/温度等核心通道完整）。"
    )
    with st.spinner("执行质量体检…"):
        qs = cached_quality_summary()
    st.dataframe(qs, use_container_width=True, hide_index=True)

    st.subheader("逐机组问题明细")
    farm, turb = turbine_picker("q")
    score, n_issue, cov = cached_quality_score(farm, turb)

    m1, m2, m3 = st.columns(3)
    m1.metric("可用性评分", f"{score:.1f}")
    m2.metric("发现问题", f"{n_issue} 项")
    m3.metric("数据完整度", f"{cov * 100:.1f}%")

    issues = cached_issues(farm, turb)
    if issues.empty:
        st.success("未发现数据质量问题。")
    else:
        sev = st.multiselect("按严重度筛选", ["严重", "警告", "提示"],
                             default=["严重", "警告"])
        show = issues[issues["严重度"].isin(sev)] if sev else issues
        st.dataframe(show, use_container_width=True, hide_index=True, height=420)

    # 功率曲线（物理视角）
    st.subheader("实测功率曲线")
    st.caption(
        "按风速分箱统计平均功率。曲线形状直接反映机组气动性能："
        "若某风速段明显低于理论值，说明存在叶片污染、变桨偏差或降容。"
    )
    fr = loader.load(farm, turb)
    rep = quality.audit(fr)
    pc = wf_forecast.power_curve(fr, rep.clean, bins=20)
    if not pc.empty:
        pc2 = pc[pc["样本数"] >= 3]
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=pc2["风速区间"], y=pc2["平均功率"], mode="lines+markers",
            name="实测平均功率",
        ))
        fig.add_hline(y=fr.spec.cap_kw, line_dash="dash",
                      annotation_text=f"铭牌容量 {fr.spec.cap_kw:.0f} kW")
        fig.update_layout(
            height=380, margin={"l": 10, "r": 10, "t": 30, "b": 10},
            xaxis_title="风速区间 (m/s)", yaxis_title="平均功率 (kW)",
        )
        st.plotly_chart(fig, use_container_width=True, config=PLOT_CFG)
        st.dataframe(pc2, use_container_width=True, hide_index=True)
    else:
        st.info("该机组风速或功率数据不足，无法绘制功率曲线。")


# ═════════════════════════════════════════════════════════════════════════════
# 页面 2：智能查询
# ═════════════════════════════════════════════════════════════════════════════

elif page == "💬 智能查询":
    st.title("💬 自然语言智能查询")

    st.markdown(
        "输入一句中文问题，系统解析成**可复现的结构化查询计划**再执行："
        "意图识别 → 实体抽取（机组/时间/测点/聚合）→ pandas 执行。"
        "不用 LLM 写代码，所以同样的问句永远得到同样的结果，"
        "且查询路径完全可审计。"
    )

    c1, c2 = st.columns([3, 1])
    with c1:
        q = st.text_input(
            "问题",
            value="上渠12号2025年6月的有功功率均值是多少？",
            key="q_input",
        )
    with c2:
        st.write("")
        st.write("")
        run_q = st.button("查询", type="primary", use_container_width=True)

    st.caption("示例问句（点击填入）：")
    cols = st.columns(3)
    for i, ex in enumerate(wf_query.EXAMPLES[:9]):
        if cols[i % 3].button(ex, key=f"ex_{i}", use_container_width=True):
            q = ex
            run_q = True

    if run_q and q.strip():
        with st.spinner("解析并执行查询…"):
            try:
                res = wf_query.ask(q)
            except wf_query.QueryNotUnderstood as exc:
                # 没看懂问题：给提示和示例，不输出任何数字。
                # 之前这里会静默套用"默认机组 + 全部时段 + 平均功率"，
                # 导致"什么???"也返回一个看起来很确定的均值，属严重误导。
                st.warning(exc.hint or str(exc))
                st.caption("以下问句可以直接点用：")
                ex_cols = st.columns(3)
                if "ex_rows" not in st.session_state:
                    st.session_state["ex_rows"] = 0
                for i, ex in enumerate(wf_query.EXAMPLES[3:9]):
                    if ex_cols[i % 3].button(ex, key=f"exhint_{i}",
                                             use_container_width=True):
                        st.session_state["q_input"] = ex
                        st.session_state["ex_rows"] += 1
                        st.rerun()
                st.stop()
            except Exception as exc:  # noqa: BLE001
                st.error(f"查询失败：{type(exc).__name__}: {exc}")
                st.stop()

        st.success(res.answer)

        with st.expander("查询计划（可审计）", expanded=False):
            plan = res.plan
            st.json(plan.as_dict())
            st.caption(plan.describe())

        if res.chart and res.chart.get("data") is not None:
            data = res.chart["data"]
            if not data.empty:
                kind = res.chart.get("kind")
                if kind == "bar":
                    fig = bar_chart(data, res.chart["x"], res.chart["y"],
                                    "查询结果")
                else:
                    xcol = res.chart["x"]
                    ycols = [c for c in res.chart["y"] if c in data.columns]
                    if xcol in data.columns and ycols:
                        d = data.set_index(xcol)
                        # 时间列可能是 object，转成 datetime 才能画好
                        try:
                            d.index = pd.to_datetime(d.index)
                        except (ValueError, TypeError):
                            pass
                        fig = line_chart(d, ycols, "查询结果")
                    else:
                        fig = None
                if fig is not None:
                    st.plotly_chart(fig, use_container_width=True, config=PLOT_CFG)

        st.subheader("结果表")
        st.dataframe(res.table, use_container_width=True, hide_index=True,
                     height=380)

        if res.notes:
            st.markdown("**说明**")
            for n in res.notes:
                st.markdown(f"- {n}")

        with st.expander("导出", expanded=False):
            csv = res.table.to_csv(index=False).encode("utf-8-sig")
            st.download_button("下载结果 CSV", csv,
                               file_name="query_result.csv", mime="text/csv")


# ═════════════════════════════════════════════════════════════════════════════
# 页面 3：功率预测
# ═════════════════════════════════════════════════════════════════════════════

elif page == "📈 功率预测":
    st.title("📈 超短期功率预测")

    st.markdown(
        "三个关键设计：**时序切分**（前 70% 训练、后 30% 测试，绝不打乱，"
        "避免未来信息泄漏）、**残差建模**（预测功率增量而非绝对值）、"
        "**持久性基线对照**（模型必须打过「保持当前功率不变」才有工程价值）。"
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        farm = st.selectbox("风场", schema.farm_keys(), key="f_farm",
                            index=schema.farm_keys().index("海风"))
    with c2:
        turb = st.selectbox("机组", schema.turbine_keys(farm), key="f_turb")
    with c3:
        horizon = st.number_input("预测步长（步）", min_value=1, max_value=144,
                                  value=6, step=1, key="f_h")

    fr = loader.load(farm, turb)
    step = fr.step_min or 10
    st.caption(
        f"该机组采样间隔 {step:g} 分钟，"
        f"预测 {horizon} 步 ≈ **{step * horizon / 60:.1f} 小时**后的功率。"
        f"（步长越大，模型相对基线的优势通常越明显。）"
    )

    running_only = st.checkbox(
        "仅用运行段建模（剔除停机）",
        value=False,
        help="停机由故障/检修/限电触发，不由气象条件决定，"
             "任何纯气象模型都无法预测。勾选后可单独考察"
             "模型在'设备正常发电'时的预测能力。",
    )

    if st.button("开始训练", type="primary"):
        with st.spinner("训练中（首次约需 1-2 分钟）…"):
            try:
                r = cached_forecast(farm, turb, int(horizon), running_only)
            except Exception as exc:  # noqa: BLE001
                st.error(f"训练失败：{type(exc).__name__}: {exc}")
                st.stop()

        st.success(r["summary"])

        st.subheader("模型指标对比")
        st.dataframe(r["metrics"], use_container_width=True, hide_index=True)
        st.caption(
            "**技能分** = (1 − 模型RMSE/基线RMSE) × 100%。"
            "> 0 表示优于持久性基线；< 0 表示不如直接沿用当前功率。"
        )

        st.subheader("预测 vs 实测")
        pred = r["pred"]
        if not pred.empty:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=pred["时间"], y=pred["实测"], mode="lines",
                name="实测", line={"width": 1.8, "color": "#222"},
            ))
            for c in pred.columns:
                if c in ("时间", "实测"):
                    continue
                fig.add_trace(go.Scatter(
                    x=pred["时间"], y=pred[c], mode="lines",
                    name=c, line={"width": 1.2},
                ))
            fig.update_layout(
                height=420, margin={"l": 10, "r": 10, "t": 30, "b": 10},
                legend={"orientation": "h", "y": -0.18},
                yaxis_title="功率 (kW)", hovermode="x unified",
            )
            st.plotly_chart(fig, use_container_width=True, config=PLOT_CFG)

        imp = r["importance"]
        if not imp.empty:
            st.subheader("特征重要性")
            top = imp.head(12)
            fig = go.Figure(go.Bar(x=top["重要性"], y=top["特征"],
                                   orientation="h"))
            fig.update_layout(
                height=max(300, 24 * len(top)),
                margin={"l": 10, "r": 10, "t": 30, "b": 10},
                yaxis={"autorange": "reversed"},
            )
            st.plotly_chart(fig, use_container_width=True, config=PLOT_CFG)
            st.caption(
                "风速立方（wind_cube）与当前功率的滞后项通常排在前列，"
                "这与风功率 P ∝ v³ 的物理规律一致。"
            )

        if r["notes"]:
            st.subheader("实验说明")
            for n in r["notes"]:
                st.markdown(f"- {n}")


# ═════════════════════════════════════════════════════════════════════════════
# 页面 4：异常预警
# ═════════════════════════════════════════════════════════════════════════════

elif page == "🚨 异常预警":
    st.title("🚨 异常预警")

    st.markdown(
        "四类互补检测：**绝对阈值**（工程限值）、**趋势爬升**（早期退化，"
        "已扣除环境温度共模影响）、**同工况残差**（按功率分档比较，"
        "避免满发时高温被误报）、**变化率异常**（传感器跳变）。"
        "另有整机级的**停机**与**功率-风速失配**检测。"
    )

    farm, turb = turbine_picker("a")

    with st.spinner("执行检测…"):
        summ = cached_alarm_summary(farm, turb)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("健康度", f"{summ['health']:.1f}")
    c2.metric("预警总数", summ["n"])
    c3.metric("告警", summ["sev"].get("告警", 0))
    c4.metric("预警", summ["sev"].get("预警", 0))

    st.info(summ["summary"])

    tab1, tab2, tab3 = st.tabs(["按测点汇总", "明细清单", "关注测点趋势"])

    with st.spinner("加载明细…"):
        detail, points = cached_alarm_tables(farm, turb)

    with tab1:
        st.markdown(
            "长期数据（海风 9 个月、2.6 万点）里逐条看预警没有意义——"
            "一个测点会有几百次温度波动。这里按测点聚合，"
            "直接看**哪个部件最需要关注**。"
        )
        if points.empty:
            st.success("未发现异常。")
        else:
            st.dataframe(points, use_container_width=True, hide_index=True,
                         height=440)

    with tab2:
        if detail.empty:
            st.success("未发现异常。")
        else:
            c1, c2 = st.columns(2)
            with c1:
                kinds = st.multiselect("类型", sorted(detail["类型"].unique()),
                                       default=sorted(detail["类型"].unique()))
            with c2:
                sevs = st.multiselect("级别", ["告警", "预警", "提示"],
                                      default=["告警", "预警"])
            show = detail
            if kinds:
                show = show[show["类型"].isin(kinds)]
            if sevs:
                show = show[show["级别"].isin(sevs)]
            st.caption(f"共 {len(show)} 条")
            st.dataframe(show, use_container_width=True, hide_index=True,
                         height=440)
            csv = show.to_csv(index=False).encode("utf-8-sig")
            st.download_button("下载预警清单 CSV", csv,
                               file_name=f"alarms_{farm}_{turb}.csv",
                               mime="text/csv")

    with tab3:
        if points.empty:
            st.info("没有需要关注的测点。")
        else:
            cand = list(points["测点"])
            pick = st.multiselect("选择测点（最多 4 个）", cand,
                                  default=cand[:2])
            if pick:
                ser = cached_series(farm, turb, tuple(pick[:4]))
                if not ser.empty:
                    fig = line_chart(ser, pick[:4], "", height=420)
                    st.plotly_chart(fig, use_container_width=True,
                                    config=PLOT_CFG)
                    st.caption("数据已剔除哨兵值（如 -40 / 300）。")


# ═════════════════════════════════════════════════════════════════════════════
# 页面 5：维修问答
# ═════════════════════════════════════════════════════════════════════════════

elif page == "🔧 维修问答":
    st.title("🔧 维修知识问答")

    st.markdown(
        f"知识库共 **{len(wf_kb.ARTICLES)}** 条，覆盖 "
        f"{'、'.join(wf_kb.categories())}。"
        "每条包含现象、可能原因、排查步骤、处置措施与备件。"
        "**关键点**：回答会联动当前机组的真实数据，"
        "告诉你这个部件在你这台机组上现在是什么状态——"
        "这是通用问答助手做不到的。"
    )

    c1, c2 = st.columns(2)
    with c1:
        farm = st.selectbox("联动风场", schema.farm_keys(), key="kb_farm",
                            index=schema.farm_keys().index("海风"))
    with c2:
        turb = st.selectbox("联动机组", schema.turbine_keys(farm),
                            key="kb_turb")

    q = st.text_input(
        "问题",
        value="齿轮箱油温太高了怎么办？",
        key="kb_q",
    )

    st.caption("常见问题：")
    cols = st.columns(4)
    sample_qs = ["齿轮箱油温太高", "发电机绕组温度报警", "变桨电机过热",
                 "振动大是什么原因", "功率曲线偏低", "机组频繁停机",
                 "有些测点一直是0", "数据里出现-40"]
    clicked = None
    for i, sq in enumerate(sample_qs):
        if cols[i % 4].button(sq, key=f"kb_ex_{i}", use_container_width=True):
            clicked = sq

    qq = clicked or q

    if qq.strip():
        ans = wf_kb.ask(qq, farm=farm, turbine=turb, top_k=3, with_data=True)

        if not ans.has_answer():
            st.warning("知识库中没有直接匹配的条目。")
            st.markdown("**可尝试的关键词**：" +
                        "、".join(["齿轮箱油温", "发电机绕组", "变桨电机温度",
                                   "振动", "功率偏低", "停机", "死通道",
                                   "数据缺失", "液压", "变流器", "偏航"]))
        else:
            a, score = ans.articles[0]
            st.subheader(f"{a.title}")
            st.caption(f"类别：{a.category} | 匹配度 {score:.0f} | 来源：{a.source}")

            st.markdown("**现象**")
            st.markdown(a.symptom)

            st.markdown("**可能原因**")
            st.dataframe(
                pd.DataFrame(a.causes, columns=["原因", "可能性说明"]),
                use_container_width=True, hide_index=True,
            )

            st.markdown("**排查步骤**")
            for i, s in enumerate(a.steps, 1):
                st.markdown(f"{i}. {s}")

            st.markdown("**处置措施**")
            for i, s in enumerate(a.actions, 1):
                st.markdown(f"{i}. {s}")

            if a.parts:
                st.markdown("**可能备件**：" + "、".join(a.parts))

            # ── 与本机组数据联动 ────────────────────────────────────────────
            if ans.linkage:
                st.divider()
                st.markdown("### 📍 本机组相关测点实测值")
                for lk in ans.linkage:
                    st.caption(f"{lk['机组']}（{lk['时间范围']}）")
                    st.dataframe(lk["相关测点"], use_container_width=True,
                                 hide_index=True)
                st.caption(
                    "**注意**：这里的最大值可能是传感器哨兵值（如 300 °C）"
                    "造成的，也可能是真实越限。"
                    "请对照'数据总览'页的质量体检结果确认。"
                )
            else:
                st.info("该条目没有可直接联动的测点。")

            # ── 相关条目 ────────────────────────────────────────────────────
            if len(ans.articles) > 1:
                st.divider()
                st.markdown("### 相关条目")
                for a2, s2 in ans.articles[1:]:
                    with st.expander(f"{a2.title}（匹配度 {s2:.0f}）"):
                        st.markdown(a2.symptom)
                        if a2.parts:
                            st.markdown("可能备件：" + "、".join(a2.parts))

            with st.expander("知识库全部条目"):
                rows = [{"编号": x.id, "标题": x.title, "类别": x.category}
                        for x in wf_kb.ARTICLES]
                st.dataframe(pd.DataFrame(rows), use_container_width=True,
                             hide_index=True)
