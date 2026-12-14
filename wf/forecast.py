# -*- coding: utf-8 -*-
"""风功率预测。

风机功率预测的三个现实约束，本模块都按它们设计：

1. **不能用随机切分**。时间序列随机打乱会让未来信息泄漏到训练集，
   得到虚高的 R²。这里一律用"前 N% 训练、后 (100-N)% 测试"的时间切分。

2. **特征必须物理可解释**。风功率曲线近似 P = 0.5·ρ·A·Cp·v³，
   所以 v³、以及风速的滚动均值/标准差是核心特征，而不是把
   100 个 SCADA 通道一股脑塞给模型。

3. **必须给"无技能基线"作对照**。如果模型打不过"用上一时刻功率
   直接当预测"，那它就没有工程价值。这里内置 persistence 基线，
   并把技能分（skill score）直接算出来。

适用性：
    * 海风 1#/7#：10 分钟采样、9 个月，约 2.6 万点 -> 可做
    * 三门峡：1 分钟、但只有 2x3 天且跨年断开 -> 可做但样本少
    * 江西：只有 2 小时（7200 点 @1s）-> 可在秒级尺度上做，但无季节代表性
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import loader, schema


# ─────────────────────────────────────────────────────────────────────────────
# 并行后端与临时目录
# ─────────────────────────────────────────────────────────────────────────────
# sklearn 的随机森林用 joblib/loky 并行，loky 默认把临时文件写到系统 TEMP。
# 在受限环境（如本沙箱、企业终端安全策略下的电脑）里写系统 TEMP 会被拒绝，
# 表现为训练随机森林时报 PermissionError: [WinError 5]。
# 解决方式：把 joblib 的临时目录指到项目内可写目录，并禁用 memmap。
_CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
_CACHE_DIR.mkdir(parents=True, exist_ok=True)
_TMP_DIR = _CACHE_DIR / "joblib_tmp"
_TMP_DIR.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("JOBLIB_TEMP_FOLDER", str(_TMP_DIR))
os.environ.setdefault("JOBLIB_MULTIPROCESSING", "0")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
# 注意：这里刻意不改 tempfile.tempdir。
# 改了它会影响整个进程（包括 Streamlit 自己的临时文件清理），
# 且会在进程退出时触发 PermissionError。joblib 只需要 JOBLIB_TEMP_FOLDER。


# ─────────────────────────────────────────────────────────────────────────────
# 结果容器
# ─────────────────────────────────────────────────────────────────────────────

# 基线模型的名字常量。
# 注意：早期版本用 contains("基线") 来识别基线，结果把名为
# "岭回归(线性基线)" 的普通模型也一并排除了，导致挑选最优模型时
# 看不到线性模型 —— 这是本项目实际踩到的命名陷阱。
BASELINE_NAME = "基线(persistence)"


@dataclass
class ForecastResult:
    label: str
    target: str
    horizon: int                 # 预测步数（1 步 = 一个采样间隔）
    freq_min: float
    metrics: pd.DataFrame        # 各模型指标
    pred: pd.DataFrame           # 测试集：时间 / 实测 / 各模型预测
    importance: pd.DataFrame     # 特征重要性（树模型才有）
    feature_cols: list[str]
    notes: list[str] = field(default_factory=list)
    stop_ratio_train: float = float("nan")
    stop_ratio_test: float = float("nan")

    @property
    def best(self) -> str:
        """按 RMSE 选最优模型（排除 persistence 基线本身）。"""
        cand = self.metrics[self.metrics["模型"].astype(str) != BASELINE_NAME]
        if cand.empty:
            return str(self.metrics.sort_values("RMSE").iloc[0]["模型"])
        return str(cand.sort_values("RMSE").iloc[0]["模型"])

    def baseline(self):
        """取基线那一行（不存在则返回 None）。"""
        b = self.metrics[self.metrics["模型"].astype(str) == BASELINE_NAME]
        return b.iloc[0] if not b.empty else None

    def summary_text(self) -> str:
        b = self.best
        row = self.metrics[self.metrics["模型"] == b].iloc[0]
        step = self.freq_min * self.horizon
        step_txt = f"{step / 60:.1f} 小时" if step >= 60 else f"{step:.0f} 分钟"
        txt = (f"{self.label} 的功率 {step_txt} 预测：最优模型 {b}，"
               f"RMSE = {row['RMSE']:.1f} kW、MAE = {row['MAE']:.1f} kW、"
               f"R² = {row['R2']:.3f}。")

        base = self.baseline()
        if base is None:
            return txt
        b0 = base
        sk = row.get("技能分")
        beat = (b != BASELINE_NAME) and isinstance(sk, float) \
            and np.isfinite(sk) and sk > 0

        if beat:
            txt += (f" 相比{b0['模型']}（RMSE {b0['RMSE']:.1f} kW）"
                    f"提升 {sk:.1f}%。")
            return txt

        # 未超过基线：区分"停机干扰"和"特征不足"两种原因，不能一句话糊过去
        txt += (f" 持久性基线 RMSE {b0['RMSE']:.1f} kW（R² {b0['R2']:.3f}），"
                f"模型未能超过。")
        if np.isfinite(self.stop_ratio_test) and self.stop_ratio_test > 0.15:
            txt += (f" 主要原因是停机占比高：测试期 {self.stop_ratio_test * 100:.0f}% "
                    f"的时刻功率接近 0（训练期 {self.stop_ratio_train * 100:.0f}%）。"
                    f"停机由故障/检修/限电引起，不含在风速等气象特征里，"
                    f"任何纯气象模型都无法预测这类跳变。")
        elif step <= 60:
            txt += (f" {step_txt}尺度下功率自相关极强，"
                    f"用上一时刻的值本身就是很强的预测器，"
                    f"这是风功率超短期预测的公认难点。")
        return txt


# ─────────────────────────────────────────────────────────────────────────────
# 特征工程
# ─────────────────────────────────────────────────────────────────────────────

def build_features(frame: loader.Frame, clean: pd.DataFrame | None = None,
                   *, include_rpm: bool = False) -> pd.DataFrame:
    """构造功率预测特征。

    核心特征（物理驱动）：
        wind_ms        当前风速
        wind_cube      风速立方 —— 风功率与 v^3 成正比
        wind_roll_*    风速滚动均值/标准差 —— 表征惯性与湍流
        temp_*         关键温度 —— 表征降容（齿轮箱油温、发电机绕组）
        tod_sin/cos    时刻的周期编码 —— 表征昼夜/调度规律

    刻意**默认排除发电机转速**（include_rpm=False）：
        转速与功率处在同一条机电链路上（P ≈ T·ω），同一时刻的转速
        几乎是功率的另一种写法。实测把转速放进特征后，随机森林的
        特征重要性里转速占到 93%，R² 虚高到 0.925，但这不是"预测"，
        而是"同时刻换算"。工程上要根据未来风速预测未来功率，
        转速在未来时刻是未知量，因此不能作为特征。
        如需复现该对照实验，传 include_rpm=True。
    """
    base = clean if clean is not None else frame.df
    df = pd.DataFrame(index=base.index)

    w = pd.to_numeric(base.get("wind_ms"), errors="coerce")
    df["wind_ms"] = w
    df["wind_cube"] = w ** 3

    for win, name in [(6, "1h"), (36, "6h")]:     # 以 10 分钟为一步近似
        df[f"wind_roll_mean_{name}"] = w.rolling(win, min_periods=max(2, win // 4)).mean()
        df[f"wind_roll_std_{name}"] = w.rolling(win, min_periods=max(2, win // 4)).std()

    # 风速变化率（爬坡事件）
    df["wind_diff"] = w.diff()
    df["wind_diff_abs"] = df["wind_diff"].abs()

    # 时间周期特征
    idx = df.index
    hour = idx.hour + idx.minute / 60.0
    doy = idx.dayofyear
    df["tod_sin"] = np.sin(2 * np.pi * hour / 24)
    df["tod_cos"] = np.cos(2 * np.pi * hour / 24)
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    # 关键温度（降容相关）。温度变化慢、且超前于功率变化，
    # 属于"预测时可得"的信息，保留。
    for pat in ["齿轮箱油温", "发电机定子绕组温度U1", "主轴温度", "机舱温度",
                "平均齿轮箱主轴承温度", "齿轮箱油槽温度"]:
        if pat in base.columns:
            df[f"t_{pat}"] = pd.to_numeric(base[pat], errors="coerce")

    # 转速：默认不纳入（见 docstring 中的说明）
    if include_rpm:
        for pat in ["发电机转速", "平均发电机转速", "发电机转速反馈"]:
            if pat in base.columns:
                df[f"rpm_{pat}"] = pd.to_numeric(base[pat], errors="coerce")
                break

    df["power_kw"] = pd.to_numeric(base.get("power_kw"), errors="coerce")

    # 功率自回归特征。
    # 这是风功率预测里最关键的一组：10 分钟尺度的功率自相关极高，
    # "上一时刻功率"本身就是最强的预测量（持久性基线即其退化形式）。
    # 注意这里放的是 t 时刻及更早的功率，目标是 t+h 时刻的功率，
    # 时间上不重叠，所以不是泄漏；相反，缺了它们模型必然打不过基线
    # —— 本项目第一版就踩了这个坑（模型 R²=0.75，基线 R²=0.97）。
    p = df["power_kw"]
    step_h = (frame.step_min or 10.0) / 60.0
    df["power_lag_1"] = p.shift(1)
    df["power_lag_3"] = p.shift(3)
    df["power_roll_1h"] = p.rolling(max(2, int(1 / step_h)), min_periods=2).mean()
    df["power_roll_6h"] = p.rolling(max(3, int(6 / step_h)), min_periods=2).mean()
    df["power_diff_1"] = p.diff(1)

    return df


def make_supervised(df: pd.DataFrame, target: str = "power_kw",
                    horizon: int = 1,
                    residual: bool = True) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """把时间序列转成监督学习表：X(t) -> y(t+horizon)。

    两个关键设计：

    ① 特征里**保留**当前时刻的 power_kw 及其滞后/滚动统计。
       "用当前功率预测下一时刻功率"是风功率预测的合法输入，
       持久性基线就是它的退化形式。

    ② **默认训练残差（增量）而不是绝对功率**。
       如果直接把 y = P(t+h) 当目标、又把 P(t) 放进特征，梯度提升树
       会倾向于学成"复制 P(t)"，等价于一个更差的持久性基线——
       本项目实测正是如此（技能分全为负）。
       改成学 y = P(t+h) - P(t) 之后，模型只需解释"变化量"，
       持久性基线对应"残差恒为 0"，于是技能分天然可比：
       残差模型只有真的抓住了变化规律，才能把 RMSE 压到基线之下。
    """
    y_abs = df[target].shift(-horizon)
    base_now = df[target]                    # 当前时刻功率，作为残差基准

    y = (y_abs - base_now) if residual else y_abs

    feat_cols = list(df.columns)
    X = df[feat_cols].copy()

    mask = y.notna() & X.notna().any(axis=1)
    X, y = X[mask], y[mask]

    # 特征缺失用中位数填（时序场景不用全局均值，避免跨断档污染）。
    # 关键：整列全 NaN 时中位数仍是 NaN，必须据此剔除该列，否则 sklearn
    # 会抛 "Input contains NaN" —— 这是本项目实际踩到的坑。
    med = X.median(numeric_only=True)
    X = X.fillna(med)
    all_nan = [c for c in X.columns if X[c].isna().all()]
    if all_nan:
        X = X.drop(columns=all_nan)
    X = X.fillna(0.0)          # 残留的极少数位置统一兜底
    y = y.loc[X.index]
    X, y = X[y.notna()], y[y.notna()]
    return X, y, list(X.columns)


def center_increment(X: pd.DataFrame, y: pd.Series,
                     tr: slice, te: slice) -> tuple[pd.Series, pd.Series, float]:
    """把增量目标做"训练集中心化"，测毕再还原。

    长步长（>=3 小时）时，功率近似随机游走：单步增量的方差很大，
    而且训练集与测试集的增量均值会漂移（本项目实测 6 小时步长下
    训练/测试增量均值相差 2000 kW 以上）。直接回归绝对增量会让模型
    系统性高估，技能分被拉到 -100%。

    做法：训练时只学"相对训练集中位增量的偏离"，这样持久性基线
    对应"预测增量恒为 0"，模型必须真正解释跨步长的变化才可能取胜。
    返回 (中心化后的 ytr, 还原用的偏移量)。
    """
    off = float(y.iloc[tr].median())
    return y - off, off


def time_split(n: int, train_ratio: float = 0.7) -> tuple[slice, slice]:
    """时序切分：前段训练、后段测试，绝不打乱。"""
    cut = int(n * train_ratio)
    return slice(0, cut), slice(cut, n)


# ─────────────────────────────────────────────────────────────────────────────
# 模型
# ─────────────────────────────────────────────────────────────────────────────

def _models() -> dict:
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import Ridge

    # n_jobs=1 是刻意的：受限环境下多进程后端会因临时目录/权限问题失败，
    # 而本项目的样本量（万级）用单进程训练通常也在一两分钟内。
    return {
        "岭回归(线性基线)": Ridge(alpha=1.0),
        "随机森林": RandomForestRegressor(
            n_estimators=100, max_depth=14, min_samples_leaf=5,
            n_jobs=1, random_state=42),
        "梯度提升树": HistGradientBoostingRegressor(
            max_iter=250, learning_rate=0.06, max_depth=None,
            min_samples_leaf=20, random_state=42),
    }


def _metrics(y_true: np.ndarray, y_pred: np.ndarray,
             y_base: np.ndarray | None = None) -> dict:
    """计算指标。会自动剔除任一侧为 NaN 的位置，避免 sklearn 直接报错。"""
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    ok = np.isfinite(yt) & np.isfinite(yp)
    if ok.sum() < 2:
        return {"MAE": np.nan, "RMSE": np.nan, "R2": np.nan, "技能分": np.nan}
    yt, yp = yt[ok], yp[ok]

    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    r2 = float(r2_score(yt, yp)) if len(yt) > 1 else np.nan
    d = {"MAE": mae, "RMSE": rmse, "R2": r2, "技能分": np.nan}

    if y_base is not None:
        yb = np.asarray(y_base, dtype=float)[ok]
        good = np.isfinite(yb)
        if good.sum() >= 2:
            rmse_b = float(np.sqrt(mean_squared_error(yt[good], yb[good])))
            d["技能分"] = float((1 - rmse / rmse_b) * 100) if rmse_b > 0 else np.nan
    return d


def run(farm_key: str, turbine: str, *, horizon: int = 1,
        train_ratio: float = 0.7, max_rows: int = 30000,
        target: str = "power_kw", include_rpm: bool = False,
        running_only: bool = False) -> ForecastResult:
    """对一个机组跑完整的功率预测对比实验。

    include_rpm=False（默认）时不使用发电机转速作为特征，
    原因见 build_features 的说明（转速与功率同链路，构成特征泄漏）。

    running_only=True 时剔除停机段再训练与评估。
    这是把"模型预测能力"与"能否预测停机"两件事分开的关键开关：
    停机是状态跳变、由运维决策驱动，不属于气象可预测范畴。
    """
    from . import quality as _q

    frame = loader.load(farm_key, turbine)
    rep = _q.audit(frame)
    clean = rep.clean

    notes: list[str] = []
    freq = frame.step_min or 10.0
    notes.append(f"采样间隔 {freq:g} 分钟，预测步长 {horizon} 步 "
                 f"≈ {freq * horizon:g} 分钟后的功率")

    if running_only:
        p = pd.to_numeric(clean.get("power_kw"), errors="coerce")
        keep = p.abs() > frame.spec.cap_kw * 0.01
        n_before = len(clean)
        clean = clean.loc[keep.fillna(False)]
        notes.append(f"已剔除停机段：{n_before} -> {len(clean)} 行"
                     f"（剔除 {100 * (1 - len(clean) / max(1, n_before)):.1f}%）")

    feats = build_features(frame, clean, include_rpm=include_rpm)
    if include_rpm:
        notes.append("已启用发电机转速特征 —— 该特征与功率同处机电链路，"
                     "会显著虚高指标，仅作对照实验用")
    residual = True
    X, y, cols = make_supervised(feats, target=target, horizon=horizon,
                                 residual=residual)
    notes.append("预测目标为功率增量 ΔP = P(t+h) − P(t)（残差建模），"
                 "输出时再加回当前功率还原为绝对功率")

    if len(X) < 200:
        raise ValueError(f"{frame.label} 有效样本仅 {len(X)} 个，不足以训练。"
                         f"（海风/三门峡可做，江西仅 2 小时建议改用秒级目标）")

    # 样本过多时降采样，保证交互式速度
    if len(X) > max_rows:
        step = max(1, len(X) // max_rows)
        X = X.iloc[::step]
        y = y.iloc[::step]
        notes.append(f"样本降采样 1/{step} 以控制训练时间")

    tr, te = time_split(len(X), train_ratio)
    Xtr, ytr = X.iloc[tr], y.iloc[tr]
    Xte, yte = X.iloc[te], y.iloc[te]

    # 增量中心化：抵消训练/测试集之间的分布漂移。
    # 长步长下这一步是决定性的，否则模型会系统性高估（见函数说明）。
    ytr_c, off = center_increment(X, y, tr, te)
    ytr_c = ytr_c.iloc[tr]
    notes.append(f"训练集增量中位数 {off:+.1f} kW 已剔除后再回归，预测时加回")

    notes.append(f"时序切分（不打乱）：训练 {len(Xtr)} 条 / 测试 {len(Xte)} 条，"
                 f"测试集起点 {Xte.index[0]}")

    # 当前时刻功率（残差基准 + 持久性基线的预测值）。
    # 注意 clean 里可能有 NaN（哨兵值已置空），必须先按 Xte.index 对齐。
    p_now = pd.to_numeric(clean.get("power_kw"), errors="coerce").reindex(Xte.index)
    p_now_ser = p_now.astype(float)
    base_cover = float(np.isfinite(p_now_ser).mean()) if len(p_now_ser) else 0.0
    if 0 < base_cover < 1.0:
        med = float(np.nanmedian(p_now_ser)) if np.isfinite(p_now_ser).any() else 0.0
        p_now_ser = p_now_ser.fillna(med)
        notes.append(f"当前功率有 {100 * (1 - base_cover):.2f}% 的时刻缺测，"
                     f"已用中位数 {med:.1f} kW 补齐")

    # 统一还原成"绝对功率"再比较：
    #   残差模式下 y 是增量，模型输出也是增量，必须加回偏移量和当前功率。
    # 注意训练集与测试集的"当前功率"基准不同，必须按各自的索引取。
    def _to_abs(v, index):
        arr = np.asarray(v, dtype=float)
        if not residual:
            return arr
        base_now = pd.to_numeric(clean.get("power_kw"), errors="coerce") \
            .reindex(index).astype(float)
        # 基准功率缺测时用该段中位数兜底，避免 NaN 污染指标
        med = float(np.nanmedian(base_now)) if np.isfinite(base_now).any() else 0.0
        base_now = base_now.fillna(med)
        return arr + off + base_now.to_numpy()

    yte_abs = _to_abs(yte.to_numpy(), Xte.index)
    # 持久性基线的预测值就是"保持当前功率不变"
    y_base_abs = p_now_ser.to_numpy(dtype=float)

    rows: list[dict] = []
    pred = pd.DataFrame({"时间": Xte.index, "实测": yte_abs})

    base_ok = bool(len(y_base_abs) and np.isfinite(y_base_abs).any())
    if base_ok:
        m = _metrics(yte_abs, y_base_abs)
        rows.append({"模型": BASELINE_NAME, **m})
        pred[BASELINE_NAME] = y_base_abs
    else:
        notes.append("当前机组功率数据缺失过多，无法构造持久性基线")

    importance = pd.DataFrame()
    for name, model in _models().items():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(Xtr.to_numpy(), ytr_c.to_numpy())
                p_raw = model.predict(Xte.to_numpy())
        except Exception as exc:  # noqa: BLE001
            notes.append(f"{name} 训练失败：{type(exc).__name__}: {exc}")
            continue

        p_abs = _to_abs(p_raw, Xte.index)
        # 物理裁剪：出力不可能远超铭牌，也不可能低于 -10% 额定（厂用电倒送）
        p_abs = np.clip(p_abs, -0.1 * frame.spec.cap_kw, frame.spec.cap_kw * 1.05)

        m = _metrics(yte_abs, p_abs, y_base_abs if base_ok else None)
        rows.append({"模型": name, **m})
        pred[name] = p_abs

        if hasattr(model, "feature_importances_"):
            importance = pd.DataFrame({
                "特征": cols,
                "重要性": model.feature_importances_,
            }).sort_values("重要性", ascending=False).reset_index(drop=True)

    metrics = pd.DataFrame(rows)
    for c in ["MAE", "RMSE"]:
        metrics[c] = metrics[c].round(2)
    metrics["R2"] = metrics["R2"].round(4)
    metrics["技能分"] = metrics["技能分"].round(2)

    # 物理合理性检查：预测功率不应大幅超过铭牌
    over = pred[[c for c in pred.columns if c not in ("时间", "实测")]]
    n_over = int((over > frame.spec.cap_kw * 1.05).sum().sum())
    if n_over:
        notes.append(f"有 {n_over} 个预测值超过铭牌容量 {frame.spec.cap_kw:.0f} kW，"
                     f"已做上限裁剪")

    # ── 停机段诊断 ──────────────────────────────────────────────────────────
    # 风机停机（功率≈0）本质上是"运行状态"的跳变，而运行状态由故障、
    # 检修、调度限电决定，不体现在风速里。若测试期停机比例与训练期差异大，
    # 模型必然输给"保持当前功率"的持久性基线 —— 这是数据事实，不是模型缺陷，
    # 必须在结论里讲清楚，否则会误导使用者。
    ytr_abs = _to_abs(ytr.to_numpy(), Xtr.index)
    stop_thr = frame.spec.cap_kw * 0.01
    tr_stop = float((np.abs(ytr_abs) < stop_thr).mean())
    te_stop = float((np.abs(yte_abs) < stop_thr).mean())
    if abs(te_stop - tr_stop) > 0.1:
        notes.append(
            f"停机段占比漂移：训练期 {tr_stop * 100:.1f}% vs 测试期 {te_stop * 100:.1f}%。"
            f"停机由故障/检修/限电触发，无法用风速等气象特征预测，"
            f"残差模型的增量预测就只能在停机段落败。"
        )

    return ForecastResult(
        label=frame.label, target=target, horizon=horizon, freq_min=freq,
        metrics=metrics, pred=pred, importance=importance,
        feature_cols=cols, notes=notes,
        stop_ratio_train=tr_stop, stop_ratio_test=te_stop,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 功率曲线分析（非模型的物理视角）
# ─────────────────────────────────────────────────────────────────────────────

def power_curve(frame: loader.Frame, clean: pd.DataFrame,
                bins: int = 20) -> pd.DataFrame:
    """按风速分箱统计实际功率，得到经验功率曲线。

    用途：
      * 与理论曲线对比，判断机组是否长期降容/失速
      * 给预测结果一个"物理上说得通"的检验
    """
    w = pd.to_numeric(clean.get("wind_ms"), errors="coerce")
    p = pd.to_numeric(clean.get("power_kw"), errors="coerce")
    d = pd.DataFrame({"wind": w, "power": p}).dropna()
    if d.empty:
        return pd.DataFrame(columns=["风速区间", "样本数", "平均功率", "容量系数"])

    d = d[(d["wind"] >= 0) & (d["wind"] <= 30)]
    edges = np.linspace(0, 30, bins + 1)
    d["bin"] = pd.cut(d["wind"], edges, include_lowest=True)
    g = d.groupby("bin", observed=True).agg(
        样本数=("power", "size"),
        平均功率=("power", "mean"),
    ).reset_index()
    g["风速区间"] = g["bin"].astype(str)
    g["容量系数"] = (g["平均功率"] / frame.spec.cap_kw).round(4)
    g["平均功率"] = g["平均功率"].round(1)
    return g[["风速区间", "样本数", "平均功率", "容量系数"]]


def availability(clean: pd.DataFrame, cap_kw: float) -> dict:
    """可用率与容量系数等运行指标。"""
    p = pd.to_numeric(clean.get("power_kw"), errors="coerce")
    if p.notna().sum() == 0:
        return {}
    live = p[p.notna()]
    # 停机判据：功率低于额定的 1% 且不是负值（负值是厂用电倒送）
    stopped = (live.abs() < cap_kw * 0.01)
    return {
        "有效点数": int(live.size),
        "平均功率(kW)": round(float(live.mean()), 1),
        "最大功率(kW)": round(float(live.max()), 1),
        "容量系数": round(float(live.mean() / cap_kw), 3),
        "停机占比": round(float(stopped.mean()), 3),
        "出力不足1%额定时段": int(stopped.sum()),
    }


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")

    print("### 功率曲线 & 运行指标")
    from . import quality as _q
    for key, spec in schema.FARMS.items():
        for turb in spec.turbines:
            fr = loader.load(key, turb)
            rep = _q.audit(fr)
            av = availability(rep.clean, spec.cap_kw)
            print(f"{fr.label:18s} {av}")

    print()
    print("### 预测实验：海风 1号 / 7号（数据量最足）")
    for turb in ["1号", "7号"]:
        print("-" * 78)
        try:
            r = run("海风", turb, horizon=1)
            print(r.summary_text())
            print(r.metrics.to_string(index=False))
            for n in r.notes:
                print("  ·", n)
            if not r.importance.empty:
                print("  Top5 特征:", ", ".join(
                    f"{row['特征']}({row['重要性']:.3f})"
                    for _, row in r.importance.head(5).iterrows()))
        except Exception as exc:  # noqa: BLE001
            print("  [失败]", type(exc).__name__, exc)
