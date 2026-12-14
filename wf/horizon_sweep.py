# -*- coding: utf-8 -*-
"""多步长对照实验：找出"模型开始打赢持久性基线"的预测步长。

10 分钟步长下，功率自相关高达 0.98 以上，"用当前值当预测"几乎不可战胜。
这正是风功率超短期预测的公认难点，也是本项目第一版的教训：
只看一个步长会得出"模型不如基线"的片面结论。

真正有工程意义的问题是：预测多远的未来时，机器学习才开始赢？
本脚本扫一遍 1 / 6 / 18 / 36 / 72 步（海风 10 分钟采样，即
10 分钟 / 1 小时 / 3 小时 / 6 小时 / 12 小时），输出技能分曲线。
"""
import sys

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

from wf import forecast  # noqa: E402

HORIZONS = [1, 6, 18, 36, 72]


def main():
    for turb in ["1号", "7号"]:
        print("=" * 84)
        print(f"机组 海风·{turb}")
        rows = []
        for h in HORIZONS:
            try:
                r = forecast.run("海风", turb, horizon=h)
            except Exception as exc:  # noqa: BLE001
                print(f"  horizon={h} 失败: {type(exc).__name__}: {exc}")
                continue
            base = r.metrics[r.metrics["模型"].astype(str) == forecast.BASELINE_NAME]
            best = r.metrics[r.metrics["模型"].astype(str) != forecast.BASELINE_NAME]
            best = best.sort_values("RMSE").iloc[0]
            b_rmse = float(base.iloc[0]["RMSE"]) if not base.empty else float("nan")
            b_r2 = float(base.iloc[0]["R2"]) if not base.empty else float("nan")
            skill = (1 - float(best["RMSE"]) / b_rmse) * 100 if b_rmse == b_rmse else float("nan")
            rows.append({
                "步长": h,
                "预测时长": f"{r.freq_min * h / 60:.1f} h" if r.freq_min * h >= 60
                            else f"{r.freq_min * h:.0f} min",
                "最优模型": best["模型"],
                "模型RMSE": round(float(best["RMSE"]), 1),
                "基线RMSE": round(b_rmse, 1),
                "模型R2": round(float(best["R2"]), 4),
                "基线R2": round(b_r2, 4),
                "技能分%": round(skill, 2),
            })
        tab = pd.DataFrame(rows)
        print(tab.to_string(index=False))
        win = tab[tab["技能分%"] > 0]
        if win.empty:
            print("  -> 在所有测试步长上，模型均未超过持久性基线")
        else:
            print(f"  -> 从 {win.iloc[0]['预测时长']} 起，模型开始超过基线"
                  f"（技能分 {win.iloc[0]['技能分%']:.1f}%）")


if __name__ == "__main__":
    main()
