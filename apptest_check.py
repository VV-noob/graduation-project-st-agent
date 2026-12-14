# -*- coding: utf-8 -*-
"""用 Streamlit 官方 AppTest 真正执行 app.py，捕获运行时异常。

HTTP 200 只能说明前端外壳加载成功，脚本里的错误（比如 st.metric
参数类型不对、DataFrame 列名写错）不会体现在 HTTP 状态里。
AppTest 会实际跑一遍脚本，是唯一可靠的验证方式。
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

sys.stdout.reconfigure(encoding="utf-8")

from streamlit.testing.v1 import AppTest  # noqa: E402

PAGES = [
    "📊 数据总览",
    "💬 智能查询",
    "📈 功率预测",
    "🚨 异常预警",
    "🔧 维修问答",
]

fails = []

for page in PAGES:
    print("=" * 78)
    print(f"[{page}]")
    try:
        at = AppTest.from_file(str(_HERE / "app.py"), default_timeout=600)
        at.run()
        if at.exception:
            for e in at.exception:
                print("  启动异常:", e.value)
            fails.append((page, "启动异常"))
            continue
        # 切到目标页
        at.sidebar.radio[0].set_value(page).run()
        if at.exception:
            for e in at.exception:
                print("  页面异常:", e.value)
            fails.append((page, "页面异常"))
            continue
        n_err = len(at.error)
        n_warn = len(at.warning)
        n_md = len(at.markdown)
        n_df = len(at.dataframe)
        print(f"  OK  错误 {n_err} 条 | 警告 {n_warn} 条 | "
              f"markdown {n_md} 块 | 表格 {n_df} 个")
        for e in at.error:
            print("   ! ", e.value)
        if n_err:
            fails.append((page, f"{n_err} 条 error"))
    except Exception as exc:  # noqa: BLE001
        print(f"  异常: {type(exc).__name__}: {exc}")
        traceback.print_exc(limit=4)
        fails.append((page, f"{type(exc).__name__}: {exc}"))

print()
print("=" * 78)
if fails:
    print(f"失败 {len(fails)} 页：")
    for p, m in fails:
        print(f"  ✗ {p}: {m}")
    sys.exit(1)
print("全部页面渲染通过 ✓")
