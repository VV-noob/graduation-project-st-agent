# _vendor —— openpyxl 离线兜底

本目录内含 **openpyxl 3.1.5**（及其依赖 et_xmlfile）的源码副本，
用于在无法联网安装依赖的环境中读取三门峡风电场的 `.xlsx` 数据。

## 它为什么在这里

本项目只依赖 pandas 就能读 CSV，但三门峡的数据是 Excel 格式，
必须有 openpyxl 才能解析。若运行环境没有外网、无法 `pip install`，
这个目录可以让项目仍然完整运行。

加载逻辑在 `wf/loader.py` 的 `_ensure_excel_engine()`：

```python
def _ensure_excel_engine() -> None:
    try:
        import openpyxl          # 环境里已有就直接用
        return
    except ImportError:
        pass
    vendor = Path(__file__).parent.parent / "_vendor"
    if vendor.is_dir() and str(vendor) not in sys.path:
        sys.path.insert(0, str(vendor))   # 退回到本项目内副本
    import openpyxl
```

也就是说：**环境里有就用环境的，没有才用这里的**，不会覆盖你已装的版本。

## 能不能删

可以。如果你确认运行环境能联网，执行：

```bash
pip install openpyxl
```

然后删除整个 `_vendor/` 目录即可，代码会自动改用环境里的版本。

## 许可

openpyxl 采用 MIT 许可，完整条款见 [LICENCE-openpyxl.rst](LICENCE-openpyxl.rst)。
et_xmlfile 同样为 MIT 许可。

本目录仅为便利而附带，未做任何修改。建议长期使用时改用
`pip install openpyxl` 以获得安全更新。
