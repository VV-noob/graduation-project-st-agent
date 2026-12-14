@echo off
setlocal
title 风电场运维数据智能体

rem ============================================================
rem  双击本文件即可启动。
rem  可选：启动.bat 8601   指定端口
rem ============================================================

set "PORT=%~1"
if "%PORT%"=="" set "PORT=8501"

set "HERE=%~dp0"
cd /d "%HERE%"

rem --- 依次尝试可用的 Python 解释器 ---
set "PY="
if exist "%HERE%.venv\Scripts\python.exe" set "PY=%HERE%.venv\Scripts\python.exe"
if not defined PY if exist "%HERE%venv\Scripts\python.exe" set "PY=%HERE%venv\Scripts\python.exe"
if not defined PY (
    where python >nul 2>nul
    if not errorlevel 1 set "PY=python"
)

if not defined PY goto NOPY

"%PY%" -c "import streamlit, pandas, sklearn, plotly" 2>nul
if errorlevel 1 goto NODEP

echo.
echo   风电场运维数据智能体
echo   地址： http://localhost:%PORT%
echo   关闭本窗口即停止服务
echo.

"%PY%" -m streamlit run app.py --server.port %PORT% --browser.gatherUsageStats false

echo.
echo 服务已退出。若端口被占用，换一个端口重试：
echo        启动.bat 8601
echo.
pause
goto :eof

:NOPY
echo.
echo [错误] 找不到 Python。请先安装 Python 3.10+ 并加入 PATH，
echo        或在本目录下创建虚拟环境：
echo            python -m venv .venv
echo.
pause
goto :eof

:NODEP
echo.
echo [错误] 缺少依赖，请先安装：
echo        "%PY%" -m pip install -r "%HERE%requirements.txt"
echo.
pause
goto :eof
