@echo off
chcp 65001 >nul
title Sistem Rekomendasi Musik
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Membuat lingkungan Python ^(sekali saja^)...
  py -3 -m venv .venv || python -m venv .venv || goto :gagal
)
".venv\Scripts\python.exe" -m pip install -q -r requirements.txt || goto :gagal
if not exist "data\musik.csv" (
  echo Membangun dataset...
  ".venv\Scripts\python.exe" build_dataset.py || goto :gagal
)
echo Dashboard dibuka di http://localhost:8501  ^(tutup jendela ini untuk berhenti^)
".venv\Scripts\python.exe" -m streamlit run app.py
goto :eof
:gagal
echo [!] Gagal. Pastikan Python 3 terpasang ^(centang Add Python to PATH^) dan internet aktif.
pause
