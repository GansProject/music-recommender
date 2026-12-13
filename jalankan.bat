@echo off
chcp 65001 >nul
title Sistem Rekomendasi Musik Indonesia
cd /d "%~dp0"

echo ============================================
echo   Sistem Rekomendasi Musik Indonesia
echo ============================================
echo.

rem --- cari Python (py launcher dulu, lalu python)
set "PY="
py -3 --version >nul 2>nul && set "PY=py -3"
if not defined PY (
  python --version >nul 2>nul && set "PY=python"
)
if not defined PY (
  echo [!] Python belum terpasang.
  echo     Unduh di https://www.python.org/downloads/
  echo     Saat instal, CENTANG "Add Python to PATH", lalu jalankan file ini lagi.
  pause
  exit /b 1
)

rem --- buat lingkungan Python sekali saja
if not exist ".venv\Scripts\python.exe" (
  echo [1/3] Membuat lingkungan Python ^(hanya sekali, tunggu sebentar^)...
  %PY% -m venv .venv || goto :gagal
)

echo [2/3] Memeriksa library ^(pertama kali bisa 1-3 menit^)...
".venv\Scripts\python.exe" -m pip install -q -r requirements.txt streamlit pandas numpy scikit-learn || goto :gagal

rem --- lewati pertanyaan email Streamlit saat pertama kali dijalankan
if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
  mkdir "%USERPROFILE%\.streamlit" >nul 2>nul
  > "%USERPROFILE%\.streamlit\credentials.toml" echo [general]
  >> "%USERPROFILE%\.streamlit\credentials.toml" echo email = ""
)

echo [3/3] Menjalankan dashboard...
echo.
echo   Browser akan terbuka otomatis di http://localhost:8501
echo   Untuk MENGHENTIKAN: tutup jendela ini atau tekan Ctrl + C.
echo.
".venv\Scripts\python.exe" -m streamlit run dashboard_simple.py --browser.gatherUsageStats false
if errorlevel 1 goto :gagal
exit /b 0

:gagal
echo.
echo [!] Terjadi kesalahan. Baca pesan di atas, lalu coba lagi.
echo     Jika masih gagal, hapus folder ".venv" dan jalankan file ini lagi.
pause
exit /b 1
