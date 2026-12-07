@echo off
REM Bangun AIClean.exe di Windows. Jalankan dari folder proyek ini.
setlocal

where py >nul 2>nul
if errorlevel 1 (
  echo Python tidak ditemukan. Install Python 3.10+ dari https://python.org
  echo dan centang "Add python.exe to PATH".
  pause
  exit /b 1
)

if not exist .venv (
  py -3 -m venv .venv || goto :fail
)
call .venv\Scripts\activate.bat

python -m pip install --upgrade pip || goto :fail
python -m pip install -r requirements.txt pyinstaller || goto :fail

pyinstaller --noconfirm --clean --windowed --name AIClean ^
  --collect-all imageio_ffmpeg ^
  --collect-all soundfile ^
  --hidden-import numpy ^
  --hidden-import scipy.signal ^
  AIClean.py || goto :fail

echo.
echo Selesai: dist\AIClean\AIClean.exe
echo (pakai --onefile di baris pyinstaller kalau ingin satu berkas saja)
pause
exit /b 0

:fail
echo.
echo Build gagal. Lihat pesan di atas.
pause
exit /b 1
