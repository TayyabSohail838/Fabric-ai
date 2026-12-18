@echo off
cd /d "%~dp0"
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
"%LOCALAPPDATA%\Python\pythoncore-3.14-64\python.exe" -u tools\train.py --arch mobilenet_v3_small --classes defect_free hole horizontal lines stain verticle --data data --extra-train experiments\plus300\mobilenet\train --epochs 15 --lr 5e-4 --out experiments\plus300\mobilenet\best.pt --progress 25 > experiments\plus300\mobilenet\train.log 2>&1
echo exit code %errorlevel% >> experiments\plus300\mobilenet\train.log
