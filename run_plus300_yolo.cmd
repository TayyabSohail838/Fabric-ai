@echo off
cd /d "%~dp0"
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
"%LOCALAPPDATA%\Python\pythoncore-3.14-64\python.exe" -u tools\train_plus300_yolo.py > experiments\plus300\yolo\train.log 2>&1
echo exit code %errorlevel% >> experiments\plus300\yolo\train.log
