@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Dang khoi dong web demo phan loai rac...
python app\web_demo\server.py %*
pause
