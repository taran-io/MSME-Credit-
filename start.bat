@echo off
cd /d %~dp0
where python >nul 2>nul || (echo Python not found. Install from python.org and tick "Add Python to PATH". & pause & exit /b)
if not exist venv python -m venv venv
call venv\Scripts\activate
pip install -r requirements.txt || (echo Install failed - see message above. & pause & exit /b)
if not exist model.joblib python train_model.py || (echo Training failed. & pause & exit /b)
echo.
echo Starting server... keep this window OPEN while you use the app.
start "" cmd /c "timeout /t 5 >nul & start http://127.0.0.1:5000"
python app.py
echo.
echo Server stopped. Error message is above.
pause
