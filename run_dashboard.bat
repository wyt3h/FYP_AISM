@echo off
echo Starting AI Sustainability Dashboard...
cd /d "%~dp0"
streamlit run scripts/app.py
pause
