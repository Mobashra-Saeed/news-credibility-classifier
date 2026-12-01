@echo off
cd /d "%~dp0"

if not exist ".venv\Scripts\activate.bat" (
    echo Virtual environment not found. Create it with: python -m venv .venv
    exit /b 1
)

call ".venv\Scripts\activate.bat"
python -m jupyter notebook "%~dp0news-credibility.ipynb"