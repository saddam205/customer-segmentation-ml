@echo off
echo Creating sample database with 1550 customer records...
echo.

REM Try different Python executables
python db.py 2>nul || py db.py 2>nul || python3 db.py 2>nul || (
    echo Error: Python not found in PATH
    echo Please install Python or run: python db.py
    pause
    exit /b 1
)

echo.
echo Database created successfully!
echo File: sample_database.db
echo.
pause