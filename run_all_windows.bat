@echo off
setlocal enabledelayedexpansion

echo ================================================================
echo   PARALLEL K-MEANS CLUSTERING - ALL STEPS AUTOMATION
echo   Sistem Terdistribusi Project 2025-2026
echo ================================================================
echo.

:: Check if virtual environment exists
if exist .venv (
    echo [INFO] Activating virtual environment...
    call .venv\Scripts\activate.bat
) else (
    echo [WARNING] Virtual environment not found. Using system Python.
    echo [INFO] Run setup_windows.bat first if you encounter issues.
)

echo.
echo [INFO] Starting all steps automation...
echo [INFO] This will run:
echo   1. Installation check
echo   2. Multiple dataset generation
echo   3. K-Means runs with different configurations
echo   4. Performance benchmarks 
echo   5. Visualization generation
echo   6. Monte Carlo π estimation (bonus)
echo.

:: Prompt user for confirmation
set /p "confirm=Continue? (Y/N): "
if /i not "!confirm!"=="Y" (
    echo [INFO] Cancelled by user.
    pause
    exit /b 0
)

echo.
echo ================================================================
echo   STARTING EXECUTION
echo ================================================================

:: Record start time
set start_time=%time%

:: Run the main script
python run_all_steps.py --config run_config.json

:: Check exit code
if %ERRORLEVEL% EQU 0 (
    echo.
    echo ================================================================
    echo   ✅ ALL STEPS COMPLETED SUCCESSFULLY!
    echo ================================================================
) else (
    echo.
    echo ================================================================
    echo   ❌ SOME STEPS FAILED - CHECK OUTPUT ABOVE
    echo ================================================================
)

:: Record end time
set end_time=%time%

echo.
echo [INFO] Started:  %start_time%
echo [INFO] Finished: %end_time%

echo.
echo [INFO] Generated files should be in current directory:
dir *.npy *.csv *.png *.txt 2>nul | findstr /v "File Not Found"

echo.
echo [INFO] Next steps:
echo   - Review *.txt report files for detailed analysis
echo   - Open *.png files to view performance plots  
echo   - Check *.csv files for raw benchmark data
echo   - Modify run_config.json for custom experiments

echo.
pause