@echo off
echo ===================================================
echo  Parallel K-Means Clustering with MPI - Windows Setup
echo ===================================================

echo.
echo [1] Checking Python installation...
python --version
if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Python not found! Please install Python 3.8+
    pause
    exit /b 1
)

echo.
echo [2] Creating virtual environment...
if exist venv (
    echo Virtual environment already exists, activating...
) else (
    echo Creating new virtual environment...
    python -m venv venv
)

echo.
echo [3] Activating virtual environment...
call venv\Scripts\activate.bat

echo.
echo [4] Installing Python packages...
pip install --upgrade pip
pip install -r requirements.txt

echo.
echo [5] Checking MPI installation...
mpiexec
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo WARNING: MPI not found!
    echo Please install MS-MPI from:
    echo https://www.microsoft.com/en-us/download/details.aspx?id=57467
    echo.
    echo After installation, restart this script.
    pause
    exit /b 1
)

echo.
echo [6] Testing MPI + Python integration...
mpiexec -n 2 python -c "from mpi4py import MPI; print(f'Rank {MPI.COMM_WORLD.Get_rank()} works!')"
if %ERRORLEVEL% NEQ 0 (
    echo ERROR: mpi4py not working properly!
    echo Try: pip uninstall mpi4py && pip install mpi4py
    pause
    exit /b 1
)

echo.
echo ===================================================
echo  Setup completed successfully!
echo ===================================================
echo.
echo Next steps:
echo   1. Run demo: python main.py demo
echo   2. Generate dataset: python main.py dataset --n 100000
echo   3. Run K-Means: python main.py kmeans --k 5 --procs 4
echo   4. Run benchmark: python main.py benchmark --procs 1 2 4
echo.
echo Press any key to continue...
pause >nul