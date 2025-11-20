@echo off
echo ========================================
echo Installing Atari Dependencies for Windows
echo ========================================
echo.
echo IMPORTANT: Run this script as Administrator!
echo.
pause

echo Step 1: Installing CMake...
choco install cmake -y
if %errorlevel% neq 0 (
    echo ERROR: Failed to install CMake
    pause
    exit /b 1
)

echo.
echo Step 2: Installing Visual C++ Build Tools components...
choco install visualstudio2022buildtools -y
choco install visualstudio2022-workload-vctools -y
if %errorlevel% neq 0 (
    echo ERROR: Failed to install Visual Studio Build Tools
    pause
    exit /b 1
)

echo.
echo Step 3: Refreshing environment variables...
refreshenv

echo.
echo Step 4: Installing vcpkg (C++ package manager)...
cd %USERPROFILE%
if not exist "vcpkg" (
    git clone https://github.com/Microsoft/vcpkg.git
    cd vcpkg
    call bootstrap-vcpkg.bat
) else (
    cd vcpkg
    git pull
)

echo.
echo Step 5: Installing ZLIB via vcpkg...
vcpkg install zlib:x64-windows
vcpkg integrate install

echo.
echo Step 6: Setting environment variables for CMake...
setx ZLIB_ROOT "%USERPROFILE%\vcpkg\installed\x64-windows"
setx CMAKE_TOOLCHAIN_FILE "%USERPROFILE%\vcpkg\scripts\buildsystems\vcpkg.cmake"

echo.
echo Step 7: Installing ale-py Python package...
cd %USERPROFILE%\Desktop\PPO
python -m pip install --upgrade pip
pip install ale-py --no-cache-dir

echo.
echo ========================================
echo Installation Complete!
echo ========================================
echo.
echo IMPORTANT: Close this terminal and open a new one for environment variables to take effect.
echo Then run: python train_atari.py
echo.
pause
