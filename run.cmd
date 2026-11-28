@echo off
rem Launcher. Runs the project with the interpreter that actually has
rem the dependencies installed.
rem
rem A machine usually carries several Python installations, and `python`
rem in PATH points at the wrong one. The user should not have to care,
rem so the first interpreter that can import OpenCV is picked here.
rem
rem This file is deliberately ASCII-only: CMD reads a batch file byte by
rem byte in the current code page, and non-ASCII text inside derails the
rem parser in ways that surface as random "not recognized" errors.
rem The Russian documentation lives in README.md next to this file.
rem
rem   run demo                     synthetic clip with a known answer
rem   run analyze video.mp4        analyse a real clip
rem   run diagnose video.mp4       why keyboard detection failed
rem   run fetch "https://..."      download a clip
rem   run audio demo               audio stage on synthetic sound
rem   run audio analyze video.mp4  notes, onsets and tempo from the sound
rem   run audio-setup [cpu|cuda]   install PyTorch and the transcription model
rem   run fuse video.mp4 ...       merge video and audio notes into one list
rem   run notate video.mp4 ...     sheet music: bars in the console, MusicXML, MIDI, PDF
rem   run compare ref.musicxml out.musicxml   score against a published edition
rem   run ablation                 fusion vs single channels on a known answer
rem   run build                    build the native C++ core
rem   run app-setup [6.8.3]        install Qt for the desktop app (aqtinstall)
rem   run app-build                build the desktop app (Qt + embedded Python)
rem   run app [link or file]       start the desktop app
rem   run app-test                 run the desktop app tests
rem   run app-dist [--no-installer]  Windows distribution: folder, installer
rem   run transcribe "https://..." whole pipeline in the console, files into a folder
rem   run test                     run the test suite
rem   run which                    show the chosen interpreter

setlocal enabledelayedexpansion
cd /d "%~dp0"

set "PY="
for %%C in ("py -3.12" "py -3.11" "py -3.10" "python" "py -3") do (
    if not defined PY (
        %%~C -c "import cv2, numpy" >nul 2>&1
        if !errorlevel! equ 0 set "PY=%%~C"
    )
)

if not defined PY (
    echo.
    echo No Python with OpenCV installed was found.
    echo.
    echo Create an environment and install the dependencies:
    echo     py -3.11 -m venv .venv
    echo     .venv\Scripts\activate
    echo     python -m pip install -e ".[dev]"
    echo.
    exit /b 1
)

if "%~1"=="" goto :usage
set "CMD=%~1"
shift

if /i "%CMD%"=="demo"     ( %PY% scripts\vision_cli.py demo %1 %2 %3 %4 %5 %6 %7 %8 %9 & exit /b !errorlevel! )
if /i "%CMD%"=="diagnose" ( %PY% scripts\vision_cli.py diagnose %1 %2 %3 %4 %5 %6 %7 %8 %9 & exit /b !errorlevel! )
if /i "%CMD%"=="analyze"  ( %PY% scripts\vision_cli.py analyze %1 %2 %3 %4 %5 %6 %7 %8 %9 & exit /b !errorlevel! )
if /i "%CMD%"=="fetch"    ( %PY% scripts\ingest_cli.py fetch %1 %2 %3 %4 %5 %6 %7 %8 %9 & exit /b !errorlevel! )
if /i "%CMD%"=="info"     ( %PY% scripts\ingest_cli.py probe %1 %2 %3 %4 %5 %6 %7 %8 %9 & exit /b !errorlevel! )
if /i "%CMD%"=="doctor"   ( %PY% scripts\ingest_cli.py doctor %1 %2 %3 %4 %5 %6 %7 %8 %9 & exit /b !errorlevel! )
if /i "%CMD%"=="bench"    ( %PY% scripts\bench_core.py %1 %2 %3 %4 %5 %6 %7 %8 %9 & exit /b !errorlevel! )
if /i "%CMD%"=="audio"    ( %PY% scripts\audio_cli.py %1 %2 %3 %4 %5 %6 %7 %8 %9 & exit /b !errorlevel! )
rem `fuse` takes more than nine arguments, and %1..%9 would cut them off.
rem %* is not affected by `shift` and still starts with the word "fuse",
rem which is exactly the subcommand fusion_cli.py expects.
if /i "%CMD%"=="fuse"     ( %PY% scripts\fusion_cli.py %* & exit /b !errorlevel! )
if /i "%CMD%"=="notate"   ( %PY% scripts\notation_cli.py %* & exit /b !errorlevel! )
if /i "%CMD%"=="compare"  ( %PY% scripts\notation_cli.py %* & exit /b !errorlevel! )
if /i "%CMD%"=="ablation" ( %PY% scripts\ablation.py %1 %2 %3 %4 %5 %6 %7 %8 %9 & exit /b !errorlevel! )
if /i "%CMD%"=="audio-setup" goto :audiosetup
if /i "%CMD%"=="test"     ( %PY% -m pytest tests %1 %2 %3 %4 %5 %6 %7 %8 %9 & exit /b !errorlevel! )
if /i "%CMD%"=="python"   ( %PY% %1 %2 %3 %4 %5 %6 %7 %8 %9 & exit /b !errorlevel! )
if /i "%CMD%"=="build"    goto :build
if /i "%CMD%"=="app"       goto :apprun
if /i "%CMD%"=="app-setup" goto :appsetup
if /i "%CMD%"=="app-build" goto :appbuild
if /i "%CMD%"=="app-test"  goto :apptest
if /i "%CMD%"=="app-dist"  goto :appdist
if /i "%CMD%"=="transcribe" ( %PY% scripts\pipeline_cli.py %* & exit /b !errorlevel! )
if /i "%CMD%"=="which"    ( echo %PY% & %PY% -c "import sys; print(sys.executable, sys.version)" & exit /b 0 )
goto :usage

:build
rem The extension module only works with the Python version it was built
rem for, so CMake is told explicitly which interpreter to target. Left
rem alone it picks the first one in PATH, rarely the one holding the
rem project dependencies.
for /f "delims=" %%i in ('%PY% -c "import sys; print(sys.executable)"') do set "PYEXE=%%i"
echo Interpreter: !PYEXE!

rem A CMake cache is tied to absolute paths, so a build directory created
rem elsewhere refuses to configure. Drop a foreign one instead of failing.
if exist core\build\CMakeCache.txt (
    findstr /c:"%CD:\=/%" core\build\CMakeCache.txt >nul 2>&1 || (
        echo Build cache belongs to another directory, recreating.
        rmdir /s /q core\build
    )
)

"!PYEXE!" -m pip install --quiet pybind11 cmake || exit /b 1
"!PYEXE!" -m cmake -B core\build -S core -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE="!PYEXE!" || exit /b 1
"!PYEXE!" -m cmake --build core\build --config Release || exit /b 1
echo.
"!PYEXE!" -c "from mir.vision import accel; print('backend:', accel.backend_name())"
exit /b 0

:findqt
rem Qt for the desktop app: MIR_QT_DIR, or the copy installed by app-setup.
set "QTDIR="
if defined MIR_QT_DIR set "QTDIR=%MIR_QT_DIR%"
if not defined QTDIR (
    for /d %%V in (".qt\6.*") do (
        if exist "%%~fV\msvc2022_64\bin\Qt6Core.dll" set "QTDIR=%%~fV\msvc2022_64"
    )
)
if not defined QTDIR (
    echo Qt 6 was not found. Install it with:  run app-setup
    echo or set MIR_QT_DIR to a Qt folder such as C:\Qt\6.8.3\msvc2022_64
    exit /b 1
)
exit /b 0

:appsetup
rem Qt is installed next to the project with aqtinstall: no Qt account and
rem no online installer. QtPdf is a separate module (score preview).
rem Behind a slow or blocked mirror set MIR_QT_MIRROR, for example
rem   set MIR_QT_MIRROR=https://mirrors.ocf.berkeley.edu/qt/
for /f "delims=" %%i in ('%PY% -c "import sys; print(sys.executable)"') do set "PYEXE=%%i"
set "QTVER=6.8.3"
if not "%~1"=="" set "QTVER=%~1"
set "QTBASE="
if defined MIR_QT_MIRROR set "QTBASE=--base %MIR_QT_MIRROR%"
"!PYEXE!" -m pip install --quiet aqtinstall || exit /b 1
"!PYEXE!" -m aqt install-qt windows desktop !QTVER! win64_msvc2022_64 -m qtpdf --outputdir .qt !QTBASE! || exit /b 1
echo.
echo Qt !QTVER! is in .qt\!QTVER!\msvc2022_64. Next:  run app-build
exit /b 0

:appbuild
rem Same rule as the native core: the app embeds the interpreter that holds
rem the project dependencies, so CMake is told which one.
for /f "delims=" %%i in ('%PY% -c "import sys; print(sys.executable)"') do set "PYEXE=%%i"
call :findqt || exit /b 1
echo Interpreter: !PYEXE!
echo Qt: !QTDIR!
"!PYEXE!" -m pip install --quiet pybind11 cmake || exit /b 1
if exist app\build\CMakeCache.txt (
    findstr /c:"%CD:\=/%" app\build\CMakeCache.txt >nul 2>&1 || (
        echo Build cache belongs to another directory, recreating.
        rmdir /s /q app\build
    )
)
"!PYEXE!" -m cmake -B app\build -S app -DCMAKE_PREFIX_PATH="!QTDIR!" -DPython3_EXECUTABLE="!PYEXE!" || exit /b 1
"!PYEXE!" -m cmake --build app\build --config Release || exit /b 1
echo.
echo Built: app\build\Release\MIR.exe. Start it with:  run app
exit /b 0

:apprun
call :findqt || exit /b 1
if not exist app\build\Release\MIR.exe (
    echo The app is not built yet:  run app-build
    exit /b 1
)
rem Qt libraries are taken from the Qt folder; a distribution carries its own.
set "PATH=!QTDIR!\bin;%PATH%"
start "" "app\build\Release\MIR.exe" %1 %2 %3
exit /b 0

:apptest
call :findqt || exit /b 1
set "PATH=!QTDIR!\bin;%PATH%"
set "QT_QPA_PLATFORM=offscreen"
set "FAILED=0"
for %%T in (app\build\Release\test_*.exe) do (
    echo === %%~nT
    "%%~fT" || set "FAILED=1"
)
if "!FAILED!"=="1" (
    echo Some app tests failed.
    exit /b 1
)
echo All app tests passed.
exit /b 0

:appdist
for /f "delims=" %%i in ('%PY% -c "import sys; print(sys.executable)"') do set "PYEXE=%%i"
call :findqt || exit /b 1
"!PYEXE!" app\installer\build_dist.py --build app\build --qt "!QTDIR!" %1 %2 %3 %4 %5 %6
exit /b !errorlevel!

:audiosetup
rem PyTorch is not a regular dependency: pip cannot tell a CPU build from
rem a CUDA one, and the wrong one is either 2 GB of dead weight or no GPU
rem at all. The build is picked here explicitly:
rem   run audio-setup          CPU build, works everywhere
rem   run audio-setup cuda     CUDA 12.6 build for NVIDIA cards
rem   run audio-setup cu128    any other CUDA build by its index name
for /f "delims=" %%i in ('%PY% -c "import sys; print(sys.executable)"') do set "PYEXE=%%i"
set "TORCH_INDEX=https://download.pytorch.org/whl/cpu"
if /i "%~1"=="cuda" set "TORCH_INDEX=https://download.pytorch.org/whl/cu126"
set "ARG=%~1"
if /i "!ARG:~0,2!"=="cu" if /i not "!ARG!"=="cuda" set "TORCH_INDEX=https://download.pytorch.org/whl/!ARG!"
echo Interpreter: !PYEXE!
echo PyTorch from: !TORCH_INDEX!
"!PYEXE!" -m pip install torch --index-url !TORCH_INDEX! || exit /b 1
"!PYEXE!" -m pip install -e ".[transcription]" || exit /b 1
"!PYEXE!" scripts\audio_cli.py fetch-model || exit /b 1
"!PYEXE!" scripts\audio_cli.py doctor
exit /b !errorlevel!

:usage
echo Usage: run ^<command^> [arguments]
echo.
echo   demo      synthetic clip with a known answer
echo   analyze   analyse a real clip
echo   diagnose  why keyboard detection failed
echo   fetch     download a clip by URL
echo   info      clip metadata without downloading
echo   doctor    network and FFmpeg diagnostics
echo   audio     audio stage: demo, analyze, sync, fetch-model, doctor
echo   audio-setup  install PyTorch and the transcription model
echo   fuse      merge video and audio notes into one list
echo   notate    sheet music from the notes: bars, MusicXML, MIDI, PDF
echo   compare   score a MusicXML against a published edition
echo   ablation  fusion against single channels on a known answer
echo   bench     compare the C++ core against numpy
echo   build     build the native C++ core
echo   app-setup install Qt for the desktop app
echo   app-build build the desktop app
echo   app       start the desktop app
echo   app-test  run the desktop app tests
echo   app-dist  Windows distribution and installer
echo   transcribe  whole pipeline in the console
echo   test      run the test suite
echo   which     show the chosen interpreter
exit /b 1
