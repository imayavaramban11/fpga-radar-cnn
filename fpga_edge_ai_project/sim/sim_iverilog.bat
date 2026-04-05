@echo off
REM ============================================================
REM  Icarus Verilog Simulation Script for Radar CNN
REM ============================================================
REM  Requirements: Install Icarus Verilog (iverilog)
REM    Download: https://bleyer.org/icarus/
REM  Usage: Run this script from the project root (d:\PROJECTS\fpga)
REM ============================================================

echo ============================================================
echo   Radar CNN - Icarus Verilog Simulation
echo ============================================================

REM Copy weight .mem files to simulation directory
echo [1/4] Copying weight files...
copy /Y outputs\weights\conv1.mem tb\ >nul
copy /Y outputs\weights\conv2.mem tb\ >nul
copy /Y outputs\weights\conv3.mem tb\ >nul
copy /Y outputs\weights\fc1.mem   tb\ >nul
copy /Y outputs\weights\fc2.mem   tb\ >nul

REM Compile
echo [2/4] Compiling Verilog sources...
cd tb
iverilog -g2012 -o radar_cnn_sim.vvp ^
    -I ..\rtl\include ^
    ..\rtl\relu.v ^
    ..\rtl\maxpool2d.v ^
    ..\rtl\conv2d.v ^
    ..\rtl\fc_layer.v ^
    ..\rtl\radar_cnn_top.v ^
    tb_radar_cnn.v

if errorlevel 1 (
    echo ERROR: Compilation failed!
    cd ..
    exit /b 1
)

REM Simulate
echo [3/4] Running simulation (this may take a few minutes)...
vvp radar_cnn_sim.vvp

REM View waveform (optional)
echo [4/4] Simulation complete!
echo   Waveform: tb\radar_cnn_wave.vcd
echo   View with: gtkwave radar_cnn_wave.vcd
cd ..
echo ============================================================
