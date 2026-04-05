@echo off

echo ============================================================
echo   Radar CNN - Icarus Verilog Simulation
echo ============================================================

REM Add Icarus Verilog to PATH
set PATH=C:\iverilog\bin;%PATH%

echo [1/4] Preparing memory files...
copy /Y outputs\weights\conv1.mem . >nul
copy /Y outputs\weights\conv2.mem . >nul
copy /Y outputs\weights\conv3.mem . >nul
copy /Y outputs\weights\fc1.mem   . >nul
copy /Y outputs\weights\fc2.mem   . >nul
copy /Y tb\test_input.mem         . >nul

echo [2/4] Compiling Verilog sources...
iverilog -g2012 -o sim.vvp ^
    -I rtl\include ^
    rtl\relu.v ^
    rtl\maxpool2d.v ^
    rtl\conv2d.v ^
    rtl\fc_layer.v ^
    rtl\radar_cnn_top.v ^
    tb\tb_radar_cnn.v

if errorlevel 1 (
    echo ERROR: Compilation failed!
    exit /b 1
)

echo [3/4] Running simulation...
vvp sim.vvp

echo [4/4] Simulation complete!
echo   Waveform: radar_cnn_wave.vcd
echo ============================================================
pause