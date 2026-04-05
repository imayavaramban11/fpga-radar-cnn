# Radar Signal Anomaly Detection — FPGA Inference Accelerator

A hardware CNN accelerator that classifies radar spectrograms in real time to detect aerial anomalies (e.g., drones vs. normal traffic). The model was trained on the RAD-DAR dataset, quantized to 8-bit fixed-point, and implemented as synthesizable Verilog RTL.

## Architecture

```
Input (32×32 spectrogram, Q4.4 fixed-point)
  → Conv1 (1→8 ch, 3×3) + ReLU + MaxPool
  → Conv2 (8→16 ch, 3×3) + ReLU + MaxPool
  → Conv3 (16→16 ch, 3×3) + ReLU + MaxPool
  → FC1 (256→32) + ReLU
  → FC2 (32→2)
  → Argmax → Class (0: Normal, 1: Anomaly)
```

- **Precision:** 8-bit signed integers, 32-bit MAC accumulators
- **Quantization:** Symmetric per-layer (Q4.4 format)
- **Validation accuracy:** 90.65% (int8), down from 90.68% (float32)

## Project Structure

```
rtl/                  Synthesizable Verilog modules
  conv2d.v            3×3 convolution engine
  relu.v              ReLU activation
  maxpool2d.v         2×2 max pooling
  fc_layer.v          Fully connected layer
  radar_cnn_top.v     Top module with control FSM
  include/weights.vh  Weight parameters (alternative to .mem)

tb/                   Testbench and weight data
  tb_radar_cnn.v      Main testbench
  test_input.mem      Sample spectrogram (label: Normal)
  conv1–3.mem         Convolution layer weights
  fc1–2.mem           FC layer weights

sim/                  Simulation scripts
  sim_iverilog.bat    Icarus Verilog batch script
  sim_vivado.tcl      Vivado TCL script
```

## Running the Simulation

### Icarus Verilog

```bash
cd tb
iverilog -g2012 -o sim.vvp \
    ../rtl/relu.v ../rtl/maxpool2d.v ../rtl/conv2d.v \
    ../rtl/fc_layer.v ../rtl/radar_cnn_top.v tb_radar_cnn.v
vvp sim.vvp
```

### Vivado

Open Vivado, then in the Tcl console:
```tcl
cd <project_path>
source sim/sim_vivado.tcl
```

## Expected Output

```
============================================================
  INFERENCE COMPLETE
============================================================
  Total cycles:      568708
  Latency at 100MHz: 5687 us
  Score[0] (Normal):  127
  Score[1] (Anomaly): -128
  Classification:    0 (Normal)
  Expected:          0 (Normal)
------------------------------------------------------------
  >>> RESULT: *** PASS ***
============================================================
```

## Performance

| Metric             | Value               |
|--------------------|---------------------|
| Inference latency  | 5.69 ms @ 100 MHz  |
| Throughput         | ~176 frames/sec     |
| Weight memory      | 11.6 KB             |
| Total on-chip RAM  | ~24 KB              |
| Data precision     | 8-bit fixed-point   |

## Tools Used

- **Training:** PyTorch
- **Quantization:** Custom symmetric int8 (Python)
- **RTL:** Verilog-2001
- **Simulation:** Icarus Verilog / Vivado
- **Target:** Xilinx Artix-7 (or any FPGA with ≥24 KB BRAM)
