# 🛰️ Radar Signal Anomaly Detection — FPGA CNN Inference Accelerator

> **Real-time aerial anomaly detection using a lightweight CNN deployed on FPGA.**  
> Classifies radar spectrograms to distinguish drones from normal traffic (cars, people) with **90.68% accuracy** — quantized to 8-bit fixed-point and implemented as synthesizable Verilog RTL.

---

## 📌 Overview

This project implements an **end-to-end radar anomaly detection pipeline** — from raw radar signals to hardware inference on an FPGA. A compact CNN is trained on the [RAD-DAR](https://github.com/) dataset, quantized to 8-bit integers using symmetric per-layer quantization (Q4.4 format), and mapped to a fully synthesizable Verilog design.

### Key Highlights

- 🧠 **Lightweight CNN** — Only **11,858 parameters**, designed for FPGA-friendly inference (no BatchNorm, no Dropout)
- ⚡ **Fast inference** — **5.69 ms** per frame @ 100 MHz (~176 FPS)
- 📉 **Minimal quantization loss** — Float32: 90.68% → Int8: 90.65% (**−0.03%** drop)
- 🔧 **Fully synthesizable** — Pure Verilog-2001 RTL with ~24 KB on-chip RAM
- 🎯 **Binary classification** — Normal (cars + people) vs. Anomaly (drones)

---

## 🏗️ Architecture

### CNN Model

```
Input (1×32×32 spectrogram, Q4.4 fixed-point)
  │
  ├─ Conv1 (1→8 ch, 3×3, pad=1) + ReLU + MaxPool(2×2)   → 8×16×16
  ├─ Conv2 (8→16 ch, 3×3, pad=1) + ReLU + MaxPool(2×2)   → 16×8×8
  ├─ Conv3 (16→16 ch, 3×3, pad=1) + ReLU + MaxPool(2×2)  → 16×4×4
  │
  ├─ Flatten → 256
  ├─ FC1 (256→32) + ReLU
  ├─ FC2 (32→2)
  │
  └─ Argmax → Class (0: Normal, 1: Anomaly)
```

### Hardware FSM

```
IDLE → LOAD → CONV1 → POOL1 → CONV2 → POOL2 → CONV3 → POOL3 → FC1 → FC2 → CLASSIFY → DONE
```

A single conv2d engine and fc_layer engine are reused across layers via parameter muxing. MaxPool uses a shared ping-pong buffer scheme (buf_a ↔ buf_b).

---

## 📁 Project Structure

```
fpga-radar-cnn/
│
├── python/                     # Training & quantization pipeline
│   ├── config.py               # All hyperparameters and paths
│   ├── dataset.py              # Data loading and preprocessing
│   ├── preprocess.py           # STFT spectrogram generation (32×32)
│   ├── model.py                # RadarCNN architecture (PyTorch)
│   ├── train.py                # Training loop with LR scheduling
│   ├── quantize.py             # Symmetric int8 quantization (Q4.4)
│   ├── export_weights.py       # Export weights to .mem files for Verilog
│   ├── rtl_sim.py              # Python-based RTL behavior simulation
│   └── requirements.txt        # Python dependencies
│
├── rtl/                        # Synthesizable Verilog RTL
│   ├── radar_cnn_top.v         # Top module with control FSM
│   ├── conv2d.v                # 3×3 convolution engine
│   ├── relu.v                  # ReLU activation
│   ├── maxpool2d.v             # 2×2 max pooling
│   ├── fc_layer.v              # Fully connected layer
│   └── include/weights.vh      # Weight parameters (alternative to .mem)
│
├── tb/                         # Testbench and weight data
│   ├── tb_radar_cnn.v          # Main testbench with debug monitors
│   ├── test_input.mem          # Sample spectrogram (label: Normal)
│   ├── conv1.mem               # Conv1 weights (72 weights + 8 biases)
│   ├── conv2.mem               # Conv2 weights (1152 weights + 16 biases)
│   ├── conv3.mem               # Conv3 weights (2304 weights + 16 biases)
│   ├── fc1.mem                 # FC1 weights (8192 weights + 32 biases)
│   └── fc2.mem                 # FC2 weights (64 weights + 2 biases)
│
├── outputs/                    # Generated outputs
│   ├── model/                  # Trained PyTorch checkpoints
│   ├── weights/                # Quantized weights (.mem, .json, .npz)
│   ├── plots/                  # Training curves, confusion matrix
│   └── reports/                # Training report
│
├── sim_iverilog.bat            # Icarus Verilog simulation script
├── sim_vivado.tcl              # Vivado TCL simulation script
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.8+** with PyTorch
- **Icarus Verilog** or **Xilinx Vivado** (for RTL simulation)
- **FPGA Board** (optional) — Xilinx Artix-7 or any FPGA with ≥24 KB BRAM

### 1. Install Python Dependencies

```bash
cd python
pip install -r requirements.txt
```

### 2. Train the Model

```bash
python python/train.py
```

This will:
- Load and preprocess radar signals into 32×32 STFT spectrograms
- Train the CNN for 25 epochs with Adam + StepLR scheduling
- Save the best model to `outputs/model/best_model.pth`
- Generate training curves and confusion matrix in `outputs/plots/`

### 3. Quantize to Int8

```bash
python python/quantize.py
```

Performs symmetric per-layer quantization (Q4.4 format) and validates accuracy:

| Model       | Accuracy |
|-------------|----------|
| Float32     | 90.68%   |
| Int8 (Q4.4) | 90.65%   |
| **Drop**    | **−0.03%** |

### 4. Export Weights for Verilog

```bash
python python/export_weights.py
```

Generates `.mem` hex files consumed by `$readmemh` in the Verilog testbench.

### 5. Run RTL Simulation

#### Icarus Verilog

```bash
cd tb
iverilog -g2012 -o sim.vvp \
    ../rtl/relu.v ../rtl/maxpool2d.v ../rtl/conv2d.v \
    ../rtl/fc_layer.v ../rtl/radar_cnn_top.v tb_radar_cnn.v
vvp sim.vvp
```

#### Vivado

```tcl
cd <project_path>
source sim/sim_vivado.tcl
```

---

## 📊 Results

### Training Performance

| Metric              | Value          |
|---------------------|----------------|
| Best epoch          | 17 / 25        |
| Validation accuracy | 90.68%         |
| Validation loss     | 0.2151         |
| Training time       | 59.0s (CPU)    |
| Total parameters    | 11,858         |

### Classification Report

| Class    | Precision | Recall | F1-Score | Support |
|----------|-----------|--------|----------|---------|
| Normal   | 0.9628    | 0.9026 | 0.9317   | 2,463   |
| Anomaly  | 0.7980    | 0.9168 | 0.8533   | 1,034   |
| **Accuracy** |       |        | **0.9068** | **3,497** |

### Hardware Performance

| Metric             | Value               |
|--------------------|---------------------|
| Inference latency  | 5.69 ms @ 100 MHz   |
| Throughput         | ~176 frames/sec      |
| Weight memory      | 11.6 KB              |
| Total on-chip RAM  | ~24 KB               |
| Data precision     | 8-bit signed (Q4.4)  |

### Simulation Output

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

---

## 🔧 Technical Details

### Quantization (Q4.4 Fixed-Point)

- **Format:** 8-bit signed — 1 sign + 3 integer + 4 fractional bits
- **Range:** [−8.0, +7.9375], Resolution: 0.0625
- **Method:** Symmetric per-layer: `scale = 127 / max(|W|)`
- **Accumulator:** 32-bit MAC with per-layer right-shift to fit 8-bit outputs

### RTL Design Choices

- **No BatchNorm / Dropout** — these are hard to implement in hardware and unnecessary for inference
- **Resource reuse** — single conv2d + fc_layer engine, parameterized per layer
- **Ping-pong buffering** — buf_a and buf_b alternate as read/write targets between layers
- **Per-layer shift tuning** — ACC_SHIFT and BIAS_SHIFT parameters calibrated via Python RTL simulation

---

## 🛠️ Tools Used

| Component       | Tool                             |
|-----------------|----------------------------------|
| Training        | PyTorch                          |
| Quantization    | Custom symmetric int8 (Python)   |
| RTL Design      | Verilog-2001                     |
| Simulation      | Icarus Verilog / Xilinx Vivado   |
| Target FPGA     | Xilinx Artix-7 (≥24 KB BRAM)    |

---

## 📂 Dataset

This project uses the **RAD-DAR** radar dataset with three classes mapped to binary labels:

| Radar Target | Label     | Code |
|-------------|-----------|------|
| Cars        | Normal    | 0    |
| People      | Normal    | 0    |
| Drones      | Anomaly   | 1    |

Raw radar signals (11×61 per sample) are converted to 32×32 STFT spectrograms for CNN input.

> **Note:** The dataset files are not included in this repository due to their large size (~12.8 GB). Please obtain the RAD-DAR dataset separately and place it in `data/raddar/`.

---

## 📄 License

This project is for academic and research purposes.

---

## 🙏 Acknowledgments

- RAD-DAR dataset for radar signal samples
- PyTorch team for the deep learning framework
- Icarus Verilog open-source simulator
