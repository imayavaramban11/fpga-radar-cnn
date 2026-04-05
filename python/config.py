"""
Configuration for Radar Anomaly Detection Pipeline.
All hyperparameters and paths centralized here.
"""
import os

# ============================================================
# Project Paths
# ============================================================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Dataset paths
RADDAR_PATH = os.path.join(PROJECT_ROOT, "data", "raddar")
DEEPRADAR_PATH = os.path.join(PROJECT_ROOT, "data", "deepradar")

# Output paths
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
MODEL_DIR = os.path.join(OUTPUT_DIR, "model")
WEIGHTS_DIR = os.path.join(OUTPUT_DIR, "weights")
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")
REPORTS_DIR = os.path.join(OUTPUT_DIR, "reports")
PROCESSED_DATA_PATH = os.path.join(OUTPUT_DIR, "processed_dataset.npz")

# Create output directories
for d in [OUTPUT_DIR, MODEL_DIR, WEIGHTS_DIR, PLOTS_DIR, REPORTS_DIR]:
    os.makedirs(d, exist_ok=True)

# ============================================================
# RAD-DAR Data Format
# ============================================================
SIGNAL_ROWS = 11        # Rows per CSV file
SIGNAL_COLS = 61        # Columns per CSV file

# ============================================================
# Preprocessing — STFT Spectrogram
# ============================================================
SPEC_SIZE = 32           # Output spectrogram: 32×32
N_FFT = 64               # FFT window size for STFT
HOP_LENGTH = 8           # Hop length for STFT

# ============================================================
# Labels — Binary Classification
# ============================================================
LABEL_NORMAL = 0         # Cars + People
LABEL_ANOMALY = 1        # Drones

CLASS_DIRS = {
    "Cars":   LABEL_NORMAL,
    "People": LABEL_NORMAL,
    "Drones": LABEL_ANOMALY,
}

CLASS_NAMES = ["Normal", "Anomaly"]

# ============================================================
# Training Hyperparameters
# ============================================================
BATCH_SIZE = 32
EPOCHS = 25
LEARNING_RATE = 1e-3
LR_STEP_SIZE = 10        # StepLR: reduce LR every N epochs
LR_GAMMA = 0.5           # StepLR: multiply LR by this factor
TRAIN_SPLIT = 0.8        # 80% train, 20% test
RANDOM_SEED = 42

# ============================================================
# Quantization (Phase 4 — prepared here)
# ============================================================
QUANT_BITS = 8            # 8-bit fixed-point
FRAC_BITS = 4             # Q4.4 format: 4 integer + 4 fractional
QUANT_RANGE = 2 ** (QUANT_BITS - 1) - 1  # 127

# ============================================================
# DeepRadar (optional)
# ============================================================
DEEPRADAR_MAX_SAMPLES = 1000
USE_DEEPRADAR = False     # Set True to include DeepRadar subset

# ============================================================
# Model Architecture (for reference)
# ============================================================
# Conv2D(1→8, 3×3, pad=1) + ReLU + MaxPool(2×2)    → 8×16×16
# Conv2D(8→16, 3×3, pad=1) + ReLU + MaxPool(2×2)   → 16×8×8
# Conv2D(16→16, 3×3, pad=1) + ReLU + MaxPool(2×2)  → 16×4×4
# Flatten → 256
# FC(256→32) + ReLU
# FC(32→2)
