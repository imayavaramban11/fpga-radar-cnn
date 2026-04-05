"""
Radar Signal Preprocessing Pipeline
====================================
Loads RAD-DAR CSV files (11x61 dBm radar returns), converts to 
STFT spectrograms (32x32), normalizes to [0,1], assigns binary labels,
and saves as compressed .npz for training.

Usage:
    python preprocess.py
"""
import os
import sys
import numpy as np
from scipy import signal as scipy_signal
from scipy.ndimage import zoom
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import config


# ============================================================
# Data Loading
# ============================================================

def load_csv_file(filepath):
    """
    Load a single RAD-DAR CSV file.
    Expected format: 11 rows x 61 columns of float dBm values.
    
    Returns:
        np.ndarray of shape (11, 61) or None on failure
    """
    try:
        data = np.loadtxt(filepath, delimiter=',')
        # Handle edge cases in shape
        if data.ndim == 1:
            if data.size == config.SIGNAL_ROWS * config.SIGNAL_COLS:
                return data.reshape(config.SIGNAL_ROWS, config.SIGNAL_COLS)
            return None
        if data.shape[0] >= config.SIGNAL_ROWS and data.shape[1] >= config.SIGNAL_COLS:
            return data[:config.SIGNAL_ROWS, :config.SIGNAL_COLS]
        if data.shape == (config.SIGNAL_ROWS, config.SIGNAL_COLS):
            return data
        if data.size >= config.SIGNAL_ROWS * config.SIGNAL_COLS:
            flat = data.flatten()[:config.SIGNAL_ROWS * config.SIGNAL_COLS]
            return flat.reshape(config.SIGNAL_ROWS, config.SIGNAL_COLS)
        return None
    except Exception:
        return None


# ============================================================
# Signal Processing
# ============================================================

def signal_to_spectrogram(raw_data_2d):
    """
    Convert an 11x61 radar signal matrix to a spectrogram via STFT.
    
    Pipeline:
        1. Flatten 11x61 -> 671-point 1D signal
        2. Apply scipy STFT (n_fft=64, hop=8)
        3. Take magnitude (absolute value of complex STFT)
        4. Return 2D spectrogram
    
    The raw dBm values are used directly -- after normalization the 
    CNN will learn regardless of the physical units.
    
    Returns:
        np.ndarray of shape (~33, ~77)
    """
    # Flatten to 1D signal
    signal_1d = raw_data_2d.flatten().astype(np.float64)
    
    # Compute STFT
    # nperseg=64 -> 33 frequency bins
    # noverlap=56 (i.e., hop=8) -> ~77 time frames
    _, _, Zxx = scipy_signal.stft(
        signal_1d,
        fs=1.0,               # Normalized frequency
        nperseg=config.N_FFT,
        noverlap=config.N_FFT - config.HOP_LENGTH,
        nfft=config.N_FFT,
        boundary=None,         # No padding at edges
        padded=False,
    )
    
    # Magnitude spectrogram
    spectrogram = np.abs(Zxx)
    
    # Convert to log scale for better dynamic range
    spectrogram = np.log1p(spectrogram)  # log(1 + x), avoids log(0)
    
    return spectrogram


def resize_spectrogram(spec, target_size=None):
    """
    Resize spectrogram to target_size using bilinear interpolation.
    
    Args:
        spec: 2D numpy array
        target_size: tuple (H, W), defaults to (SPEC_SIZE, SPEC_SIZE)
    
    Returns:
        np.ndarray of shape target_size
    """
    if target_size is None:
        target_size = (config.SPEC_SIZE, config.SPEC_SIZE)
    
    h, w = spec.shape
    if h == 0 or w == 0:
        return np.zeros(target_size, dtype=np.float32)
    
    zoom_h = target_size[0] / h
    zoom_w = target_size[1] / w
    resized = zoom(spec, (zoom_h, zoom_w), order=1)  # bilinear
    
    # Ensure exact target size (zoom can be off by 1)
    result = np.zeros(target_size, dtype=spec.dtype)
    rh = min(resized.shape[0], target_size[0])
    rw = min(resized.shape[1], target_size[1])
    result[:rh, :rw] = resized[:rh, :rw]
    return result


def normalize_spectrogram(spec):
    """
    Min-max normalize spectrogram to [0, 1].
    
    Returns:
        np.ndarray normalized to [0.0, 1.0]
    """
    vmin = spec.min()
    vmax = spec.max()
    if vmax - vmin < 1e-10:
        return np.zeros_like(spec, dtype=np.float32)
    return ((spec - vmin) / (vmax - vmin)).astype(np.float32)


# ============================================================
# RAD-DAR Dataset Loading
# ============================================================

def count_raddar_files():
    """Count total CSV files across all classes."""
    total = 0
    class_counts = {}
    for class_name in config.CLASS_DIRS:
        class_path = os.path.join(config.RADDAR_PATH, class_name)
        if not os.path.isdir(class_path):
            continue
        count = 0
        for session in os.listdir(class_path):
            session_path = os.path.join(class_path, session)
            if os.path.isdir(session_path):
                count += len([f for f in os.listdir(session_path) if f.endswith('.csv')])
        class_counts[class_name] = count
        total += count
    return total, class_counts


def load_raddar_dataset():
    """
    Load all RAD-DAR CSV files and convert to normalized 32x32 spectrograms.
    
    Returns:
        spectrograms: np.ndarray shape (N, 32, 32), dtype float32
        labels: np.ndarray shape (N,), dtype int64
    """
    total_files, class_counts = count_raddar_files()
    print(f"  Found {total_files} CSV files:")
    for name, cnt in class_counts.items():
        label_str = "Normal" if config.CLASS_DIRS[name] == 0 else "Anomaly"
        print(f"    {name}: {cnt} files -> {label_str} (label={config.CLASS_DIRS[name]})")
    
    spectrograms = []
    labels = []
    processed = 0
    skipped = 0
    
    for class_name, label in config.CLASS_DIRS.items():
        class_path = os.path.join(config.RADDAR_PATH, class_name)
        if not os.path.isdir(class_path):
            print(f"  WARNING: {class_path} not found, skipping.")
            continue
        
        sessions = sorted([
            s for s in os.listdir(class_path)
            if os.path.isdir(os.path.join(class_path, s))
        ])
        
        class_count = 0
        for session in sessions:
            session_path = os.path.join(class_path, session)
            csv_files = sorted([f for f in os.listdir(session_path) if f.endswith('.csv')])
            
            for csv_file in csv_files:
                filepath = os.path.join(session_path, csv_file)
                
                # Load raw data
                raw_data = load_csv_file(filepath)
                if raw_data is None:
                    skipped += 1
                    continue
                
                # Convert to spectrogram
                try:
                    spec = signal_to_spectrogram(raw_data)
                    spec = resize_spectrogram(spec)
                    spec = normalize_spectrogram(spec)
                    
                    spectrograms.append(spec)
                    labels.append(label)
                    class_count += 1
                    processed += 1
                except Exception as e:
                    skipped += 1
                    continue
                
                # Progress indicator
                if processed % 2000 == 0:
                    print(f"    ... processed {processed}/{total_files} files")
        
        print(f"  [OK] {class_name}: {class_count} spectrograms generated")
    
    if skipped > 0:
        print(f"  [!] Skipped {skipped} files (format issues)")
    
    return np.array(spectrograms, dtype=np.float32), np.array(labels, dtype=np.int64)


# ============================================================
# DeepRadar Optional Loading
# ============================================================

def load_deepradar_subset(max_samples=None):
    """
    Load a small random subset from DeepRadar MAT files (optional).
    These are HDF5/MAT v7.3 format files.
    
    Returns:
        spectrograms: np.ndarray or None
        labels: np.ndarray or None
    """
    if max_samples is None:
        max_samples = config.DEEPRADAR_MAX_SAMPLES
    
    try:
        import h5py
    except ImportError:
        print("  h5py not installed -- skipping DeepRadar.")
        return None, None
    
    x_path = os.path.join(config.DEEPRADAR_PATH, "X_train.mat")
    y_path = os.path.join(config.DEEPRADAR_PATH, "Y_train.mat")
    
    if not os.path.exists(x_path) or not os.path.exists(y_path):
        print("  DeepRadar MAT files not found -- skipping.")
        return None, None
    
    try:
        print(f"  Opening DeepRadar (sampling {max_samples} from X_train.mat)...")
        
        with h5py.File(x_path, 'r') as fx, h5py.File(y_path, 'r') as fy:
            # Discover dataset keys
            x_keys = list(fx.keys())
            y_keys = list(fy.keys())
            print(f"    X keys: {x_keys}, Y keys: {y_keys}")
            
            x_key = x_keys[0]
            y_key = y_keys[0]
            
            total = fx[x_key].shape[0]
            n = min(max_samples, total)
            
            # Random indices (sorted for efficient sequential HDF5 access)
            rng = np.random.RandomState(config.RANDOM_SEED)
            indices = np.sort(rng.choice(total, n, replace=False))
            
            spectrograms = []
            labels_out = []
            
            for i, idx in enumerate(indices):
                sample = fx[x_key][idx]
                raw_label = fy[y_key][idx]
                
                # Flatten label
                if hasattr(raw_label, '__len__'):
                    raw_label = int(raw_label.flatten()[0])
                else:
                    raw_label = int(raw_label)
                
                # Process sample into 32x32
                if sample.ndim >= 2:
                    # Take first 2D slice if multi-dimensional
                    if sample.ndim > 2:
                        sample = sample[0] if sample.shape[0] <= 4 else sample[:, :, 0]
                    spec = resize_spectrogram(sample.astype(np.float64))
                    spec = normalize_spectrogram(spec)
                elif sample.ndim == 1:
                    side = int(np.ceil(np.sqrt(sample.size)))
                    padded = np.zeros(side * side)
                    padded[:sample.size] = sample
                    spec = padded.reshape(side, side).astype(np.float64)
                    spec = resize_spectrogram(spec)
                    spec = normalize_spectrogram(spec)
                else:
                    continue
                
                spectrograms.append(spec)
                # Binary mapping: 0=normal, nonzero=anomaly
                labels_out.append(config.LABEL_ANOMALY if raw_label != 0 else config.LABEL_NORMAL)
                
                if (i + 1) % 200 == 0:
                    print(f"    ... loaded {i+1}/{n} DeepRadar samples")
            
            print(f"  [OK] DeepRadar: {len(spectrograms)} samples loaded")
            return np.array(spectrograms, dtype=np.float32), np.array(labels_out, dtype=np.int64)
    
    except Exception as e:
        print(f"  [!] DeepRadar loading failed: {e}")
        return None, None


# ============================================================
# Visualization
# ============================================================

def visualize_spectrograms(spectrograms, labels, save_path):
    """
    Save a visualization grid showing sample spectrograms from each class.
    Shows 3 Normal and 3 Anomaly examples.
    """
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    fig.suptitle('Radar STFT Spectrograms (32x32)\nNormal = Cars/People | Anomaly = Drones',
                 fontsize=15, fontweight='bold')
    
    normal_idx = np.where(labels == config.LABEL_NORMAL)[0]
    anomaly_idx = np.where(labels == config.LABEL_ANOMALY)[0]
    
    row_labels = [
        ('Normal (Car/Person)', normal_idx),
        ('Anomaly (Drone)', anomaly_idx),
    ]
    
    for row, (title_prefix, indices) in enumerate(row_labels):
        if len(indices) == 0:
            continue
        # Pick 3 evenly spaced samples
        step = max(1, len(indices) // 4)
        picks = [indices[step], indices[2 * step], indices[3 * step]]
        
        for col, idx in enumerate(picks):
            im = axes[row, col].imshow(
                spectrograms[idx], cmap='viridis', aspect='auto',
                interpolation='nearest'
            )
            axes[row, col].set_title(f'{title_prefix} #{col+1}', fontsize=11)
            axes[row, col].set_xlabel('Time Frame')
            axes[row, col].set_ylabel('Frequency Bin')
            plt.colorbar(im, ax=axes[row, col], fraction=0.046, pad=0.04)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved visualization -> {save_path}")


# ============================================================
# Main Pipeline
# ============================================================

def build_and_save_dataset():
    """
    Full preprocessing pipeline:
        1. Load RAD-DAR CSV files
        2. Optionally load DeepRadar subset  
        3. Generate STFT spectrograms (32x32)
        4. Normalize to [0, 1]
        5. Shuffle and split 80/20
        6. Save as .npz
    """
    print("=" * 65)
    print("  RADAR SIGNAL PREPROCESSING PIPELINE")
    print("=" * 65)
    
    # ----------------------------------------------------------
    # Step 1: Load RAD-DAR
    # ----------------------------------------------------------
    print("\n[1/6] Loading RAD-DAR dataset...")
    spectrograms, labels = load_raddar_dataset()
    n_total = len(spectrograms)
    n_normal = int(np.sum(labels == config.LABEL_NORMAL))
    n_anomaly = int(np.sum(labels == config.LABEL_ANOMALY))
    print(f"\n  RAD-DAR total: {n_total} samples")
    print(f"    Normal:  {n_normal}")
    print(f"    Anomaly: {n_anomaly}")
    
    # ----------------------------------------------------------
    # Step 2: Optional DeepRadar
    # ----------------------------------------------------------
    print("\n[2/6] DeepRadar subset (optional)...")
    if config.USE_DEEPRADAR:
        dr_specs, dr_labels = load_deepradar_subset()
        if dr_specs is not None and len(dr_specs) > 0:
            spectrograms = np.concatenate([spectrograms, dr_specs])
            labels = np.concatenate([labels, dr_labels])
            print(f"  Combined total: {len(spectrograms)} samples")
    else:
        print("  Skipped (USE_DEEPRADAR=False in config)")
    
    # ----------------------------------------------------------
    # Step 3: Validate shapes
    # ----------------------------------------------------------
    print(f"\n[3/6] Validating data...")
    assert spectrograms.shape[1:] == (config.SPEC_SIZE, config.SPEC_SIZE), \
        f"Shape mismatch: {spectrograms.shape}"
    assert len(spectrograms) == len(labels)
    assert spectrograms.min() >= 0.0 and spectrograms.max() <= 1.0 + 1e-6, \
        f"Normalization issue: min={spectrograms.min()}, max={spectrograms.max()}"
    print(f"  [OK] Shape: {spectrograms.shape} (float32)")
    print(f"  [OK] Value range: [{spectrograms.min():.4f}, {spectrograms.max():.4f}]")
    
    # ----------------------------------------------------------
    # Step 4: Shuffle
    # ----------------------------------------------------------  
    print(f"\n[4/6] Shuffling (seed={config.RANDOM_SEED})...")
    rng = np.random.RandomState(config.RANDOM_SEED)
    shuffle_idx = rng.permutation(len(spectrograms))
    spectrograms = spectrograms[shuffle_idx]
    labels = labels[shuffle_idx]
    print(f"  [OK] Shuffled {len(spectrograms)} samples")
    
    # ----------------------------------------------------------
    # Step 5: Train/Test Split
    # ----------------------------------------------------------
    print(f"\n[5/6] Splitting dataset ({config.TRAIN_SPLIT:.0%} train / {1-config.TRAIN_SPLIT:.0%} test)...")
    split_idx = int(len(spectrograms) * config.TRAIN_SPLIT)
    
    X_train = spectrograms[:split_idx]
    y_train = labels[:split_idx]
    X_test = spectrograms[split_idx:]
    y_test = labels[split_idx:]
    
    print(f"  Train: {len(X_train):>6} samples  (Normal: {int(np.sum(y_train==0)):>5}, Anomaly: {int(np.sum(y_train==1)):>5})")
    print(f"  Test:  {len(X_test):>6} samples  (Normal: {int(np.sum(y_test==0)):>5}, Anomaly: {int(np.sum(y_test==1)):>5})")
    
    # ----------------------------------------------------------
    # Step 6: Save
    # ----------------------------------------------------------
    print(f"\n[6/6] Saving processed dataset...")
    np.savez_compressed(
        config.PROCESSED_DATA_PATH,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
    )
    fsize_mb = os.path.getsize(config.PROCESSED_DATA_PATH) / (1024 * 1024)
    print(f"  [OK] Saved -> {config.PROCESSED_DATA_PATH}")
    print(f"  [OK] File size: {fsize_mb:.1f} MB")
    
    # ----------------------------------------------------------
    # Visualize
    # ----------------------------------------------------------
    print(f"\n[+] Generating spectrogram visualizations...")
    vis_path = os.path.join(config.PLOTS_DIR, "sample_spectrograms.png")
    visualize_spectrograms(spectrograms, labels, vis_path)
    
    # ----------------------------------------------------------
    # Summary
    # ----------------------------------------------------------
    print("\n" + "=" * 65)
    print("  PREPROCESSING COMPLETE")
    print("=" * 65)
    print(f"  Total samples:    {len(spectrograms)}")
    print(f"  Spectrogram size: {config.SPEC_SIZE}x{config.SPEC_SIZE}")
    print(f"  Train / Test:     {len(X_train)} / {len(X_test)}")
    print(f"  Output file:      {config.PROCESSED_DATA_PATH}")
    print(f"  Plots:            {vis_path}")
    print("=" * 65)
    
    return X_train, y_train, X_test, y_test


if __name__ == "__main__":
    build_and_save_dataset()
