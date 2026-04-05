"""
Quantization Script for Radar CNN Model
========================================
Converts trained float32 model to 8-bit signed integer (Q4.4 fixed-point).

Quantization Method: Symmetric Per-Layer Quantization
    scale = 127 / max(|W|)
    W_q = clamp(round(W * scale), -128, 127)

Bias Handling:
    In a quantized layer:  Y = W_q * X_q + B_q
    
    The multiply-accumulate (MAC) produces results at scale = s_w * s_x
    where s_w is the weight scale and s_x is the input/activation scale.
    
    For the bias to be added correctly to the accumulator:
        B_q = clamp(round(B * s_w * s_x), -128, 127)
    
    However, the combined scale (s_w * s_x) can be large, potentially
    pushing bias values outside 8-bit range. In that case we use 16-bit
    bias storage in the Verilog implementation.
    
    For quantized inference VALIDATION in Python, we use the simpler 
    approach of independently quantizing bias with its own scale, then
    dequantizing back to float. This accurately measures quantization
    error without needing to model the full fixed-point pipeline.

Q4.4 Fixed-Point Format:
    - 8 bits total: 1 sign + 3 integer + 4 fractional
    - Range: [-8.0, +7.9375]
    - Resolution: 1/16 = 0.0625
    - For input data: X_q = clamp(round(X * 16), -128, 127)
    - For weights: per-layer scale to maximize dynamic range

Usage:
    python quantize.py
"""
import os
import sys
import copy
import json
import numpy as np
import torch
import torch.nn as nn

import config
from model import RadarCNN
from dataset import get_dataloaders


# ============================================================
# Quantization Core Functions
# ============================================================

def symmetric_quantize(tensor, num_bits=8):
    """
    Symmetric per-tensor quantization to signed integer.
    
    Args:
        tensor: torch.Tensor (float32)
        num_bits: bit width (default 8)
    
    Returns:
        quantized: torch.Tensor (int values as float for compatibility)
        scale: float (the quantization scale factor)
    
    Formula:
        scale = (2^(n-1) - 1) / max(|tensor|)     = 127 / max(|tensor|)
        q = clamp(round(tensor * scale), -128, 127)
    """
    qmin = -(2 ** (num_bits - 1))       # -128
    qmax = 2 ** (num_bits - 1) - 1      # 127
    
    max_abs = tensor.abs().max().item()
    if max_abs < 1e-10:
        # All zeros or near-zero
        scale = 1.0
    else:
        scale = qmax / max_abs           # 127 / max(|W|)
    
    # Quantize
    quantized = torch.clamp(torch.round(tensor * scale), qmin, qmax)
    
    return quantized, scale


def dequantize(quantized_tensor, scale):
    """
    Dequantize: convert integer values back to float approximation.
    
    Formula:
        W_approx = W_q / scale
    """
    return quantized_tensor.float() / scale


# ============================================================
# Model Quantization
# ============================================================

LAYER_NAMES = ['conv1', 'conv2', 'conv3', 'fc1', 'fc2']


def quantize_model_weights(model):
    """
    Quantize all weights and biases in the model.
    
    Returns:
        quantized_data: dict mapping layer names to quantized tensors
        scale_factors: dict mapping layer names to scale factors
        stats: dict with quantization statistics
    """
    quantized_data = {}
    scale_factors = {}
    stats = {}
    
    print("\n  Per-layer quantization:")
    print("  " + "-" * 72)
    print(f"  {'Layer':<10} {'Param':<8} {'Shape':<20} {'Scale':>10} {'Min':>6} {'Max':>6} {'Abs Range':>12}")
    print("  " + "-" * 72)
    
    for name in LAYER_NAMES:
        layer = getattr(model, name)
        
        # --- Quantize weights ---
        w = layer.weight.data
        w_q, w_scale = symmetric_quantize(w, num_bits=config.QUANT_BITS)
        
        quantized_data[f'{name}_weight'] = w_q.clone()
        scale_factors[f'{name}_weight_scale'] = w_scale
        
        w_min = int(w_q.min().item())
        w_max = int(w_q.max().item())
        w_orig_range = f"[{w.min().item():.4f}, {w.max().item():.4f}]"
        
        print(f"  {name:<10} {'weight':<8} {str(list(w.shape)):<20} {w_scale:>10.4f} {w_min:>6} {w_max:>6} {w_orig_range:>12}")
        
        # --- Quantize bias ---
        b = layer.bias.data
        b_q, b_scale = symmetric_quantize(b, num_bits=config.QUANT_BITS)
        
        quantized_data[f'{name}_bias'] = b_q.clone()
        scale_factors[f'{name}_bias_scale'] = b_scale
        
        b_min = int(b_q.min().item())
        b_max = int(b_q.max().item())
        b_orig_range = f"[{b.min().item():.4f}, {b.max().item():.4f}]"
        
        print(f"  {'':<10} {'bias':<8} {str(list(b.shape)):<20} {b_scale:>10.4f} {b_min:>6} {b_max:>6} {b_orig_range:>12}")
        
        # Stats
        stats[name] = {
            'weight_shape': list(w.shape),
            'weight_scale': w_scale,
            'weight_qmin': w_min,
            'weight_qmax': w_max,
            'weight_orig_min': float(w.min()),
            'weight_orig_max': float(w.max()),
            'bias_shape': list(b.shape),
            'bias_scale': b_scale,
            'bias_qmin': b_min,
            'bias_qmax': b_max,
            'bias_orig_min': float(b.min()),
            'bias_orig_max': float(b.max()),
        }
    
    print("  " + "-" * 72)
    
    return quantized_data, scale_factors, stats


def create_fake_quantized_model(model):
    """
    Create a model with fake-quantized weights for accuracy validation.
    
    Each weight is: quantize -> dequantize (introduces quantization error)
    This is the standard way to measure accuracy impact of quantization
    without implementing full fixed-point arithmetic.
    
    Returns:
        q_model: model with quantized-then-dequantized weights
    """
    q_model = copy.deepcopy(model)
    
    for name in LAYER_NAMES:
        layer = getattr(q_model, name)
        
        # Fake-quantize weights
        w_q, w_scale = symmetric_quantize(layer.weight.data)
        layer.weight.data = dequantize(w_q, w_scale)
        
        # Fake-quantize bias
        b_q, b_scale = symmetric_quantize(layer.bias.data)
        layer.bias.data = dequantize(b_q, b_scale)
    
    return q_model


# ============================================================
# Evaluation
# ============================================================

def evaluate_model(model, loader, device='cpu'):
    """
    Evaluate model accuracy on a dataloader.
    
    Returns:
        accuracy: float (percentage)
        correct: int
        total: int
    """
    model.eval()
    model.to(device)
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    accuracy = 100.0 * correct / total
    return accuracy, correct, total


# ============================================================
# Save Quantized Data
# ============================================================

def save_quantized_weights(quantized_data, scale_factors, stats, save_dir):
    """
    Save quantized weights, scales, and stats to npz file.
    This is consumed by export_weights.py for Verilog generation.
    """
    save_dict = {}
    
    # Save quantized tensors as numpy arrays
    for key, tensor in quantized_data.items():
        save_dict[key] = tensor.numpy().astype(np.int8)
    
    # Save scale factors
    scale_array = np.array(
        [(k, v) for k, v in scale_factors.items()],
        dtype=[('name', 'U50'), ('value', 'f8')]
    )
    
    np.savez(
        os.path.join(save_dir, 'quantized_model.npz'),
        **save_dict,
    )
    
    # Save scale factors and stats as JSON
    export_meta = {
        'scale_factors': {k: float(v) for k, v in scale_factors.items()},
        'layer_stats': stats,
        'quant_config': {
            'bits': config.QUANT_BITS,
            'frac_bits': config.FRAC_BITS,
            'method': 'symmetric_per_layer',
            'format': 'Q4.4 (signed 8-bit)',
        }
    }
    
    meta_path = os.path.join(save_dir, 'quantization_meta.json')
    with open(meta_path, 'w') as f:
        json.dump(export_meta, f, indent=2)
    
    print(f"  [OK] Quantized weights -> {save_dir}/quantized_model.npz")
    print(f"  [OK] Quantization metadata -> {meta_path}")


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 65)
    print("  RADAR CNN -- QUANTIZATION PIPELINE")
    print("=" * 65)
    
    device = 'cpu'
    
    # ----------------------------------------------------------
    # Step 1: Load trained model
    # ----------------------------------------------------------
    print("\n[1/5] Loading trained model...")
    
    model = RadarCNN()
    best_model_path = os.path.join(config.MODEL_DIR, 'best_model.pth')
    
    checkpoint = torch.load(best_model_path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"  Loaded from checkpoint (epoch {checkpoint.get('epoch', '?')})")
    else:
        model.load_state_dict(checkpoint)
        print(f"  Loaded state_dict")
    
    model.eval()
    print(f"  Parameters: {model.count_parameters():,}")
    
    # ----------------------------------------------------------
    # Step 2: Evaluate float model
    # ----------------------------------------------------------
    print("\n[2/5] Evaluating original float32 model...")
    
    _, test_loader = get_dataloaders(config.BATCH_SIZE)
    
    float_acc, float_correct, float_total = evaluate_model(model, test_loader, device)
    print(f"  Float32 accuracy: {float_acc:.2f}% ({float_correct}/{float_total})")
    
    # ----------------------------------------------------------
    # Step 3: Quantize weights
    # ----------------------------------------------------------
    print("\n[3/5] Quantizing to {}-bit (Q{}.{} fixed-point)...".format(
        config.QUANT_BITS, config.QUANT_BITS - config.FRAC_BITS, config.FRAC_BITS))
    
    quantized_data, scale_factors, stats = quantize_model_weights(model)
    
    # Print summary 
    total_params = sum(t.numel() for t in quantized_data.values())
    total_bytes = total_params  # 1 byte per parameter (int8)
    print(f"\n  Total quantized parameters: {total_params:,}")
    print(f"  Model size (int8): {total_bytes/1024:.1f} KB")
    
    # ----------------------------------------------------------
    # Step 4: Validate quantized accuracy (fake quantization)
    # ----------------------------------------------------------
    print("\n[4/5] Validating quantized model accuracy...")
    
    q_model = create_fake_quantized_model(model)
    quant_acc, quant_correct, quant_total = evaluate_model(q_model, test_loader, device)
    
    acc_drop = float_acc - quant_acc
    
    print(f"  Quantized accuracy: {quant_acc:.2f}% ({quant_correct}/{quant_total})")
    print(f"\n  +---------------------------------------+")
    print(f"  |  QUANTIZATION ACCURACY COMPARISON      |")
    print(f"  +---------------------------------------+")
    print(f"  |  Float32:    {float_acc:>6.2f}%                 |")
    print(f"  |  Int8 (Q4.4): {quant_acc:>6.2f}%                |")
    print(f"  |  Accuracy drop: {acc_drop:>+6.2f}%              |")
    print(f"  +---------------------------------------+")
    
    if abs(acc_drop) < 2.0:
        print("  Status: EXCELLENT - minimal quantization error")
    elif abs(acc_drop) < 5.0:
        print("  Status: ACCEPTABLE - within tolerance")
    else:
        print("  Status: WARNING - significant accuracy drop, consider calibration")
    
    # ----------------------------------------------------------
    # Step 5: Save quantized weights
    # ----------------------------------------------------------
    print("\n[5/5] Saving quantized weights...")
    
    save_quantized_weights(quantized_data, scale_factors, stats, config.WEIGHTS_DIR)
    
    # ----------------------------------------------------------
    # Done
    # ----------------------------------------------------------
    print("\n" + "=" * 65)
    print("  QUANTIZATION COMPLETE")
    print("=" * 65)
    print(f"  Original accuracy:  {float_acc:.2f}%")
    print(f"  Quantized accuracy: {quant_acc:.2f}%")
    print(f"  Accuracy drop:      {acc_drop:+.2f}%")
    print(f"  Format:             Q{config.QUANT_BITS - config.FRAC_BITS}.{config.FRAC_BITS} ({config.QUANT_BITS}-bit signed)")
    print(f"  Output:             {config.WEIGHTS_DIR}/")
    print(f"\n  Next: Run export_weights.py to generate Verilog files")
    print("=" * 65)


if __name__ == "__main__":
    main()
