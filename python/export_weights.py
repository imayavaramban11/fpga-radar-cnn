"""
Weight Export Script for Verilog RTL
=====================================
Reads quantized model weights and generates hardware-ready files:

1. weights.vh   -- Verilog/SystemVerilog parameter definitions
2. conv1.mem    -- Hex memory files for $readmemh
3. conv2.mem
4. conv3.mem
5. fc1.mem
6. fc2.mem
7. weights.json -- Full weights dump for debugging
8. test_input.mem -- Sample spectrogram in Q4.4 for testbench

Hex Format:
    Signed 8-bit values in two's complement hex.
    -1  -> FF
    -128 -> 80
    0   -> 00
    127 -> 7F

Usage:
    python export_weights.py
"""
import os
import sys
import json
import numpy as np

import config


# ============================================================
# Utility Functions
# ============================================================

def int8_to_hex(val):
    """
    Convert signed 8-bit integer to 2-digit hex string.
    Uses two's complement for negative values.
    
    Examples:
        0   -> '00'
        127 -> '7F'
        -1  -> 'FF'
        -128 -> '80'
    """
    return format(int(val) & 0xFF, '02X')


def int8_to_verilog_literal(val):
    """
    Convert signed 8-bit integer to Verilog signed hex literal.
    
    Examples:
        5   -> "8'sh05"
        -3  -> "8'shFD"
    """
    return f"8'sh{int8_to_hex(val)}"


# ============================================================
# Load Quantized Weights
# ============================================================

def load_quantized_data():
    """
    Load quantized weights from the npz file and metadata from JSON.
    
    Returns:
        weights: dict of numpy int8 arrays
        meta: dict with scale factors and stats
    """
    npz_path = os.path.join(config.WEIGHTS_DIR, 'quantized_model.npz')
    meta_path = os.path.join(config.WEIGHTS_DIR, 'quantization_meta.json')
    
    if not os.path.exists(npz_path):
        print(f"ERROR: {npz_path} not found. Run quantize.py first.")
        sys.exit(1)
    
    data = np.load(npz_path)
    weights = {key: data[key] for key in data.files}
    
    with open(meta_path, 'r') as f:
        meta = json.load(f)
    
    return weights, meta


# ============================================================
# Generate Verilog Header (weights.vh)
# ============================================================

def generate_verilog_header(weights, meta, output_path):
    """
    Generate SystemVerilog parameter file with all quantized weights.
    
    Format:
        parameter signed [7:0] CONV1_WEIGHT [0:71] = '{
            8'sh05, 8'shFD, ...
        };
    """
    scales = meta['scale_factors']
    
    lines = []
    lines.append("//============================================================")
    lines.append("// AUTO-GENERATED -- Quantized Weights for Radar CNN")
    lines.append("// Format: Q4.4 (8-bit signed, 4 integer + 4 fractional bits)")
    lines.append("// Method: Symmetric per-layer quantization")
    lines.append("// DO NOT EDIT MANUALLY")
    lines.append("//============================================================")
    lines.append("")
    
    # ----------------------------------------------------------
    # Layer dimension parameters
    # ----------------------------------------------------------
    lines.append("// ---- Layer Dimensions ----")
    lines.append("parameter CONV1_IN_CH  = 1;")
    lines.append("parameter CONV1_OUT_CH = 8;")
    lines.append("parameter CONV1_K      = 3;")
    lines.append("")
    lines.append("parameter CONV2_IN_CH  = 8;")
    lines.append("parameter CONV2_OUT_CH = 16;")
    lines.append("parameter CONV2_K      = 3;")
    lines.append("")
    lines.append("parameter CONV3_IN_CH  = 16;")
    lines.append("parameter CONV3_OUT_CH = 16;")
    lines.append("parameter CONV3_K      = 3;")
    lines.append("")
    lines.append("parameter FC1_IN  = 256;")
    lines.append("parameter FC1_OUT = 32;")
    lines.append("")
    lines.append("parameter FC2_IN  = 32;")
    lines.append("parameter FC2_OUT = 2;")
    lines.append("")
    
    # ----------------------------------------------------------
    # Scale factors (as comments for reference)
    # ----------------------------------------------------------
    lines.append("// ---- Scale Factors (for software reference) ----")
    for key, val in scales.items():
        lines.append(f"// {key} = {val:.6f}")
    lines.append("")
    
    # ----------------------------------------------------------
    # Weight and bias arrays
    # ----------------------------------------------------------
    layer_configs = [
        ('CONV1', 'conv1_weight', 'conv1_bias'),
        ('CONV2', 'conv2_weight', 'conv2_bias'),
        ('CONV3', 'conv3_weight', 'conv3_bias'),
        ('FC1',   'fc1_weight',   'fc1_bias'),
        ('FC2',   'fc2_weight',   'fc2_bias'),
    ]
    
    for prefix, w_key, b_key in layer_configs:
        w = weights[w_key].flatten()
        b = weights[b_key].flatten()
        
        # Weight array
        w_shape = weights[w_key].shape
        lines.append(f"// ---- {prefix} Weights ----")
        lines.append(f"// Shape: {list(w_shape)}, Total: {len(w)}")
        lines.append(f"// Scale: {scales.get(w_key + '_scale', 'N/A')}")
        lines.append(f"parameter signed [7:0] {prefix}_WEIGHT [0:{len(w)-1}] = '{{")
        
        # Write values in rows of 16
        for i in range(0, len(w), 16):
            chunk = w[i:i+16]
            vals = ", ".join(int8_to_verilog_literal(v) for v in chunk)
            comma = "," if i + 16 < len(w) else ""
            lines.append(f"    {vals}{comma}")
        
        lines.append("};")
        lines.append("")
        
        # Bias array
        lines.append(f"// ---- {prefix} Bias ----")
        lines.append(f"// Size: {len(b)}")
        lines.append(f"// Scale: {scales.get(b_key + '_scale', 'N/A')}")
        vals = ", ".join(int8_to_verilog_literal(v) for v in b)
        lines.append(f"parameter signed [7:0] {prefix}_BIAS [0:{len(b)-1}] = '{{")
        lines.append(f"    {vals}")
        lines.append("};")
        lines.append("")
    
    # Write file
    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))
    
    print(f"  [OK] Verilog header -> {output_path}")
    print(f"       ({len(lines)} lines)")


# ============================================================
# Generate Memory Files (.mem)
# ============================================================

def generate_mem_file(data_flat, output_path, layer_name=""):
    """
    Generate $readmemh compatible hex file.
    One hex value per line, two's complement for signed values.
    
    Args:
        data_flat: 1D numpy array of int8 values
        output_path: output file path
        layer_name: name for header comment
    """
    lines = []
    lines.append(f"// {layer_name} -- {len(data_flat)} values")
    lines.append(f"// Format: 8-bit signed hex (two's complement)")
    
    for val in data_flat:
        lines.append(int8_to_hex(val))
    
    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))
    
    print(f"  [OK] {os.path.basename(output_path):<15} -> {len(data_flat):>6} values")


def generate_all_mem_files(weights, output_dir):
    """Generate .mem files for all layers (weights + biases combined per layer)."""
    
    layer_files = [
        ('conv1', 'conv1_weight', 'conv1_bias'),
        ('conv2', 'conv2_weight', 'conv2_bias'),
        ('conv3', 'conv3_weight', 'conv3_bias'),
        ('fc1',   'fc1_weight',   'fc1_bias'),
        ('fc2',   'fc2_weight',   'fc2_bias'),
    ]
    
    for name, w_key, b_key in layer_files:
        w = weights[w_key].flatten()
        b = weights[b_key].flatten()
        
        # Combine weights and biases: weights first, then biases
        combined = np.concatenate([w, b])
        
        mem_path = os.path.join(output_dir, f'{name}.mem')
        generate_mem_file(combined, mem_path, layer_name=f"{name} weights+bias")


# ============================================================
# Generate JSON Debug File
# ============================================================

def generate_json_weights(weights, meta, output_path):
    """
    Generate a JSON file with all weights organized by layer.
    Useful for debugging and Python-based verification.
    """
    json_data = {
        'description': 'Quantized Radar CNN weights (8-bit signed integer)',
        'format': 'Q4.4 symmetric per-layer quantization',
        'quant_config': meta['quant_config'],
        'scale_factors': meta['scale_factors'],
        'layers': {}
    }
    
    layer_configs = [
        ('conv1', 'conv1_weight', 'conv1_bias'),
        ('conv2', 'conv2_weight', 'conv2_bias'),
        ('conv3', 'conv3_weight', 'conv3_bias'),
        ('fc1',   'fc1_weight',   'fc1_bias'),
        ('fc2',   'fc2_weight',   'fc2_bias'),
    ]
    
    for name, w_key, b_key in layer_configs:
        w = weights[w_key]
        b = weights[b_key]
        
        json_data['layers'][name] = {
            'weight': {
                'shape': list(w.shape),
                'values': w.flatten().tolist(),
                'scale': meta['scale_factors'].get(f'{w_key}_scale', None),
                'min': int(w.min()),
                'max': int(w.max()),
            },
            'bias': {
                'shape': list(b.shape),
                'values': b.flatten().tolist(),
                'scale': meta['scale_factors'].get(f'{b_key}_scale', None),
                'min': int(b.min()),
                'max': int(b.max()),
            }
        }
    
    with open(output_path, 'w') as f:
        json.dump(json_data, f, indent=2)
    
    fsize = os.path.getsize(output_path) / 1024
    print(f"  [OK] JSON weights -> {output_path} ({fsize:.1f} KB)")


# ============================================================
# Generate Test Input (.mem)
# ============================================================

def generate_test_input(output_path):
    """
    Take one test sample, convert to Q4.4 fixed-point, and save as .mem file.
    
    Q4.4 conversion for input:
        Input is normalized to [0, 1]
        X_q = clamp(round(X * 2^FRAC_BITS), -128, 127)
             = clamp(round(X * 16), -128, 127)
        
        Since input is [0,1], output range is [0, 16],
        which fits comfortably in signed 8-bit.
    """
    # Load test data
    data = np.load(config.PROCESSED_DATA_PATH)
    X_test = data['X_test']
    y_test = data['y_test']
    
    # Pick first test sample
    sample = X_test[0]      # shape: (32, 32)
    label = int(y_test[0])
    
    # Quantize to Q4.4: multiply by 2^FRAC_BITS = 16
    frac_scale = 2 ** config.FRAC_BITS  # 16
    sample_q = np.clip(np.round(sample * frac_scale), -128, 127).astype(np.int8)
    
    # Flatten row by row (row-major order for Verilog $readmemh)
    flat = sample_q.flatten()
    
    lines = []
    lines.append(f"// Test input sample -- Label: {label} ({'Normal' if label == 0 else 'Anomaly'})")
    lines.append(f"// Shape: {config.SPEC_SIZE}x{config.SPEC_SIZE} = {len(flat)} values")
    lines.append(f"// Format: Q4.4 fixed-point (scale = {frac_scale})")
    lines.append(f"// Row-major order: pixel[0][0], pixel[0][1], ..., pixel[31][31]")
    
    for i, val in enumerate(flat):
        lines.append(int8_to_hex(val))
    
    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))
    
    print(f"  [OK] Test input -> {output_path}")
    print(f"       Label: {label} ({'Normal' if label == 0 else 'Anomaly'})")
    print(f"       Shape: {config.SPEC_SIZE}x{config.SPEC_SIZE} = {len(flat)} values")
    print(f"       Q4.4 range: [{int(sample_q.min())}, {int(sample_q.max())}]")
    
    return label


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 65)
    print("  RADAR CNN -- WEIGHT EXPORT FOR VERILOG")
    print("=" * 65)
    
    # ----------------------------------------------------------
    # Step 1: Load quantized weights
    # ----------------------------------------------------------
    print("\n[1/5] Loading quantized weights...")
    weights, meta = load_quantized_data()
    
    for key in sorted(weights.keys()):
        w = weights[key]
        print(f"  {key:<20} shape={str(list(w.shape)):<20} dtype={w.dtype}")
    
    # ----------------------------------------------------------
    # Step 2: Generate Verilog header
    # ----------------------------------------------------------
    print("\n[2/5] Generating Verilog parameter header...")
    
    vh_output = os.path.join(config.WEIGHTS_DIR, 'weights.vh')
    generate_verilog_header(weights, meta, vh_output)
    
    # Also copy to rtl/include/ for the RTL project
    rtl_include_dir = os.path.join(config.PROJECT_ROOT, 'rtl', 'include')
    os.makedirs(rtl_include_dir, exist_ok=True)
    
    vh_rtl = os.path.join(rtl_include_dir, 'weights.vh')
    import shutil
    shutil.copy2(vh_output, vh_rtl)
    print(f"  [OK] Also copied to -> {vh_rtl}")
    
    # ----------------------------------------------------------
    # Step 3: Generate .mem files
    # ----------------------------------------------------------
    print("\n[3/5] Generating memory files (.mem)...")
    generate_all_mem_files(weights, config.WEIGHTS_DIR)
    
    # ----------------------------------------------------------
    # Step 4: Generate JSON debug file
    # ----------------------------------------------------------
    print("\n[4/5] Generating JSON weights file...")
    json_path = os.path.join(config.WEIGHTS_DIR, 'weights.json')
    generate_json_weights(weights, meta, json_path)
    
    # ----------------------------------------------------------
    # Step 5: Generate test input
    # ----------------------------------------------------------
    print("\n[5/5] Generating test input for testbench...")
    
    tb_dir = os.path.join(config.PROJECT_ROOT, 'tb')
    os.makedirs(tb_dir, exist_ok=True)
    
    test_input_path = os.path.join(tb_dir, 'test_input.mem')
    expected_label = generate_test_input(test_input_path)
    
    # ----------------------------------------------------------
    # Summary
    # ----------------------------------------------------------
    print("\n" + "=" * 65)
    print("  EXPORT COMPLETE")
    print("=" * 65)
    print(f"  Files generated:")
    print(f"    outputs/weights/weights.vh      Verilog parameters")
    print(f"    outputs/weights/conv1.mem        Conv1 weights+bias")
    print(f"    outputs/weights/conv2.mem        Conv2 weights+bias")
    print(f"    outputs/weights/conv3.mem        Conv3 weights+bias")
    print(f"    outputs/weights/fc1.mem          FC1 weights+bias")
    print(f"    outputs/weights/fc2.mem          FC2 weights+bias")
    print(f"    outputs/weights/weights.json     Debug JSON")
    print(f"    rtl/include/weights.vh           RTL copy")
    print(f"    tb/test_input.mem                Test sample (label={expected_label})")
    print(f"\n  All values are 8-bit signed integers (two's complement).")
    print(f"  Compatible with Verilog $readmemh and parameter syntax.")
    print("=" * 65)
    
    # ----------------------------------------------------------
    # Print Q4.4 fixed-point explanation
    # ----------------------------------------------------------
    print("\n" + "-" * 65)
    print("  Q4.4 FIXED-POINT FORMAT REFERENCE")
    print("-" * 65)
    print("""
  Bit layout: [S][I3][I2][I1][F1][F2][F3][F4]
  
  S  = Sign bit (1 = negative, 0 = positive)
  I3-I1 = 3 integer bits
  F1-F4 = 4 fractional bits
  
  Range:      [-8.0, +7.9375]
  Resolution: 1/16 = 0.0625
  
  Examples:
    Decimal   Binary      Hex   Integer Value
    +1.0      0001_0000   10    16
    +0.5      0000_1000   08    8
    +0.25     0000_0100   04    4
    +0.0625   0000_0001   01    1
    -1.0      1111_0000   F0    -16
    -0.5      1111_1000   F8    -8
    
  Conversion to hardware integer:
    value_int = round(value_float * 16)
    
  Conversion back to float:
    value_float = value_int / 16.0
    
  Overflow handling:
    All values are clamped (saturated) to [-128, 127].
    If a computation result exceeds this range, it is clipped
    to the nearest valid value (saturation arithmetic).
    
  Multiplication:
    Two Q4.4 values multiplied give a Q8.8 result (16-bit).
    The accumulator should be at least 16 bits wide.
    After accumulation, right-shift by FRAC_BITS (4) to get
    the result back in Q4.4 format.
""")
    print("-" * 65)


if __name__ == "__main__":
    main()
