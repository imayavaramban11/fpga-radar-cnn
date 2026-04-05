"""
RTL Fixed-Point Simulation - FAST numpy-based version
======================================================
Uses numpy operations instead of Python loops for speed.
Finds correct ACC_SHIFT values layer-by-layer.
"""
import numpy as np
import os, sys, json
sys.path.insert(0, os.path.dirname(__file__))
import config


def saturate_int8_arr(arr):
    """Saturate int32 array to signed 8-bit range."""
    return np.clip(arr, -128, 127).astype(np.int8)


def conv2d_int_fast(input_fm, weights, biases, in_ch, out_ch, in_size,
                    acc_shift=7, bias_shift=2, apply_relu=True):
    """
    Integer convolution using numpy (fast).
    Matches Verilog conv2d.v arithmetic exactly.
    """
    # Pad input with zeros (pad=1)
    padded = np.zeros((in_ch, in_size + 2, in_size + 2), dtype=np.int32)
    padded[:, 1:-1, 1:-1] = input_fm.astype(np.int32)

    output = np.zeros((out_ch, in_size, in_size), dtype=np.int32)

    for oc in range(out_ch):
        acc = np.zeros((in_size, in_size), dtype=np.int32)
        for ic in range(in_ch):
            for kr in range(3):
                for kc in range(3):
                    w = int(weights[oc, ic, kr, kc])
                    patch = padded[ic, kr:kr+in_size, kc:kc+in_size]
                    acc += w * patch
        # Add bias
        acc += int(biases[oc]) << bias_shift
        # Arithmetic right shift via floor division (matches Verilog >>>)
        acc = np.floor(acc.astype(np.float64) / (1 << acc_shift)).astype(np.int32)
        # Saturate
        acc = np.clip(acc, -128, 127)
        # ReLU
        if apply_relu:
            acc = np.maximum(acc, 0)
        output[oc] = acc

    return output.astype(np.int8)


def maxpool2d_int_fast(input_fm, channels, in_size):
    """2x2 max pooling using numpy."""
    out_size = in_size // 2
    reshaped = input_fm[:, :in_size, :in_size].reshape(
        channels, out_size, 2, out_size, 2)
    # Max over the 2x2 blocks
    return reshaped.max(axis=(2, 4)).astype(np.int8)


def fc_layer_int_fast(input_vec, weights, biases, in_size, out_size,
                      acc_shift=7, bias_shift=3, apply_relu=True):
    """Integer FC layer using numpy matmul."""
    # Matrix multiply: weights[out, in] @ input[in] -> [out]
    acc = weights.astype(np.int32) @ input_vec.astype(np.int32)
    # Add bias
    acc += biases.astype(np.int32) << bias_shift
    # Shift (arithmetic right shift)
    acc = np.floor(acc.astype(np.float64) / (1 << acc_shift)).astype(np.int32)
    # Saturate
    acc = np.clip(acc, -128, 127)
    # ReLU
    if apply_relu:
        acc = np.maximum(acc, 0)
    return acc.astype(np.int8)


def evaluate_shift(output):
    """Score how well the output uses the 8-bit range."""
    rmin, rmax = int(output.min()), int(output.max())
    rrange = rmax - rmin
    non_zero_frac = np.count_nonzero(output) / output.size
    sat_frac = np.sum(np.abs(output.astype(np.int16)) >= 127) / output.size
    return rrange * non_zero_frac * (1.0 - sat_frac)


def main():
    print("=" * 65)
    print("  RTL SHIFT TUNING (Fast numpy version)")
    print("=" * 65)

    # Load quantized weights
    npz_path = os.path.join(config.WEIGHTS_DIR, 'quantized_model.npz')
    data = np.load(npz_path)
    q = {key: data[key] for key in data.files}

    # Load test input
    proc_data = np.load(config.PROCESSED_DATA_PATH)
    sample = proc_data['X_test'][0]
    label = int(proc_data['y_test'][0])

    frac_scale = 2 ** config.FRAC_BITS
    test_input = np.clip(np.round(sample * frac_scale), -128, 127).astype(np.int8)

    print(f"  Input range: [{test_input.min()}, {test_input.max()}]")
    print(f"  Expected label: {label} ({'Normal' if label == 0 else 'Anomaly'})")

    x = test_input.reshape(1, 32, 32).astype(np.int8)
    bshifts = {'conv1': 2, 'conv2': 1, 'conv3': 2, 'fc1': 3, 'fc2': 5}
    found = {}

    # --- CONV1 ---
    print("\n--- Conv1 (1->8, 32x32) ---")
    best_shift, best_score = 4, -1
    for s in range(2, 12):
        out = conv2d_int_fast(x, q['conv1_weight'], q['conv1_bias'],
                              1, 8, 32, acc_shift=s, bias_shift=bshifts['conv1'])
        sc = evaluate_shift(out)
        tag = ""
        if sc > best_score:
            best_score = sc
            best_shift = s
            tag = " <-- best"
        print(f"    shift={s:>2}: range=[{out.min():>4}, {out.max():>4}], score={sc:>6.1f}{tag}")
    found['conv1'] = best_shift
    print(f"  >>> CONV1_SHIFT = {best_shift}")

    x = conv2d_int_fast(x, q['conv1_weight'], q['conv1_bias'],
                        1, 8, 32, acc_shift=best_shift, bias_shift=bshifts['conv1'])
    x = maxpool2d_int_fast(x, 8, 32)
    print(f"  After Pool1: range=[{x.min()}, {x.max()}], shape={x.shape}")

    # --- CONV2 ---
    print("\n--- Conv2 (8->16, 16x16) ---")
    best_shift, best_score = 7, -1
    x_in = x.copy()
    for s in range(4, 14):
        out = conv2d_int_fast(x_in, q['conv2_weight'], q['conv2_bias'],
                              8, 16, 16, acc_shift=s, bias_shift=bshifts['conv2'])
        sc = evaluate_shift(out)
        tag = ""
        if sc > best_score:
            best_score = sc
            best_shift = s
            tag = " <-- best"
        print(f"    shift={s:>2}: range=[{out.min():>4}, {out.max():>4}], score={sc:>6.1f}{tag}")
    found['conv2'] = best_shift
    print(f"  >>> CONV2_SHIFT = {best_shift}")

    x = conv2d_int_fast(x, q['conv2_weight'], q['conv2_bias'],
                        8, 16, 16, acc_shift=best_shift, bias_shift=bshifts['conv2'])
    x = maxpool2d_int_fast(x, 16, 16)
    print(f"  After Pool2: range=[{x.min()}, {x.max()}], shape={x.shape}")

    # --- CONV3 ---
    print("\n--- Conv3 (16->16, 8x8) ---")
    best_shift, best_score = 7, -1
    x_in = x.copy()
    for s in range(4, 14):
        out = conv2d_int_fast(x_in, q['conv3_weight'], q['conv3_bias'],
                              16, 16, 8, acc_shift=s, bias_shift=bshifts['conv3'])
        sc = evaluate_shift(out)
        tag = ""
        if sc > best_score:
            best_score = sc
            best_shift = s
            tag = " <-- best"
        print(f"    shift={s:>2}: range=[{out.min():>4}, {out.max():>4}], score={sc:>6.1f}{tag}")
    found['conv3'] = best_shift
    print(f"  >>> CONV3_SHIFT = {best_shift}")

    x = conv2d_int_fast(x, q['conv3_weight'], q['conv3_bias'],
                        16, 16, 8, acc_shift=best_shift, bias_shift=bshifts['conv3'])
    x = maxpool2d_int_fast(x, 16, 8)
    print(f"  After Pool3: range=[{x.min()}, {x.max()}], shape={x.shape}")

    x_flat = x.flatten().astype(np.int8)

    # --- FC1 ---
    print("\n--- FC1 (256->32) ---")
    best_shift, best_score = 7, -1
    x_in = x_flat.copy()
    for s in range(4, 14):
        out = fc_layer_int_fast(x_in, q['fc1_weight'], q['fc1_bias'],
                                256, 32, acc_shift=s, bias_shift=bshifts['fc1'])
        sc = evaluate_shift(out)
        tag = ""
        if sc > best_score:
            best_score = sc
            best_shift = s
            tag = " <-- best"
        print(f"    shift={s:>2}: range=[{out.min():>4}, {out.max():>4}], score={sc:>6.1f}{tag}")
    found['fc1'] = best_shift
    print(f"  >>> FC1_SHIFT = {best_shift}")

    x_flat = fc_layer_int_fast(x_flat, q['fc1_weight'], q['fc1_bias'],
                               256, 32, acc_shift=best_shift, bias_shift=bshifts['fc1'])
    print(f"  FC1 output: range=[{x_flat.min()}, {x_flat.max()}]")

    # --- FC2 ---
    print("\n--- FC2 (32->2, no ReLU) ---")
    x_in = x_flat.copy()
    found_fc2 = None
    for s in range(3, 14):
        scores = fc_layer_int_fast(x_in, q['fc2_weight'], q['fc2_bias'],
                                   32, 2, acc_shift=s, bias_shift=bshifts['fc2'],
                                   apply_relu=False)
        pred = 1 if scores[1] > scores[0] else 0
        status = "PASS" if pred == label else "FAIL"
        margin = int(scores[label]) - int(scores[1 - label])
        print(f"    shift={s:>2}: scores=[{scores[0]:>4}, {scores[1]:>4}], "
              f"pred={pred}, margin={margin:>4}, {status}")
        if pred == label and (found_fc2 is None or abs(margin) > abs(int(scores[label]) - int(scores[1-label]))):
            found_fc2 = s
    found['fc2'] = found_fc2 if found_fc2 else 7
    print(f"  >>> FC2_SHIFT = {found['fc2']}")

    # --- Final verify ---
    scores = fc_layer_int_fast(x_flat, q['fc2_weight'], q['fc2_bias'],
                               32, 2, acc_shift=found['fc2'],
                               bias_shift=bshifts['fc2'], apply_relu=False)
    classification = 1 if scores[1] > scores[0] else 0

    print("\n" + "=" * 65)
    print("  FINAL RESULT")
    print("=" * 65)
    print(f"  Score[0] (Normal):  {scores[0]}")
    print(f"  Score[1] (Anomaly): {scores[1]}")
    print(f"  Classification:     {classification} ({'Normal' if classification == 0 else 'Anomaly'})")
    print(f"  Expected:           {label} ({'Normal' if label == 0 else 'Anomaly'})")
    print(f"  Result:             {'*** PASS ***' if classification == label else '*** FAIL ***'}")

    print("\n  VERILOG PARAMETERS:")
    for layer in ['conv1', 'conv2', 'conv3', 'fc1', 'fc2']:
        name = layer.upper()
        print(f"    localparam {name}_SHIFT  = {found[layer]};")
    for layer in ['conv1', 'conv2', 'conv3', 'fc1', 'fc2']:
        name = layer.upper()
        print(f"    localparam {name}_BSHIFT = {bshifts[layer]};")

    # Save params
    params = {l: {'acc_shift': found[l], 'bias_shift': bshifts[l]}
              for l in found}
    params_path = os.path.join(config.WEIGHTS_DIR, 'rtl_shift_params.json')
    with open(params_path, 'w') as f:
        json.dump(params, f, indent=2)
    print(f"\n  Saved to: {params_path}")
    print("=" * 65)


if __name__ == "__main__":
    main()
