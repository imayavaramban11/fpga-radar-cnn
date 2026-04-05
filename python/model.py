"""
Lightweight CNN Model for Radar Anomaly Detection.
Designed for FPGA deployment -- no BatchNorm, no Dropout.

Architecture (LOCKED):
    Conv2D(1->8, 3x3, pad=1) + ReLU + MaxPool(2x2)    -> 8x16x16
    Conv2D(8->16, 3x3, pad=1) + ReLU + MaxPool(2x2)   -> 16x8x8
    Conv2D(16->16, 3x3, pad=1) + ReLU + MaxPool(2x2)  -> 16x4x4
    Flatten -> 256
    FC(256->32) + ReLU
    FC(32->2)

Total parameters: ~11,858 (very FPGA-friendly)

Usage:
    from model import RadarCNN
    model = RadarCNN()
"""
import torch
import torch.nn as nn


class RadarCNN(nn.Module):
    """
    Hardware-friendly CNN for binary radar anomaly classification.
    
    Input:  (B, 1, 32, 32) -- single-channel 32x32 spectrogram
    Output: (B, 2)         -- logits for [Normal, Anomaly]
    
    Constraints for FPGA mapping:
        - No batch normalization (hard to implement in hardware)
        - No dropout (inference-only, not needed)
        - Only Conv2d, ReLU, MaxPool2d, Linear -- all have direct RTL equivalents
        - Small channel counts (max 16) to limit multiplier usage
    """
    
    def __init__(self):
        super(RadarCNN, self).__init__()
        
        # ---- Convolutional Feature Extractor ----
        
        # Block 1: 1x32x32 -> 8x16x16
        self.conv1 = nn.Conv2d(
            in_channels=1, out_channels=8,
            kernel_size=3, stride=1, padding=1, bias=True
        )
        
        # Block 2: 8x16x16 -> 16x8x8
        self.conv2 = nn.Conv2d(
            in_channels=8, out_channels=16,
            kernel_size=3, stride=1, padding=1, bias=True
        )
        
        # Block 3: 16x8x8 -> 16x4x4
        self.conv3 = nn.Conv2d(
            in_channels=16, out_channels=16,
            kernel_size=3, stride=1, padding=1, bias=True
        )
        
        # Shared activation and pooling
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # ---- Classifier ----
        
        # After 3 pools: 32->16->8->4, with 16 channels: 16x4x4 = 256
        self.fc1 = nn.Linear(16 * 4 * 4, 32)   # 256 -> 32
        self.fc2 = nn.Linear(32, 2)              # 32  -> 2
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: tensor of shape (B, 1, 32, 32)
        Returns:
            logits: tensor of shape (B, 2)
        """
        # Conv Block 1: (B,1,32,32) -> (B,8,32,32) -> (B,8,16,16)
        x = self.pool(self.relu(self.conv1(x)))
        
        # Conv Block 2: (B,8,16,16) -> (B,16,16,16) -> (B,16,8,8)
        x = self.pool(self.relu(self.conv2(x)))
        
        # Conv Block 3: (B,16,8,8) -> (B,16,8,8) -> (B,16,4,4)
        x = self.pool(self.relu(self.conv3(x)))
        
        # Flatten: (B,16,4,4) -> (B,256)
        x = x.view(x.size(0), -1)
        
        # FC layers: (B,256) -> (B,32) -> (B,2)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        
        return x
    
    def count_parameters(self):
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_layer_details(self):
        """Return layer-by-layer parameter counts for documentation."""
        layers = [
            ("Conv1 (1->8, 3x3)",    1*8*3*3 + 8),
            ("Conv2 (8->16, 3x3)",   8*16*3*3 + 16),
            ("Conv3 (16->16, 3x3)",  16*16*3*3 + 16),
            ("FC1 (256->32)",        256*32 + 32),
            ("FC2 (32->2)",          32*2 + 2),
        ]
        return layers
    
    def print_summary(self):
        """Print a formatted model summary table."""
        print("\n" + "=" * 62)
        print("  RADAR CNN MODEL SUMMARY")
        print("=" * 62)
        print(f"  {'Layer':<32} {'Output Shape':<16} {'Params':>8}")
        print("  " + "-" * 58)
        print(f"  {'Input':<32} {'(B, 1, 32, 32)':<16} {'--':>8}")
        print(f"  {'Conv2d(1->8) + ReLU + MaxPool':<32} {'(B, 8, 16, 16)':<16} {1*8*3*3+8:>8}")
        print(f"  {'Conv2d(8->16) + ReLU + MaxPool':<32} {'(B, 16, 8, 8)':<16} {8*16*3*3+16:>8}")
        print(f"  {'Conv2d(16->16) + ReLU + MaxPool':<32} {'(B, 16, 4, 4)':<16} {16*16*3*3+16:>8}")
        print(f"  {'Flatten':<32} {'(B, 256)':<16} {'--':>8}")
        print(f"  {'Linear(256->32) + ReLU':<32} {'(B, 32)':<16} {256*32+32:>8}")
        print(f"  {'Linear(32->2)':<32} {'(B, 2)':<16} {32*2+2:>8}")
        print("  " + "-" * 58)
        total = self.count_parameters()
        print(f"  {'TOTAL PARAMETERS':<32} {'':<16} {total:>8}")
        print(f"  {'Model size (float32)':<32} {'':<16} {f'{total*4/1024:.1f} KB':>8}")
        print(f"  {'Model size (int8 quantized)':<32} {'':<16} {f'{total/1024:.1f} KB':>8}")
        print("=" * 62)


if __name__ == "__main__":
    model = RadarCNN()
    model.print_summary()
    
    # Verify forward pass with dummy input
    print("\n--- Forward Pass Test ---")
    dummy = torch.randn(2, 1, 32, 32)
    output = model(dummy)
    print(f"Input shape:  {dummy.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output values: {output.detach().numpy()}")
    
    # Verify inference produces valid probabilities
    probs = torch.softmax(output, dim=1)
    print(f"Probabilities: {probs.detach().numpy()}")
    preds = output.argmax(dim=1)
    print(f"Predictions:   {preds.tolist()} (0=Normal, 1=Anomaly)")
