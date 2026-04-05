"""
PyTorch Dataset and DataLoader for Radar Spectrograms.

Loads the preprocessed .npz file and provides batched tensors
in shape (B, 1, 32, 32) for CNN input.

Usage:
    from dataset import get_dataloaders
    train_loader, test_loader = get_dataloaders(batch_size=32)
"""
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import config


class RadarDataset(Dataset):
    """
    PyTorch Dataset for radar spectrogram classification.
    
    Each sample is a single-channel 32×32 spectrogram with a binary label.
    Tensor shape: (1, 32, 32) — suitable for Conv2d input.
    """
    
    def __init__(self, spectrograms, labels):
        """
        Args:
            spectrograms: np.ndarray of shape (N, 32, 32), float32, range [0,1]
            labels: np.ndarray of shape (N,), int64, values {0, 1}
        """
        # Convert to tensors and add channel dimension: (N, 32, 32) → (N, 1, 32, 32)
        self.X = torch.from_numpy(spectrograms).float().unsqueeze(1)
        self.y = torch.from_numpy(labels).long()
        
        assert self.X.shape[1:] == (1, config.SPEC_SIZE, config.SPEC_SIZE), \
            f"Expected shape (N, 1, {config.SPEC_SIZE}, {config.SPEC_SIZE}), got {self.X.shape}"
    
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        """
        Returns:
            image: torch.FloatTensor of shape (1, 32, 32)
            label: torch.LongTensor scalar (0=Normal, 1=Anomaly)
        """
        return self.X[idx], self.y[idx]


def get_dataloaders(batch_size=None):
    """
    Load the preprocessed .npz dataset and create PyTorch DataLoaders.
    
    Args:
        batch_size: int, defaults to config.BATCH_SIZE
    
    Returns:
        train_loader: DataLoader for training set
        test_loader: DataLoader for test set
    """
    if batch_size is None:
        batch_size = config.BATCH_SIZE
    
    # Load preprocessed data
    data = np.load(config.PROCESSED_DATA_PATH)
    X_train = data['X_train']
    y_train = data['y_train']
    X_test = data['X_test']
    y_test = data['y_test']
    
    # Create datasets
    train_dataset = RadarDataset(X_train, y_train)
    test_dataset = RadarDataset(X_test, y_test)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,       # Windows-safe: no multiprocessing
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    
    return train_loader, test_loader


def get_dataset_info():
    """Print dataset statistics."""
    data = np.load(config.PROCESSED_DATA_PATH)
    
    print("\n--- Dataset Info ---")
    print(f"Train: {data['X_train'].shape[0]} samples")
    print(f"  Normal:  {int(np.sum(data['y_train'] == 0))}")
    print(f"  Anomaly: {int(np.sum(data['y_train'] == 1))}")
    print(f"Test:  {data['X_test'].shape[0]} samples")
    print(f"  Normal:  {int(np.sum(data['y_test'] == 0))}")
    print(f"  Anomaly: {int(np.sum(data['y_test'] == 1))}")
    print(f"Shape: {data['X_train'].shape[1:]} per sample")
    print(f"Value range: [{data['X_train'].min():.4f}, {data['X_train'].max():.4f}]")


if __name__ == "__main__":
    get_dataset_info()
    
    # Test dataloader
    train_loader, test_loader = get_dataloaders()
    batch_x, batch_y = next(iter(train_loader))
    print(f"\nSample batch:")
    print(f"  X shape: {batch_x.shape}  (expected: [B, 1, 32, 32])")
    print(f"  y shape: {batch_y.shape}  (expected: [B])")
    print(f"  X dtype: {batch_x.dtype}")
    print(f"  y dtype: {batch_y.dtype}")
    print(f"  y values: {batch_y[:10].tolist()}")
