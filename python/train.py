"""
Training Script for Radar CNN Model.

Trains the lightweight CNN on preprocessed radar spectrograms.
Outputs training curves, confusion matrix, classification report,
and saves the best model checkpoint.

Usage:
    python train.py
"""
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

import config
from dataset import get_dataloaders
from model import RadarCNN


# ============================================================
# Training & Evaluation
# ============================================================

def train_one_epoch(model, loader, criterion, optimizer, device):
    """
    Train for one epoch.
    
    Returns:
        avg_loss: float
        accuracy: float (percentage)
    """
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    
    for inputs, labels in loader:
        inputs = inputs.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    
    return total_loss / total, 100.0 * correct / total


def evaluate(model, loader, criterion, device):
    """
    Evaluate model on a dataset.
    
    Returns:
        avg_loss: float
        accuracy: float (percentage)
        all_preds: np.ndarray
        all_labels: np.ndarray
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    return (
        total_loss / total,
        100.0 * correct / total,
        np.array(all_preds),
        np.array(all_labels),
    )


# ============================================================
# Plotting
# ============================================================

def plot_training_curves(history, save_path):
    """Generate and save loss + accuracy curves."""
    epochs = range(1, len(history['train_loss']) + 1)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # ---- Loss ----
    ax1.plot(epochs, history['train_loss'], 'b-o', markersize=3,
             label='Train Loss', linewidth=2)
    ax1.plot(epochs, history['val_loss'], 'r-s', markersize=3,
             label='Validation Loss', linewidth=2)
    ax1.set_title('Training & Validation Loss', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Cross-Entropy Loss', fontsize=12)
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(1, len(epochs))
    
    # ---- Accuracy ----
    ax2.plot(epochs, history['train_acc'], 'b-o', markersize=3,
             label='Train Accuracy', linewidth=2)
    ax2.plot(epochs, history['val_acc'], 'r-s', markersize=3,
             label='Validation Accuracy', linewidth=2)
    ax2.set_title('Training & Validation Accuracy', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(1, len(epochs))
    ax2.set_ylim(0, 105)
    
    # Mark best validation accuracy
    best_epoch = np.argmax(history['val_acc']) + 1
    best_acc = max(history['val_acc'])
    ax2.axvline(x=best_epoch, color='green', linestyle='--', alpha=0.5)
    ax2.annotate(f'Best: {best_acc:.1f}%\n(epoch {best_epoch})',
                xy=(best_epoch, best_acc),
                xytext=(best_epoch + 1, best_acc - 10),
                fontsize=10, color='green',
                arrowprops=dict(arrowstyle='->', color='green'))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [OK] Training curves -> {save_path}")


def plot_confusion_matrix(y_true, y_pred, save_path):
    """Generate and save confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    ax.figure.colorbar(im, ax=ax)
    
    classes = config.CLASS_NAMES  # ['Normal', 'Anomaly']
    tick_marks = [0, 1]
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(classes, fontsize=12)
    ax.set_yticklabels(classes, fontsize=12)
    ax.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_xlabel('Predicted Label', fontsize=12)
    
    # Add text annotations
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f'{cm[i, j]:,}',
                   ha='center', va='center', fontsize=18, fontweight='bold',
                   color='white' if cm[i, j] > thresh else 'black')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [OK] Confusion matrix -> {save_path}")


# ============================================================
# Main Training Loop
# ============================================================

def main():
    print("=" * 65)
    print("  RADAR CNN -- TRAINING PIPELINE")
    print("=" * 65)
    
    # ----------------------------------------------------------
    # Setup
    # ----------------------------------------------------------
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n  Device:       {device}")
    print(f"  Epochs:       {config.EPOCHS}")
    print(f"  Batch size:   {config.BATCH_SIZE}")
    print(f"  Learning rate: {config.LEARNING_RATE}")
    print(f"  LR schedule:  StepLR(step={config.LR_STEP_SIZE}, gamma={config.LR_GAMMA})")
    
    # Reproducibility
    torch.manual_seed(config.RANDOM_SEED)
    np.random.seed(config.RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(config.RANDOM_SEED)
    
    # ----------------------------------------------------------
    # Data
    # ----------------------------------------------------------
    print("\n[1/4] Loading dataset...")
    train_loader, test_loader = get_dataloaders(config.BATCH_SIZE)
    print(f"  Train: {len(train_loader.dataset)} samples ({len(train_loader)} batches)")
    print(f"  Test:  {len(test_loader.dataset)} samples ({len(test_loader)} batches)")
    
    # Quick sanity check
    sample_x, sample_y = next(iter(train_loader))
    print(f"  Batch shape: X={sample_x.shape}, y={sample_y.shape}")
    
    # ----------------------------------------------------------
    # Model
    # ----------------------------------------------------------
    print("\n[2/4] Building model...")
    model = RadarCNN().to(device)
    model.print_summary()
    
    # ----------------------------------------------------------
    # Training Setup
    # ----------------------------------------------------------
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=config.LR_STEP_SIZE,
        gamma=config.LR_GAMMA,
    )
    
    # ----------------------------------------------------------
    # Training Loop
    # ----------------------------------------------------------
    print(f"\n[3/4] Training for {config.EPOCHS} epochs...")
    print()
    header = f"  {'Epoch':>5} | {'Train Loss':>10} | {'Train Acc':>9} | {'Val Loss':>10} | {'Val Acc':>9} | {'LR':>10} | {'Time':>6}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [],
    }
    
    best_val_acc = 0.0
    best_epoch = 0
    best_model_path = os.path.join(config.MODEL_DIR, 'best_model.pth')
    
    total_start = time.time()
    
    for epoch in range(1, config.EPOCHS + 1):
        epoch_start = time.time()
        
        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        
        # Evaluate
        val_loss, val_acc, _, _ = evaluate(
            model, test_loader, criterion, device
        )
        
        # Step scheduler
        scheduler.step()
        lr = optimizer.param_groups[0]['lr']
        
        # Record history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        epoch_time = time.time() - epoch_start
        
        # Save best model
        marker = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            marker = " *BEST*"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_loss': val_loss,
                'train_acc': train_acc,
                'train_loss': train_loss,
            }, best_model_path)
        
        print(f"  {epoch:>5} | {train_loss:>10.4f} | {train_acc:>8.2f}% | "
              f"{val_loss:>10.4f} | {val_acc:>8.2f}% | {lr:>10.6f} | {epoch_time:>5.1f}s{marker}")
    
    total_time = time.time() - total_start
    print("  " + "-" * (len(header) - 2))
    print(f"  Training finished in {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"  Best validation accuracy: {best_val_acc:.2f}% (epoch {best_epoch})")
    
    # ----------------------------------------------------------
    # Final Evaluation
    # ----------------------------------------------------------
    print(f"\n[4/4] Final evaluation with best model (epoch {best_epoch})...")
    
    checkpoint = torch.load(best_model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    val_loss, val_acc, y_pred, y_true = evaluate(
        model, test_loader, criterion, device
    )
    
    print(f"\n  +-----------------------------------+")
    print(f"  |  TEST RESULTS                     |")
    print(f"  +-----------------------------------+")
    print(f"  |  Accuracy:  {val_acc:>6.2f}%               |")
    print(f"  |  Loss:      {val_loss:>8.4f}             |")
    print(f"  +-----------------------------------+")
    
    # Classification report
    print("\n  Classification Report:")
    print("  " + "-" * 55)
    report = classification_report(
        y_true, y_pred,
        target_names=config.CLASS_NAMES,
        digits=4,
    )
    for line in report.split('\n'):
        print(f"  {line}")
    
    # ----------------------------------------------------------
    # Save Outputs
    # ----------------------------------------------------------
    print("\n  Saving outputs...")
    
    # Training curves
    plot_training_curves(
        history,
        os.path.join(config.PLOTS_DIR, 'training_curves.png'),
    )
    
    # Confusion matrix
    plot_confusion_matrix(
        y_true, y_pred,
        os.path.join(config.PLOTS_DIR, 'confusion_matrix.png'),
    )
    
    # Save final model (raw state_dict for quantization)
    final_path = os.path.join(config.MODEL_DIR, 'final_model.pth')
    torch.save(model.state_dict(), final_path)
    print(f"  [OK] Final model (state_dict) -> {final_path}")
    print(f"  [OK] Best model (checkpoint)  -> {best_model_path}")
    
    # Save training report
    report_path = os.path.join(config.REPORTS_DIR, 'training_report.txt')
    with open(report_path, 'w') as f:
        f.write("RADAR CNN -- TRAINING REPORT\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Total epochs:       {config.EPOCHS}\n")
        f.write(f"Best epoch:         {best_epoch}\n")
        f.write(f"Best val accuracy:  {best_val_acc:.2f}%\n")
        f.write(f"Final val loss:     {val_loss:.4f}\n")
        f.write(f"Training time:      {total_time:.1f}s\n")
        f.write(f"Device:             {device}\n")
        f.write(f"Total parameters:   {model.count_parameters()}\n\n")
        f.write("Classification Report:\n")
        f.write(report + "\n\n")
        f.write("Confusion Matrix:\n")
        f.write(str(confusion_matrix(y_true, y_pred)) + "\n")
    print(f"  [OK] Training report -> {report_path}")
    
    # ----------------------------------------------------------
    # Done
    # ----------------------------------------------------------
    print("\n" + "=" * 65)
    print("  TRAINING COMPLETE")
    print("=" * 65)
    print(f"  Model saved and ready for quantization (Phase 4)")
    print(f"  Parameters: {model.count_parameters():,}")
    print(f"  Best accuracy: {best_val_acc:.2f}%")
    print("=" * 65)


if __name__ == "__main__":
    main()
