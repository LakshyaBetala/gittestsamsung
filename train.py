"""
Training script for audio-to-respiratory signal conversion model
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
from pathlib import Path
import argparse
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error
import json
from datetime import datetime

from data_loader import Dataset as RespDataset
from model import AudioToRespiratoryModel, SimpleAudioToRespModel


class RespDatasetWrapper(Dataset):
    """Wrapper for PyTorch DataLoader"""
    
    def __init__(self, dataset: RespDataset, max_length: int = None):
        self.dataset = dataset
        self.max_length = max_length
        self._load_all_data()
    
    def _load_all_data(self):
        """Load all data into memory"""
        print("Loading data into memory...")
        self.data = []
        for i in tqdm(range(len(self.dataset)), desc="Loading"):
            try:
                audio_features, resp_signal = self.dataset[i]
                
                # Truncate or pad to max_length if specified
                if self.max_length:
                    if len(audio_features) > self.max_length:
                        audio_features = audio_features[:self.max_length]
                        resp_signal = resp_signal[:self.max_length]
                    elif len(audio_features) < self.max_length:
                        pad_len = self.max_length - len(audio_features)
                        audio_features = np.pad(audio_features, ((0, pad_len), (0, 0)), mode='constant')
                        resp_signal = np.pad(resp_signal, (0, pad_len), mode='constant')
                
                # Ensure respiratory signal is 2D
                if resp_signal.ndim == 1:
                    resp_signal = resp_signal[:, np.newaxis]
                
                self.data.append((audio_features, resp_signal))
            except Exception as e:
                print(f"Error loading sample {i}: {e}")
                continue
        
        print(f"Loaded {len(self.data)} samples")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        audio_features, resp_signal = self.data[idx]
        return (
            torch.FloatTensor(audio_features),
            torch.FloatTensor(resp_signal)
        )


def train_epoch(model, dataloader, criterion, optimizer, device, epoch):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    num_batches = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    for audio_features, resp_target in pbar:
        audio_features = audio_features.to(device)
        resp_target = resp_target.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        resp_pred = model(audio_features, target_length=resp_target.size(1))
        
        # Calculate loss
        loss = criterion(resp_pred, resp_target)
        
        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
        pbar.set_postfix({'loss': loss.item()})
    
    return total_loss / num_batches


def validate(model, dataloader, criterion, device):
    """Validate model"""
    model.eval()
    total_loss = 0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for audio_features, resp_target in tqdm(dataloader, desc="Validating"):
            audio_features = audio_features.to(device)
            resp_target = resp_target.to(device)
            
            resp_pred = model(audio_features, target_length=resp_target.size(1))
            loss = criterion(resp_pred, resp_target)
            
            total_loss += loss.item()
            
            # Store predictions for metrics
            all_preds.append(resp_pred.cpu().numpy())
            all_targets.append(resp_target.cpu().numpy())
    
    avg_loss = total_loss / len(dataloader)
    
    # Calculate metrics
    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    
    mse = mean_squared_error(all_targets.flatten(), all_preds.flatten())
    mae = mean_absolute_error(all_targets.flatten(), all_preds.flatten())
    rmse = np.sqrt(mse)
    
    return avg_loss, mse, mae, rmse


def save_checkpoint(model, optimizer, epoch, loss, filepath):
    """Save model checkpoint"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved to {filepath}")


def load_checkpoint(model, optimizer, filepath, device):
    """Load model checkpoint"""
    checkpoint = torch.load(filepath, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint['epoch']
    loss = checkpoint['loss']
    return epoch, loss


def plot_training_history(history, save_path):
    """Plot training history"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Loss plot
    axes[0].plot(history['train_loss'], label='Train Loss')
    axes[0].plot(history['val_loss'], label='Val Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    # Metrics plot
    axes[1].plot(history['val_rmse'], label='RMSE')
    axes[1].plot(history['val_mae'], label='MAE')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Error')
    axes[1].set_title('Validation Metrics')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Training history saved to {save_path}")


def main():
    parser = argparse.ArgumentParser(description='Train audio-to-respiratory model')
    parser.add_argument('--data_dir', type=str, default='.', help='Data directory')
    parser.add_argument('--model_type', type=str, default='simple', 
                       choices=['full', 'simple'], help='Model type')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--hidden_dim', type=int, default=128, help='Hidden dimension')
    parser.add_argument('--num_layers', type=int, default=2, help='Number of LSTM layers')
    parser.add_argument('--max_length', type=int, default=2000, help='Max sequence length')
    parser.add_argument('--train_split', type=float, default=0.8, help='Train/val split ratio')
    parser.add_argument('--save_dir', type=str, default='checkpoints', help='Checkpoint save directory')
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    
    args = parser.parse_args()
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create save directory
    save_dir = Path(args.save_dir)
    save_dir.mkdir(exist_ok=True)
    
    # Load dataset
    print("Loading dataset...")
    data_dir = Path(args.data_dir)
    positions = ["sitting", "standing"]
    passages = ["bp", "gp", "rp"]
    devices = ["mobile", "laptop", "earphones"]
    
    dataset = RespDataset(data_dir, positions, passages, devices)
    print(f"Found {len(dataset)} data pairs")
    
    if len(dataset) == 0:
        print("Error: No data pairs found! Please check data directory and file naming.")
        return
    
    # Create PyTorch dataset
    torch_dataset = RespDatasetWrapper(dataset, max_length=args.max_length)
    
    # Split dataset
    train_size = int(args.train_split * len(torch_dataset))
    val_size = len(torch_dataset) - train_size
    train_dataset, val_dataset = random_split(torch_dataset, [train_size, val_size])
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, 
                             shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, 
                           shuffle=False, num_workers=0)
    
    # Create model
    input_dim = 80  # Mel-spectrogram features
    if args.model_type == 'full':
        model = AudioToRespiratoryModel(
            input_dim=input_dim,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            output_dim=1,
            dropout=0.3
        ).to(device)
    else:
        model = SimpleAudioToRespModel(
            input_dim=input_dim,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            output_dim=1,
            dropout=0.3
        ).to(device)
    
    print(f"Model: {args.model_type}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    
    # Resume from checkpoint if specified
    start_epoch = 0
    if args.resume:
        print(f"Resuming from {args.resume}")
        start_epoch, _ = load_checkpoint(model, optimizer, args.resume, device)
        start_epoch += 1
    
    # Training history
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_mse': [],
        'val_mae': [],
        'val_rmse': []
    }
    
    best_val_loss = float('inf')
    
    # Training loop
    print("\nStarting training...")
    for epoch in range(start_epoch, args.epochs):
        # Train
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device, epoch)
        
        # Validate
        val_loss, val_mse, val_mae, val_rmse = validate(model, val_loader, criterion, device)
        
        # Update learning rate
        scheduler.step(val_loss)
        
        # Save history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_mse'].append(val_mse)
        history['val_mae'].append(val_mae)
        history['val_rmse'].append(val_rmse)
        
        # Print metrics
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print(f"Train Loss: {train_loss:.6f}")
        print(f"Val Loss: {val_loss:.6f}, RMSE: {val_rmse:.6f}, MAE: {val_mae:.6f}")
        
        # Save checkpoint
        checkpoint_path = save_dir / f"checkpoint_epoch_{epoch+1}.pt"
        save_checkpoint(model, optimizer, epoch, val_loss, checkpoint_path)
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_path = save_dir / "best_model.pt"
            save_checkpoint(model, optimizer, epoch, val_loss, best_model_path)
            print(f"New best model saved! Val Loss: {val_loss:.6f}")
        
        # Save training history periodically
        if (epoch + 1) % 10 == 0:
            history_path = save_dir / "training_history.json"
            with open(history_path, 'w') as f:
                json.dump(history, f, indent=2)
            plot_path = save_dir / "training_history.png"
            plot_training_history(history, plot_path)
    
    # Save final model and history
    final_model_path = save_dir / "final_model.pt"
    save_checkpoint(model, optimizer, args.epochs - 1, val_loss, final_model_path)
    
    history_path = save_dir / "training_history.json"
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    
    plot_path = save_dir / "training_history.png"
    plot_training_history(history, plot_path)
    
    print("\nTraining completed!")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Models saved to: {save_dir}")


if __name__ == '__main__':
    main()

