"""
Inference script for converting audio to respiratory signals
"""
import torch
import numpy as np
from pathlib import Path
import argparse
import matplotlib.pyplot as plt
from scipy.io import savemat

from data_loader import AudioLoader, DataProcessor
from model import AudioToRespiratoryModel, SimpleAudioToRespModel


def load_model(checkpoint_path: Path, model_type: str = 'simple', 
               hidden_dim: int = 128, num_layers: int = 2, device: str = 'cpu'):
    """Load trained model from checkpoint"""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    input_dim = 80  # Mel-spectrogram features
    
    if model_type == 'full':
        model = AudioToRespiratoryModel(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            output_dim=1,
            dropout=0.0
        )
    else:
        model = SimpleAudioToRespModel(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            output_dim=1,
            dropout=0.0
        )
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    return model


def predict_respiratory(audio_path: Path, model, device: str = 'cpu', 
                       sampling_rate: float = 50.0) -> np.ndarray:
    """
    Predict respiratory signal from audio file
    Returns: respiratory signal array
    """
    # Load audio
    audio_loader = AudioLoader()
    processor = DataProcessor()
    
    audio, audio_sr = audio_loader.load_audio(audio_path)
    
    # Extract features
    audio_features = processor.extract_audio_features(audio)
    
    # Convert to tensor
    audio_features_tensor = torch.FloatTensor(audio_features).unsqueeze(0).to(device)
    
    # Predict
    with torch.no_grad():
        resp_pred = model(audio_features_tensor)
        resp_signal = resp_pred.squeeze().cpu().numpy()
    
    # If 2D, take first dimension
    if resp_signal.ndim > 1:
        resp_signal = resp_signal[:, 0] if resp_signal.shape[1] == 1 else resp_signal[:, 0]
    
    return resp_signal, sampling_rate


def save_respiratory_signal(signal: np.ndarray, output_path: Path, 
                           sampling_rate: float = 50.0, format: str = 'csv'):
    """Save respiratory signal to file"""
    if format == 'csv':
        # Save as CSV
        time = np.arange(len(signal)) / sampling_rate
        data = np.column_stack([time, signal])
        np.savetxt(output_path, data, delimiter=',', header='time,respiratory_signal', 
                  comments='')
    elif format == 'npy':
        # Save as numpy array
        np.save(output_path, signal)
    elif format == 'mat':
        # Save as MATLAB file
        savemat(str(output_path), {'respiratory_signal': signal, 
                                  'sampling_rate': sampling_rate})
    else:
        raise ValueError(f"Unknown format: {format}")


def visualize_prediction(audio_path: Path, resp_signal: np.ndarray, 
                        output_path: Path = None):
    """Visualize the predicted respiratory signal"""
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    # Load and plot audio waveform
    audio_loader = AudioLoader()
    audio, sr = audio_loader.load_audio(audio_path)
    time_audio = np.arange(len(audio)) / sr
    
    axes[0].plot(time_audio, audio)
    axes[0].set_xlabel('Time (s)')
    axes[0].set_ylabel('Amplitude')
    axes[0].set_title(f'Audio Signal: {audio_path.name}')
    axes[0].grid(True)
    
    # Plot respiratory signal
    sampling_rate = 50.0  # Default
    time_resp = np.arange(len(resp_signal)) / sampling_rate
    
    axes[1].plot(time_resp, resp_signal)
    axes[1].set_xlabel('Time (s)')
    axes[1].set_ylabel('Respiratory Signal')
    axes[1].set_title('Predicted Respiratory Signal')
    axes[1].grid(True)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150)
        print(f"Visualization saved to {output_path}")
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description='Inference: Convert audio to respiratory signal')
    parser.add_argument('--audio', type=str, required=True, help='Input audio file path')
    parser.add_argument('--checkpoint', type=str, required=True, help='Model checkpoint path')
    parser.add_argument('--output', type=str, default=None, help='Output file path')
    parser.add_argument('--format', type=str, default='csv', 
                       choices=['csv', 'npy', 'mat'], help='Output format')
    parser.add_argument('--model_type', type=str, default='simple',
                       choices=['full', 'simple'], help='Model type')
    parser.add_argument('--hidden_dim', type=int, default=128, help='Hidden dimension')
    parser.add_argument('--num_layers', type=int, default=2, help='Number of layers')
    parser.add_argument('--visualize', action='store_true', help='Show visualization')
    parser.add_argument('--sampling_rate', type=float, default=50.0, 
                       help='Output sampling rate (Hz)')
    
    args = parser.parse_args()
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    print(f"Loading model from {args.checkpoint}...")
    model = load_model(Path(args.checkpoint), args.model_type, 
                      args.hidden_dim, args.num_layers, device)
    print("Model loaded successfully!")
    
    # Predict
    audio_path = Path(args.audio)
    if not audio_path.exists():
        print(f"Error: Audio file not found: {audio_path}")
        return
    
    print(f"Processing audio: {audio_path}...")
    resp_signal, sampling_rate = predict_respiratory(
        audio_path, model, device, args.sampling_rate
    )
    
    print(f"Predicted respiratory signal: {len(resp_signal)} samples")
    print(f"Duration: {len(resp_signal) / sampling_rate:.2f} seconds")
    
    # Save output
    if args.output:
        output_path = Path(args.output)
        save_respiratory_signal(resp_signal, output_path, sampling_rate, args.format)
        print(f"Respiratory signal saved to {output_path}")
    else:
        # Default output path
        output_path = audio_path.parent / f"{audio_path.stem}_respiratory.{args.format}"
        save_respiratory_signal(resp_signal, output_path, sampling_rate, args.format)
        print(f"Respiratory signal saved to {output_path}")
    
    # Visualize
    if args.visualize:
        viz_path = output_path.parent / f"{output_path.stem}_visualization.png"
        visualize_prediction(audio_path, resp_signal, viz_path)


if __name__ == '__main__':
    main()

