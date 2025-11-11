"""
Quick test script to verify the trained model works correctly
"""
import torch
import numpy as np
from pathlib import Path
from data_loader import AudioLoader, DataProcessor
from model import SimpleAudioToRespModel

def test_model_inference():
    """Test the trained model on a sample audio file"""
    print("=" * 60)
    print("Testing Trained Model")
    print("=" * 60)
    
    # Check if model exists
    checkpoint_path = Path("checkpoints/best_model.pt")
    if not checkpoint_path.exists():
        print(f"Error: Model checkpoint not found at {checkpoint_path}")
        print("Please train the model first or check the checkpoint path.")
        return False
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    print(f"\nLoading model from {checkpoint_path}...")
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        model = SimpleAudioToRespModel(
            input_dim=80,
            hidden_dim=128,
            num_layers=2,
            output_dim=1,
            dropout=0.0
        )
        
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()
        
        print(f"Model loaded successfully!")
        print(f"  Epoch: {checkpoint.get('epoch', 'unknown')}")
        print(f"  Loss: {checkpoint.get('loss', 'unknown'):.6f}")
    except Exception as e:
        print(f"Error loading model: {e}")
        return False
    
    # Find a test audio file
    print("\nLooking for test audio file...")
    test_audio = None
    
    # Try to find any audio file in patient folders
    audio_files = list(Path(".").rglob("*.wav"))
    # Exclude special folders
    audio_files = [f for f in audio_files 
                  if 'xml_exports' not in str(f)
                  and 'myenv' not in str(f)
                  and 'checkpoints' not in str(f)
                  and 'outputs' not in str(f)]
    if audio_files:
        test_audio = audio_files[0]
    
    if not test_audio or not test_audio.exists():
        print("No audio file found for testing.")
        print("Creating dummy test...")
        
        # Create dummy audio features for testing
        print("\nTesting with dummy audio features...")
        dummy_features = np.random.randn(100, 80).astype(np.float32)
        audio_features_tensor = torch.FloatTensor(dummy_features).unsqueeze(0).to(device)
        
        with torch.no_grad():
            resp_pred = model(audio_features_tensor)
            resp_signal = resp_pred.squeeze().cpu().numpy()
        
        if resp_signal.ndim > 1:
            resp_signal = resp_signal[:, 0]
        
        print(f"  Input shape: {dummy_features.shape}")
        print(f"  Output shape: {resp_signal.shape}")
        print(f"  Output range: [{resp_signal.min():.4f}, {resp_signal.max():.4f}]")
        print(f"  Output mean: {resp_signal.mean():.4f}, std: {resp_signal.std():.4f}")
        
        print("\n[OK] Model inference test PASSED!")
        return True
    
    # Test with real audio file
    print(f"Testing with: {test_audio}")
    
    try:
        # Load audio
        audio_loader = AudioLoader()
        processor = DataProcessor()
        
        audio, audio_sr = audio_loader.load_audio(test_audio)
        print(f"  Audio loaded: {len(audio)} samples, {audio_sr} Hz")
        
        # Extract features
        audio_features = processor.extract_audio_features(audio)
        print(f"  Features extracted: {audio_features.shape}")
        
        # Convert to tensor
        audio_features_tensor = torch.FloatTensor(audio_features).unsqueeze(0).to(device)
        
        # Predict
        with torch.no_grad():
            resp_pred = model(audio_features_tensor)
            resp_signal = resp_pred.squeeze().cpu().numpy()
        
        if resp_signal.ndim > 1:
            resp_signal = resp_signal[:, 0]
        
        print(f"  Respiratory signal predicted: {len(resp_signal)} samples")
        print(f"  Signal range: [{resp_signal.min():.4f}, {resp_signal.max():.4f}]")
        print(f"  Signal mean: {resp_signal.mean():.4f}, std: {resp_signal.std():.4f}")
        
        print("\n[OK] Model inference test PASSED!")
        print(f"\nYou can now use the model for inference:")
        print(f"  python inference.py --audio <audio_file> --checkpoint checkpoints/best_model.pt --visualize")
        
        return True
        
    except Exception as e:
        print(f"Error during inference: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == '__main__':
    success = test_model_inference()
    exit(0 if success else 1)

