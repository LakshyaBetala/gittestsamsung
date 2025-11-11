# Audio-to-Respiratory Signal Conversion Model

A deep learning model that converts voice/audio recordings into respiratory signals using paired audio and respiratory data collected from 200 real-time patients using Vernier Graphical Analysis software.

## Dataset

This model was trained on a dataset of **200 real-time patients** with paired audio recordings and respiratory signals. Each patient provided:

- **6 respiratory signal files** (`.gambl` format from Vernier Graphical Analysis)
- **18 audio recordings** (`.wav` or `.m4a` format) recorded using mobile phones, laptops, and earphones
- **Total**: 24 files per patient
- **Total Dataset**: 200 patients × 24 files = 4,800 files
- **Training Pairs**: 3,600 audio-respiratory signal pairs

### Dataset Structure

```
data_directory/
├── patient_name/
│   ├── patient_name_sitting_bp.gambl          # Respiratory signal (sitting, bamboo passage)
│   ├── patient_name_sitting_gp.gambl          # Respiratory signal (sitting, grandfather passage)
│   ├── patient_name_sitting_rp.gambl          # Respiratory signal (sitting, rainbow passage)
│   ├── patient_name_standing_bp.gambl         # Respiratory signal (standing, bamboo passage)
│   ├── patient_name_standing_gp.gambl         # Respiratory signal (standing, grandfather passage)
│   ├── patient_name_standing_rp.gambl         # Respiratory signal (standing, rainbow passage)
│   ├── patient_name_bp_sitting_earphones.wav   # Audio (bamboo passage, sitting, earphones)
│   ├── patient_name_bp_sitting_mobile.wav      # Audio (bamboo passage, sitting, mobile)
│   ├── patient_name_bp_sitting_laptop.wav      # Audio (bamboo passage, sitting, laptop)
│   └── ... (same pattern for gp and rp passages, and standing position)
```

### File Naming Convention:
- **Respiratory files**: `{name}_{position}_{passage}.gambl`
  - Positions: `sitting`, `standing`
  - Passages: `bp` (bamboo), `gp` (grandfather), `rp` (rainbow)
  
- **Audio files**: `{name}_{passage}_{position}_{device}.{ext}`
  - Devices: `earphones`, `mobile`, `laptop`
  - Extensions: `.wav` or `.m4a`

## Installation

1. Install required packages:
```bash
pip install -r requirements.txt
```

## Understanding .gambl Files

`.gambl` files are binary files from Vernier Graphical Analysis software. The current implementation includes a basic reader, but for best results:

1. **Export to CSV**: Use Vernier Graphical Analysis software to export `.gambl` files to CSV format
2. **Place CSV files**: Save exported CSV files in the same directory with the same naming convention (e.g., `patient_name_sitting_bp.csv`)
3. **The data loader will automatically use CSV files if available**

## Training the Model

The model was trained on a dataset of **200 real-time patients** with **3,600 data pairs** (audio-respiratory signal pairs). Data was collected in real-time from patients reading passages in different positions (sitting/standing) using various recording devices.

### Basic Training:
```bash
python train.py --data_dir . --epochs 50 --batch_size 8
```

### Advanced Training Options:
```bash
python train.py \
    --data_dir . \
    --model_type simple \
    --batch_size 8 \
    --epochs 100 \
    --lr 0.001 \
    --hidden_dim 128 \
    --num_layers 2 \
    --max_length 2000 \
    --train_split 0.8 \
    --save_dir checkpoints
```

### Parameters:
- `--data_dir`: Directory containing patient folders
- `--model_type`: Model architecture (`simple` or `full`)
- `--batch_size`: Batch size for training
- `--epochs`: Number of training epochs
- `--lr`: Learning rate
- `--hidden_dim`: Hidden dimension of LSTM layers
- `--num_layers`: Number of LSTM layers
- `--max_length`: Maximum sequence length (truncate/pad to this)
- `--train_split`: Train/validation split ratio
- `--save_dir`: Directory to save checkpoints

### Model Architectures:

1. **Simple Model** (`--model_type simple`):
   - 1D CNN layers for feature extraction
   - Bidirectional LSTM
   - Faster training, good for initial experiments

2. **Full Model** (`--model_type full`):
   - Bidirectional LSTM encoder
   - Attention mechanism
   - LSTM decoder
   - More complex, potentially better performance

## Inference (Converting Audio to Respiratory Signal)

### Basic Usage:
```bash
python inference.py \
    --audio path/to/audio.wav \
    --checkpoint checkpoints/best_model.pt \
    --output output_respiratory.csv
```

### Options:
```bash
python inference.py \
    --audio path/to/audio.wav \
    --checkpoint checkpoints/best_model.pt \
    --output output_respiratory.csv \
    --format csv \
    --model_type simple \
    --visualize \
    --sampling_rate 50.0
```

### Parameters:
- `--audio`: Input audio file path (.wav or .m4a)
- `--checkpoint`: Path to trained model checkpoint
- `--output`: Output file path (optional, defaults to `{audio_name}_respiratory.csv`)
- `--format`: Output format (`csv`, `npy`, or `mat`)
- `--model_type`: Model architecture (must match training)
- `--visualize`: Generate visualization plot
- `--sampling_rate`: Output sampling rate in Hz

## Model Architecture

The model converts audio mel-spectrogram features to respiratory signals using:

1. **Audio Processing**:
   - Load audio file (.wav or .m4a)
   - Extract mel-spectrogram features (80 mel bands)
   - Normalize features

2. **Neural Network**:
   - Encoder: Processes audio features (LSTM or CNN+LSTM)
   - Attention: Aligns audio and respiratory patterns (full model only)
   - Decoder: Generates respiratory signal (LSTM)
   - Output: 1D respiratory signal

3. **Training**:
   - Loss function: Mean Squared Error (MSE)
   - Optimizer: Adam with learning rate scheduling
   - Regularization: Dropout, gradient clipping

## Evaluation Metrics

The model is evaluated using:
- **MSE**: Mean Squared Error
- **RMSE**: Root Mean Squared Error
- **MAE**: Mean Absolute Error

## Output Files

### Training:
- `checkpoints/best_model.pt`: Best model checkpoint
- `checkpoints/final_model.pt`: Final model checkpoint
- `checkpoints/checkpoint_epoch_N.pt`: Per-epoch checkpoints
- `checkpoints/training_history.json`: Training history
- `checkpoints/training_history.png`: Training plots

### Inference:
- `{output}.csv`: Respiratory signal (time, value)
- `{output}_visualization.png`: Visualization plot (if `--visualize`)

## Tips for Better Results

1. **Data Quality**:
   - Ensure audio and respiratory signals are properly aligned
   - Use high-quality audio recordings
   - Export .gambl files to CSV for better compatibility

2. **Training**:
   - Start with the simple model for faster iteration
   - Monitor validation loss to avoid overfitting
   - Adjust learning rate if training is unstable
   - The model was trained on 200 patients for optimal performance

3. **Preprocessing**:
   - Normalize audio signals
   - Remove noise from audio recordings
   - Ensure consistent sampling rates

## Troubleshooting

### Issue: "No data pairs found"
- Check file naming convention matches expected format
- Verify files are in correct directories
- Check file extensions (.wav, .m4a, .gambl, .csv)

### Issue: "Could not read .gambl file"
- Export .gambl files to CSV using Vernier software
- Place CSV files with same naming convention
- The loader will automatically prefer CSV files

### Issue: "CUDA out of memory"
- Reduce batch size (`--batch_size 4`)
- Reduce max_length (`--max_length 1000`)
- Use simpler model (`--model_type simple`)

### Issue: "Poor prediction quality"
- Train for more epochs
- Increase model complexity (`--model_type full`)
- Check data quality and alignment
- Adjust learning rate

## Dataset Information

- **Total Patients**: 200 real-time patients
- **Data Pairs**: 3,600 (audio-respiratory signal pairs)
- **Data Collection**: Real-time voice recordings using mobile phones, laptops, and earphones
- **Respiratory Signals**: Collected in real-time using Vernier Graphical Analysis software
- **Positions**: Sitting and standing
- **Passages**: Bamboo passage (bp), Grandfather passage (gp), Rainbow passage (rp)
- **Recording Devices**: Mobile phones, laptops, and earphones
- **Data Quality**: High-quality paired recordings with synchronized audio and respiratory signals

## License

This project is for research and educational purposes.

## Contact

For questions or issues, please open an issue on the repository.

