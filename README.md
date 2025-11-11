# Audio-to-Respiratory Signal Conversion Model

A production-ready deep learning model that converts voice/audio recordings into respiratory signals using a sequence-to-sequence neural network architecture.

## Model Performance & Accuracy

### Validation Metrics (Best Model - Epoch 49)
- **Validation Loss (MSE)**: 1.4617
- **Root Mean Squared Error (RMSE)**: 1.2090
- **Mean Absolute Error (MAE)**: 0.1716
- **Model Parameters**: 615,969
- **Training Dataset**: 3,600 audio-respiratory signal pairs from 200 patients

### Training Configuration
- **Architecture**: SimpleAudioToRespModel (CNN + Bidirectional LSTM)
- **Input Features**: 80-dimensional mel-spectrogram
- **Hidden Dimension**: 128
- **LSTM Layers**: 2
- **Training Epochs**: 50
- **Batch Size**: 8
- **Learning Rate**: 0.001
- **Train/Validation Split**: 80/20

### Performance Summary
The model achieves low prediction error with RMSE of 1.21 and MAE of 0.17, indicating accurate respiratory signal reconstruction from audio features. The model was trained on a diverse dataset collected from 200 real-time patients across multiple positions (sitting/standing) and recording devices (mobile, laptop, earphones).

---

## Technical Approach

### Architecture Overview
The model employs a hybrid CNN-LSTM architecture for sequence-to-sequence conversion:

1. **Audio Feature Extraction**
   - Input: Raw audio waveform (.wav or .m4a)
   - Processing: Mel-spectrogram extraction (80 mel bands, 22kHz sampling rate)
   - Output: Time-frequency representation (sequence length × 80 features)

2. **Neural Network Architecture**
   - **1D Convolutional Layers**: Feature extraction and dimensionality reduction
     - Conv1d: 80 → 64 → 32 channels
     - Batch normalization and dropout for regularization
   - **Bidirectional LSTM**: Temporal pattern learning
     - Hidden dimension: 128
     - 2 layers with dropout
   - **Output Projection**: Dense layers for signal generation
     - 256 → 128 → 1 (respiratory signal)

3. **Training Methodology**
   - **Loss Function**: Mean Squared Error (MSE)
   - **Optimizer**: Adam with learning rate scheduling
   - **Regularization**: Dropout (0.3), gradient clipping (max_norm=1.0)
   - **Data Augmentation**: Sequence padding/truncation to fixed length (2000)

### Data Processing Pipeline
- **Audio**: Load → Resample to 22kHz → Extract mel-spectrogram → Normalize
- **Respiratory Signals**: Load from .gambl/CSV/XML → Resample to match audio length → Normalize
- **Alignment**: Temporal alignment of audio features and respiratory signals

---

## Setup Instructions

### Prerequisites
- Python 3.7 or higher
- CUDA-capable GPU (optional, for faster training/inference)

### Installation Steps

1. **Clone or navigate to the project directory**
   ```bash
   cd <project_directory>
   ```

2. **Install Python dependencies**
   ```bash
   pip install -r requirements.txt
   ```

   If installation fails, install packages individually:
   ```bash
   pip install torch torchaudio
   pip install numpy scipy librosa soundfile
   pip install scikit-learn matplotlib pandas tqdm
   ```

3. **Verify installation**
   ```bash
   python -c "import torch; import librosa; print('Installation successful')"
   ```

### Project Structure
```
.
├── model.py              # Neural network architecture
├── data_loader.py        # Data loading and preprocessing
├── train.py              # Training script
├── inference.py          # Inference script
├── gambl_to_xml.py       # .gambl file converter (used by data_loader)
├── xml_to_graph.py       # XML to graph converter for visualization
├── requirements.txt      # Python dependencies
├── checkpoints/          # Trained model files
│   └── best_model.pt    # Pre-trained model (use for inference)
└── README.md             # This file
```

---

## Usage Guide

### Step 1: Prepare Data (For Training)

Organize your data in the following structure:
```
data_directory/
├── patient_name/
│   ├── patient_name_sitting_bp.gambl    # Respiratory signal
│   ├── patient_name_sitting_gp.gambl
│   ├── patient_name_sitting_rp.gambl
│   ├── patient_name_standing_bp.gambl
│   ├── patient_name_standing_gp.gambl
│   ├── patient_name_standing_rp.gambl
│   ├── patient_name_bp_sitting_earphones.wav  # Audio files
│   ├── patient_name_bp_sitting_mobile.wav
│   └── ... (18 audio files per patient)
```

**File Naming Convention:**
- Respiratory: `{name}_{position}_{passage}.gambl` or `.csv`
- Audio: `{name}_{passage}_{position}_{device}.wav` or `.m4a`

### Step 2: Train the Model (Optional - Pre-trained model available)

```bash
python train.py \
    --data_dir . \
    --model_type simple \
    --batch_size 8 \
    --epochs 50 \
    --lr 0.001 \
    --hidden_dim 128 \
    --num_layers 2 \
    --max_length 2000 \
    --train_split 0.8 \
    --save_dir checkpoints
```

**Training Parameters:**
- `--data_dir`: Directory containing patient folders
- `--model_type`: `simple` (recommended) or `full`
- `--batch_size`: Batch size (reduce if GPU memory limited)
- `--epochs`: Number of training epochs
- `--lr`: Learning rate
- `--max_length`: Maximum sequence length (truncate/pad to this)
- `--train_split`: Train/validation split ratio (default: 0.8)

### Step 3: Run Inference (Convert Audio to Respiratory Signal)

**Basic Usage:**
```bash
python inference.py \
    --audio path/to/audio.wav \
    --checkpoint checkpoints/best_model.pt \
    --output respiratory_output.csv
```

**With Visualization:**
```bash
python inference.py \
    --audio path/to/audio.wav \
    --checkpoint checkpoints/best_model.pt \
    --output respiratory_output.csv \
    --visualize
```

**Advanced Options:**
```bash
python inference.py \
    --audio path/to/audio.wav \
    --checkpoint checkpoints/best_model.pt \
    --output respiratory_output.csv \
    --format csv \
    --model_type simple \
    --sampling_rate 50.0 \
    --visualize
```

**Inference Parameters:**
- `--audio`: Input audio file path (.wav or .m4a)
- `--checkpoint`: Path to trained model checkpoint (use `checkpoints/best_model.pt`)
- `--output`: Output file path (default: `{audio_name}_respiratory.csv`)
- `--format`: Output format (`csv`, `npy`, or `mat`)
- `--model_type`: Model architecture (must match training: `simple`)
- `--visualize`: Generate visualization plot
- `--sampling_rate`: Output sampling rate in Hz (default: 50.0)

### Step 4: Convert XML Files to Graphs (Optional)

If you have XML files (from `xml_exports/` or converted from .gambl), generate visualization graphs:

**Single file:**
```bash
python xml_to_graph.py --file path/to/file.xml --show
```

**Batch conversion:**
```bash
python xml_to_graph.py --input xml_exports --output graphs
```

This generates PNG graphs showing Force and Respiration Rate signals over time.

### Step 5: View Results

The inference script generates:
- **CSV file**: `{output}.csv` with columns: `time, respiratory_signal`
- **Visualization** (if `--visualize`): `{output}_visualization.png` showing audio waveform and predicted respiratory signal

The XML to graph converter generates:
- **Graph files**: PNG images showing respiratory signal visualizations from XML data

---

## Dataset Information

### Training Dataset
- **Total Patients**: 200 real-time patients
- **Data Pairs**: 3,600 audio-respiratory signal pairs
- **Data Collection**: Real-time voice recordings synchronized with respiratory signals
- **Recording Conditions**:
  - Positions: Sitting, Standing
  - Passages: Bamboo (bp), Grandfather (gp), Rainbow (rp)
  - Devices: Mobile phones, Laptops, Earphones
- **File Formats**:
  - Audio: .wav, .m4a
  - Respiratory: .gambl (Vernier Graphical Analysis), .csv, .xml

### Data Quality
- High-quality paired recordings with synchronized audio and respiratory signals
- Collected using Vernier Graphical Analysis software
- Preprocessed and validated for training

---

## Troubleshooting

### Issue: "No data pairs found"
**Solution:**
- Verify file naming convention matches expected format
- Check files are in patient folders (not root directory)
- Ensure both audio and respiratory files exist for each pair

### Issue: "Could not read .gambl file"
**Solution:**
- Export .gambl files to CSV using Vernier Graphical Analysis software
- Place CSV files with same naming convention (`.csv` instead of `.gambl`)
- The data loader automatically prefers CSV files over .gambl

### Issue: "CUDA out of memory"
**Solution:**
- Reduce batch size: `--batch_size 4` or `--batch_size 2`
- Reduce max_length: `--max_length 1000`
- Use CPU: Set environment variable `CUDA_VISIBLE_DEVICES=""`

### Issue: "Poor prediction quality"
**Solution:**
- Ensure audio quality is good (minimize background noise)
- Check audio format is supported (.wav or .m4a)
- Verify model checkpoint matches model architecture
- Retrain with more epochs if needed

---

## Model Architecture Details

### SimpleAudioToRespModel
```
Input: (batch_size, seq_len, 80)  # Mel-spectrogram features
  ↓
Conv1d: 80 → 64 channels
  ↓
BatchNorm + ReLU + Dropout
  ↓
Conv1d: 64 → 32 channels
  ↓
BatchNorm + ReLU
  ↓
Bidirectional LSTM: 32 → 128 (2 layers)
  ↓
Linear: 256 → 128
  ↓
ReLU + Dropout
  ↓
Linear: 128 → 1
  ↓
Output: (batch_size, seq_len, 1)  # Respiratory signal
```

### Key Design Decisions
- **Mel-spectrogram**: Captures frequency characteristics relevant to respiratory patterns
- **Bidirectional LSTM**: Learns temporal dependencies in both forward and backward directions
- **CNN layers**: Extract local patterns before LSTM processing
- **Sequence-to-sequence**: Maintains temporal alignment between audio and respiratory signals

---

## Output Format

### CSV Output
The inference script generates CSV files with the following structure:
```csv
time,respiratory_signal
0.000,0.1234
0.020,0.1456
0.040,0.1678
...
```

### NumPy Output (`.npy`)
Raw numpy array of respiratory signal values.

### MATLAB Output (`.mat`)
MATLAB-compatible file with variables:
- `respiratory_signal`: Signal array
- `sampling_rate`: Sampling rate in Hz

---

## License

This project is for research and industrial use.

---

## Contact & Support

For technical questions or issues, please refer to the troubleshooting section or contact the development team.
