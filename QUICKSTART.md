# Quick Start Guide

## Installation

1. **Install Python packages**:
```bash
pip install -r requirements.txt
```

If you encounter issues, install packages individually:
```bash
pip install torch torchaudio
pip install numpy scipy librosa soundfile
pip install scikit-learn matplotlib pandas tqdm
```

## Step 1: Prepare Your Data

### Option A: Use .gambl files directly (Limited support)
The current implementation can read .gambl files, but may not work perfectly due to the binary format.

### Option B: Export .gambl to CSV (Recommended)
1. Open .gambl files in Vernier Graphical Analysis software
2. Export each file to CSV format
3. Save CSV files with the same naming convention:
   - `patient_name_sitting_bp.csv`
   - `patient_name_sitting_gp.csv`
   - etc.

The data loader will automatically prefer CSV files over .gambl files.

## Step 2: Test Your Setup

Run the test script to verify everything is working:
```bash
python test_setup.py
```

This will:
- Check if all packages are installed
- Verify data loading works
- Test model creation
- Report how many data pairs were found

## Step 3: Train the Model

### Basic training (small dataset, quick test):
```bash
python train.py --data_dir . --epochs 10 --batch_size 4 --max_length 1000
```

### Full training (recommended):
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

### Training with GPU (if available):
The script will automatically use GPU if available. To force CPU:
```bash
# Set environment variable
export CUDA_VISIBLE_DEVICES=""
python train.py --data_dir . --epochs 50
```

## Step 4: Monitor Training

During training, checkpoints are saved to the `checkpoints/` directory:
- `checkpoints/best_model.pt` - Best model based on validation loss
- `checkpoints/training_history.png` - Training plots
- `checkpoints/training_history.json` - Training metrics

## Step 5: Convert Audio to Respiratory Signal

Once training is complete, use the inference script:

```bash
python inference.py \
    --audio path/to/your/audio.wav \
    --checkpoint checkpoints/best_model.pt \
    --output predicted_respiratory.csv \
    --visualize
```

## Expected Dataset Size

For good results, you should have:
- **Minimum**: 50-100 data pairs (audio + respiratory signal)
- **Recommended**: 200+ data pairs
- **Optimal**: 500+ data pairs

With your current dataset structure:
- 200 patients × 2 positions × 3 passages × 3 devices = **3600 data pairs**
- This is a good dataset size for training!

## Troubleshooting

### Issue: "No data pairs found"
**Solution**: 
- Check file naming: `{name}_{position}_{device}_{passage}.wav`
- Verify files are in patient folders (not root directory)
- Check that both audio and respiratory files exist

### Issue: "CUDA out of memory"
**Solution**:
- Reduce batch size: `--batch_size 4` or `--batch_size 2`
- Reduce max_length: `--max_length 1000`
- Use CPU: Set `CUDA_VISIBLE_DEVICES=""`

### Issue: "Could not read .gambl file"
**Solution**:
- Export .gambl files to CSV using Vernier software
- Place CSV files in the same directories
- The loader will automatically use CSV files

### Issue: "Poor model performance"
**Solutions**:
- Train for more epochs: `--epochs 100`
- Use full model: `--model_type full`
- Adjust learning rate: `--lr 0.0001` (lower) or `--lr 0.01` (higher)
- Check data quality and alignment
- Ensure CSV exports are correct

## Next Steps

1. **Export .gambl to CSV**: This is the most important step for reliable data loading
2. **Run test_setup.py**: Verify your data is being loaded correctly
3. **Start with small training**: Test with 10 epochs first
4. **Monitor training**: Check the training history plots
5. **Evaluate results**: Test on validation data
6. **Iterate**: Adjust hyperparameters based on results

## File Structure After Training

```
.
├── checkpoints/
│   ├── best_model.pt
│   ├── final_model.pt
│   ├── checkpoint_epoch_*.pt
│   ├── training_history.json
│   └── training_history.png
├── data_loader.py
├── model.py
├── train.py
├── inference.py
└── ... (your data folders)
```

Good luck with your training!

