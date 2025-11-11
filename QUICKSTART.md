# Quick Start Guide

Get up and running with the Audio-to-Respiratory Signal Conversion Model in 5 minutes.

## Installation

```bash
pip install -r requirements.txt
```

## Quick Inference (Using Pre-trained Model)

Convert an audio file to respiratory signal:

```bash
python inference.py \
    --audio path/to/audio.wav \
    --checkpoint checkpoints/best_model.pt \
    --output respiratory_output.csv \
    --visualize
```

## Convert XML Files to Graphs

If you have XML files from `xml_exports/`:

```bash
# Single file
python xml_to_graph.py --file path/to/file.xml

# Batch conversion
python xml_to_graph.py --input xml_exports --output graphs
```

## Training (Optional)

If you want to retrain the model:

```bash
python train.py \
    --data_dir . \
    --model_type simple \
    --batch_size 8 \
    --epochs 50 \
    --save_dir checkpoints
```

## Model Performance

- **RMSE**: 1.21
- **MAE**: 0.17
- **Validation Loss**: 1.46
- **Trained on**: 3,600 pairs from 200 patients

## Common Issues

**"No data pairs found"**
- Check file naming: `{name}_{passage}_{position}_{device}.wav`
- Verify files are in patient folders

**"CUDA out of memory"**
- Reduce batch size: `--batch_size 4`

**"Could not read .gambl file"**
- Use `gambl_to_xml.py` to convert to XML first

---

For detailed documentation, see [README.md](README.md).

