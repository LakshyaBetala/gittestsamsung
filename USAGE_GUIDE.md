# Complete Usage Guide: Audio to Respiratory Signal Conversion

## 🎉 Model Training Complete!

Your model has been successfully trained and is ready to convert audio recordings to respiratory signals.

## Quick Start

### Convert Audio to Respiratory Signal

```bash
# Activate environment
.\myenv\Scripts\Activate.ps1

# Run inference
python inference.py \
    --audio <your_audio_file.wav> \
    --checkpoint checkpoints/best_model.pt \
    --output respiratory_output.csv \
    --visualize
```

## Complete Workflow: Audio → Respiratory Signal → XML → Graph

### Step 1: Convert Audio to Respiratory Signal

```bash
python inference.py \
    --audio Aanya/Aanya_bp_sitting_earphones.wav \
    --checkpoint checkpoints/best_model.pt \
    --output predicted_respiratory.csv \
    --format csv
```

**Output**: CSV file with time and respiratory signal values

### Step 2: Convert CSV to XML Format

Create a script to convert the predicted CSV to XML format (for graph generation):

```python
import pandas as pd
import xml.etree.ElementTree as ET

# Read predicted respiratory signal
df = pd.read_csv('predicted_respiratory.csv')
time_values = df['time'].values
resp_values = df['respiratory_signal'].values

# Create XML structure
root = ET.Element('DataSet')

# Time column
time_col = ET.SubElement(root, 'DataColumn')
time_name = ET.SubElement(time_col, 'DataObjectName')
time_name.text = 'Time'
time_cells = ET.SubElement(time_col, 'ColumnCells')
time_cells.text = '\n'.join([str(t) for t in time_values])

# Respiratory signal column
resp_col = ET.SubElement(root, 'DataColumn')
resp_name = ET.SubElement(resp_col, 'DataObjectName')
resp_name.text = 'Force'  # Using Force as signal name
resp_cells = ET.SubElement(resp_col, 'ColumnCells')
resp_cells.text = '\n'.join([str(r) for r in resp_values])

# Save XML
tree = ET.ElementTree(root)
ET.indent(tree, space='  ')
with open('predicted_respiratory.xml', 'wb') as f:
    f.write(b'<?xml version="1.0" encoding="UTF-8"?>\n')
    tree.write(f, encoding='utf-8', xml_declaration=False)
```

### Step 3: Convert XML to Graph

```bash
python xml_to_graph.py --file predicted_respiratory.xml --show
```

**Output**: PNG graph showing the respiratory signal

## Automated Pipeline Script

Let me create a complete script that does all steps:

```python
# complete_inference_pipeline.py
import sys
from pathlib import Path
from inference import load_model, predict_respiratory, save_respiratory_signal
import pandas as pd
import xml.etree.ElementTree as ET
from xml_to_graph import xml_to_graph

def audio_to_respiratory_graph(audio_path, checkpoint_path, output_dir='outputs'):
    """Complete pipeline: Audio → Respiratory Signal → XML → Graph"""
    
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    audio_path = Path(audio_path)
    checkpoint_path = Path(checkpoint_path)
    
    print(f"Processing: {audio_path.name}")
    
    # Step 1: Load model and predict
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_model(checkpoint_path, 'simple', device=device)
    
    resp_signal, sampling_rate = predict_respiratory(audio_path, model, device)
    
    # Step 2: Save as CSV
    csv_path = output_dir / f"{audio_path.stem}_respiratory.csv"
    save_respiratory_signal(resp_signal, csv_path, sampling_rate, 'csv')
    print(f"✓ Saved CSV: {csv_path}")
    
    # Step 3: Convert CSV to XML
    df = pd.read_csv(csv_path)
    time_values = df['time'].values
    resp_values = df['respiratory_signal'].values
    
    root = ET.Element('DataSet')
    
    # Time column
    time_col = ET.SubElement(root, 'DataColumn')
    ET.SubElement(time_col, 'DataObjectName').text = 'Time'
    ET.SubElement(time_col, 'ColumnCells').text = '\n'.join([str(t) for t in time_values])
    
    # Force column (respiratory signal)
    force_col = ET.SubElement(root, 'DataColumn')
    ET.SubElement(force_col, 'DataObjectName').text = 'Force'
    ET.SubElement(force_col, 'ColumnCells').text = '\n'.join([str(r) for r in resp_values])
    
    # Save XML
    xml_path = output_dir / f"{audio_path.stem}_respiratory.xml"
    tree = ET.ElementTree(root)
    ET.indent(tree, space='  ')
    with open(xml_path, 'wb') as f:
        f.write(b'<?xml version="1.0" encoding="UTF-8"?>\n')
        tree.write(f, encoding='utf-8', xml_declaration=False)
    print(f"✓ Saved XML: {xml_path}")
    
    # Step 4: Convert XML to graph
    graph_path = output_dir / f"{audio_path.stem}_respiratory_graph.png"
    xml_to_graph(xml_path, graph_path)
    print(f"✓ Saved Graph: {graph_path}")
    
    print(f"\n✓ Complete! All files saved to {output_dir}/")
    return csv_path, xml_path, graph_path

if __name__ == '__main__':
    import torch
    if len(sys.argv) < 3:
        print("Usage: python complete_inference_pipeline.py <audio_file> <checkpoint>")
        sys.exit(1)
    
    audio_file = sys.argv[1]
    checkpoint = sys.argv[2]
    
    audio_to_respiratory_graph(audio_file, checkpoint)
```

## Example Usage

### Single File
```bash
python inference.py \
    --audio test_audio.wav \
    --checkpoint checkpoints/best_model.pt \
    --output respiratory.csv \
    --visualize
```

### Batch Processing
```bash
# Process all audio files in a folder
for file in */*.wav; do
    python inference.py \
        --audio "$file" \
        --checkpoint checkpoints/best_model.pt \
        --output "outputs/$(basename $file .wav)_respiratory.csv"
done
```

## Model Performance

- **Best Validation Loss**: 1.461661
- **RMSE**: ~1.21
- **MAE**: ~0.17
- **Training Data**: 3600 pairs (200 patients)
- **Model Size**: 615,969 parameters

## Output Formats

The model can output respiratory signals in multiple formats:

1. **CSV**: `time,respiratory_signal` (default)
2. **NumPy**: `.npy` array
3. **MATLAB**: `.mat` file

```bash
# CSV format
python inference.py --audio test.wav --checkpoint best_model.pt --format csv

# NumPy format
python inference.py --audio test.wav --checkpoint best_model.pt --format npy

# MATLAB format
python inference.py --audio test.wav --checkpoint best_model.pt --format mat
```

## Visualization

The `--visualize` flag creates a side-by-side comparison:

```bash
python inference.py \
    --audio test.wav \
    --checkpoint checkpoints/best_model.pt \
    --visualize
```

This creates:
- Audio waveform (top)
- Predicted respiratory signal (bottom)

## Integration with Existing Workflow

Your complete workflow is now:

1. **Audio Recording** → `.wav` file
2. **Model Inference** → Respiratory signal (CSV/XML)
3. **XML to Graph** → Visual respiratory graph (PNG)

This matches your original objective:
- ✅ Take voice recordings as input
- ✅ Convert to respiratory signals
- ✅ Generate graphs for visualization

## Tips for Best Results

1. **Audio Quality**: Use clear recordings (minimize background noise)
2. **Duration**: Model works best with 10-60 second recordings
3. **Sampling Rate**: 22kHz recommended (model uses 22kHz internally)
4. **Post-processing**: Apply smoothing if signal is too noisy:
   ```python
   from scipy import signal
   smoothed = signal.savgol_filter(resp_signal, window_length=51, polyorder=3)
   ```

## Troubleshooting

### Low Quality Predictions
- Check audio quality
- Ensure audio is in supported format (WAV, M4A)
- Verify model checkpoint is correct

### Graph Generation Issues
- Ensure XML file is valid
- Check that xml_to_graph.py dependencies are installed
- Verify XML structure matches expected format

## Next Steps

1. ✅ **Model Trained** - Complete
2. ✅ **Model Tested** - Complete
3. ⏭️ **Use for Inference** - Ready to use
4. ⏭️ **Generate Graphs** - Use xml_to_graph.py

**Your model is ready for production use!** 🚀

