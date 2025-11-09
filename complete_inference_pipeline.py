"""
Complete pipeline: Audio → Respiratory Signal → XML → Graph
Automates the entire workflow from audio input to visual graph output
"""
import sys
import torch
import numpy as np
import pandas as pd
import xml.etree.ElementTree as ET
from pathlib import Path
from inference import load_model, predict_respiratory, save_respiratory_signal
from xml_to_graph import xml_to_graph


def audio_to_respiratory_graph(audio_path, checkpoint_path, output_dir='outputs', visualize=True):
    """
    Complete pipeline: Audio → Respiratory Signal → XML → Graph
    
    Args:
        audio_path: Path to input audio file
        checkpoint_path: Path to trained model checkpoint
        output_dir: Directory to save outputs
        visualize: Whether to generate visualization graph
    
    Returns:
        Tuple of (csv_path, xml_path, graph_path)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    audio_path = Path(audio_path)
    checkpoint_path = Path(checkpoint_path)
    
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    print("=" * 60)
    print(f"Processing: {audio_path.name}")
    print("=" * 60)
    
    # Step 1: Load model and predict respiratory signal
    print("\n[Step 1/4] Loading model and predicting respiratory signal...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = load_model(checkpoint_path, 'simple', hidden_dim=128, num_layers=2, device=str(device))
    resp_signal, sampling_rate = predict_respiratory(audio_path, model, str(device))
    
    print(f"  ✓ Predicted {len(resp_signal)} samples")
    print(f"  ✓ Sampling rate: {sampling_rate:.2f} Hz")
    print(f"  ✓ Duration: {len(resp_signal) / sampling_rate:.2f} seconds")
    
    # Step 2: Save as CSV
    print("\n[Step 2/4] Saving respiratory signal as CSV...")
    csv_path = output_dir / f"{audio_path.stem}_respiratory.csv"
    save_respiratory_signal(resp_signal, csv_path, sampling_rate, 'csv')
    print(f"  ✓ Saved: {csv_path}")
    
    # Step 3: Convert CSV to XML
    print("\n[Step 3/4] Converting to XML format...")
    df = pd.read_csv(csv_path)
    time_values = df['time'].values
    resp_values = df['respiratory_signal'].values
    
    # Create XML structure matching xmltograph.py format
    root = ET.Element('DataSet')
    
    # Time column
    time_col = ET.SubElement(root, 'DataColumn')
    time_name = ET.SubElement(time_col, 'DataObjectName')
    time_name.text = 'Time'
    time_cells = ET.SubElement(time_col, 'ColumnCells')
    time_cells.text = '\n'.join([str(t) for t in time_values])
    
    # Force column (respiratory signal)
    force_col = ET.SubElement(root, 'DataColumn')
    force_name = ET.SubElement(force_col, 'DataObjectName')
    force_name.text = 'Force'
    force_cells = ET.SubElement(force_col, 'ColumnCells')
    force_cells.text = '\n'.join([str(r) for r in resp_values])
    
    # Respiration Rate column (optional, using same values)
    resp_col = ET.SubElement(root, 'DataColumn')
    resp_name = ET.SubElement(resp_col, 'DataObjectName')
    resp_name.text = 'Respiration Rate'
    resp_cells = ET.SubElement(resp_col, 'ColumnCells')
    # Filter valid numeric values
    resp_cells.text = '\n'.join([str(r) if not (np.isnan(r) or np.isinf(r)) else '' 
                                 for r in resp_values])
    
    # Save XML
    xml_path = output_dir / f"{audio_path.stem}_respiratory.xml"
    tree = ET.ElementTree(root)
    ET.indent(tree, space='  ')
    with open(xml_path, 'wb') as f:
        f.write(b'<?xml version="1.0" encoding="UTF-8"?>\n')
        tree.write(f, encoding='utf-8', xml_declaration=False)
    print(f"  ✓ Saved: {xml_path}")
    
    # Step 4: Convert XML to graph
    if visualize:
        print("\n[Step 4/4] Generating graph from XML...")
        graph_path = output_dir / f"{audio_path.stem}_respiratory_graph.png"
        success = xml_to_graph(xml_path, graph_path, show_plot=False)
        if success:
            print(f"  ✓ Saved: {graph_path}")
        else:
            print(f"  ⚠ Warning: Graph generation had issues")
    else:
        graph_path = None
    
    print("\n" + "=" * 60)
    print("✓ Pipeline Complete!")
    print("=" * 60)
    print(f"Output files saved to: {output_dir}/")
    print(f"  - CSV: {csv_path.name}")
    print(f"  - XML: {xml_path.name}")
    if graph_path:
        print(f"  - Graph: {graph_path.name}")
    
    return csv_path, xml_path, graph_path


def batch_process(audio_dir, checkpoint_path, output_dir='outputs', pattern='*.wav'):
    """
    Process multiple audio files in batch
    
    Args:
        audio_dir: Directory containing audio files
        checkpoint_path: Path to trained model checkpoint
        output_dir: Directory to save outputs
        pattern: File pattern to match (default: '*.wav')
    """
    audio_dir = Path(audio_dir)
    audio_files = list(audio_dir.rglob(pattern))
    
    print(f"Found {len(audio_files)} audio files to process")
    
    for i, audio_file in enumerate(audio_files, 1):
        print(f"\n[{i}/{len(audio_files)}] Processing: {audio_file.name}")
        try:
            audio_to_respiratory_graph(audio_file, checkpoint_path, output_dir, visualize=True)
        except Exception as e:
            print(f"  ✗ Error processing {audio_file.name}: {e}")
            continue
    
    print(f"\n✓ Batch processing complete! Processed {len(audio_files)} files.")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Complete pipeline: Audio → Respiratory Signal → XML → Graph'
    )
    parser.add_argument('--audio', type=str, help='Input audio file path')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pt',
                       help='Model checkpoint path')
    parser.add_argument('--output_dir', type=str, default='outputs',
                       help='Output directory')
    parser.add_argument('--batch', type=str, default=None,
                       help='Process all audio files in directory (e.g., patient folder)')
    parser.add_argument('--pattern', type=str, default='*.wav',
                       help='File pattern for batch processing')
    parser.add_argument('--no-visualize', action='store_true',
                       help='Skip graph generation')
    
    args = parser.parse_args()
    
    if args.batch:
        # Batch processing
        batch_process(args.batch, args.checkpoint, args.output_dir, args.pattern)
    elif args.audio:
        # Single file processing
        audio_to_respiratory_graph(
            args.audio, 
            args.checkpoint, 
            args.output_dir,
            visualize=not args.no_visualize
        )
    else:
        print("Error: Either --audio or --batch must be specified")
        print("\nUsage examples:")
        print("  Single file:")
        print("    python complete_inference_pipeline.py --audio test.wav")
        print("  Batch processing:")
        print("    python complete_inference_pipeline.py --batch <patient_folder>/")
        sys.exit(1)

