"""
Convert XML files (from .gambl conversion) to graphs
Parses XML respiratory signal data and generates visualization graphs
"""
import xml.etree.ElementTree as ET
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import Tuple, Optional

def parse_xml_file(xml_file_path: Path) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Parse XML file and extract Time, Force, and Respiration Rate data
    Returns: (time_values, force_values, resp_values)
    """
    time_values = []
    force_values = []
    resp_data_raw = []
    
    print(f"Loading data from: {xml_file_path}")
    
    try:
        # Read the entire file as a single text string
        with open(xml_file_path, 'r', encoding='utf-8') as f:
            full_content = f.read()
        
        # Find the start of the actual XML data
        # This finds the *first* opening angle bracket '<'
        first_tag_index = full_content.find('<')
        
        if first_tag_index == -1:
            raise ValueError("File does not contain any XML tags.")
        
        # Create the clean XML string by slicing
        # This strips all text *before* the first '<'
        clean_xml_string = full_content[first_tag_index:]
        
        print("Successfully stripped non-XML header. Parsing XML...")
        
        # Parse the clean string
        root = ET.fromstring(clean_xml_string)
        
        # Extract data from <DataColumn> tags
        for col in root.findall('.//DataColumn'):
            name_element = col.find('DataObjectName')
            
            # Skip if tag is missing
            if name_element is None or name_element.text is None:
                continue
            
            column_name = name_element.text.strip()
            cells_element = col.find('ColumnCells')
            
            # Skip if no data cells
            if cells_element is None or cells_element.text is None:
                continue
            
            # Get all data, split by the newline character
            data_list = cells_element.text.strip().split('\n')
            
            # Store data based on the column name
            if column_name == 'Time':
                try:
                    time_values = [float(t) for t in data_list if t.strip()]
                    print(f"Found and extracted {len(time_values)} Time points.")
                except ValueError:
                    print("Error converting Time data. Check file for non-numeric values.")
            
            elif column_name == 'Force':
                try:
                    force_values = [float(f) for f in data_list if f.strip()]
                    print(f"Found and extracted {len(force_values)} Force points.")
                except ValueError:
                    print("Error converting Force data. Check file for non-numeric values.")
            
            elif column_name == 'Respiration Rate':
                resp_data_raw = data_list  # Store the raw list with "Z1 1:"
                print(f"Found and extracted {len(resp_data_raw)} raw Respiration points.")
        
    except FileNotFoundError:
        print(f"--- ERROR: FILE NOT FOUND ---")
        print(f"Could not find the file at: {xml_file_path}")
        return None, None, None
    except ValueError as e:
        print(f"--- ERROR: NOT A VALID FILE ---")
        print(e)
        return None, None, None
    except ET.ParseError as e:
        print(f"--- ERROR: XML PARSE FAILED ---")
        print(f"The XML data itself seems to be broken. Error: {e}")
        return None, None, None
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        return None, None, None
    
    # Process and filter respiration data
    resp_times_filtered = []
    resp_values_filtered = []
    
    if time_values and resp_data_raw:
        # Check that the data lists are parallel
        if len(time_values) == len(resp_data_raw):
            print("Filtering Respiration Rate data...")
            for i, resp_str in enumerate(resp_data_raw):
                try:
                    # Try to convert the respiration value to a float
                    resp_val = float(resp_str)
                    
                    # If successful, add both the value and its corresponding time
                    resp_values_filtered.append(resp_val)
                    resp_times_filtered.append(time_values[i])
                
                except ValueError:
                    # This catches 'Z1 1:' and any other non-numeric text
                    # We simply skip this data point
                    pass
            print(f"Finished filtering. Found {len(resp_values_filtered)} valid respiration points.")
        else:
            print("--- WARNING: Data mismatch ---")
            print(f"Time has {len(time_values)} points but Respiration has {len(resp_data_raw)} points.")
    else:
        print("--- WARNING: Missing Time or Respiration data. Cannot filter.")
    
    # Convert to numpy arrays
    time_arr = np.array(time_values) if time_values else None
    force_arr = np.array(force_values) if force_values else None
    resp_times_arr = np.array(resp_times_filtered) if resp_times_filtered else None
    resp_values_arr = np.array(resp_values_filtered) if resp_values_filtered else None
    
    return time_arr, force_arr, (resp_times_arr, resp_values_arr)


def plot_respiratory_signal(time_values: np.ndarray, 
                            force_values: Optional[np.ndarray],
                            resp_data: Optional[Tuple[np.ndarray, np.ndarray]],
                            output_path: Path,
                            title: str = "Respiratory Signal"):
    """
    Plot respiratory signal data
    """
    # Check if data was actually loaded
    if time_values is None or (force_values is None and resp_data is None):
        print("--- WARNING: NO DATA TO PLOT ---")
        return False
    
    print("Generating plot...")
    
    # Determine number of subplots
    has_force = force_values is not None and len(force_values) > 0
    has_resp = resp_data is not None and resp_data[0] is not None and len(resp_data[0]) > 0
    
    if has_force and has_resp:
        # Create a figure with two subplots (one on top of the other)
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
        
        # Plot 1: Force vs. Time
        ax1.plot(time_values[:len(force_values)], force_values, color='#d62728', linewidth=1.5)
        ax1.set_ylabel('Force (N)', fontweight='bold')
        ax1.set_title(f'{title} - Sensor Data', fontsize=14)
        ax1.grid(True, linestyle='-', alpha=0.7)
        if len(time_values) > 0:
            ax1.set_xlim(0, max(time_values))
        ax1.set_ylim(-10, 30)  # Typical range
        
        # Plot 2: Respiration Rate vs. Time
        resp_times, resp_values = resp_data
        ax2.plot(resp_times, resp_values, color='#9467bd', linewidth=1.5)
        ax2.set_ylabel('Respiration Rate (bpm)', fontweight='bold')
        ax2.set_xlabel('Time (s)', fontweight='bold')
        ax2.grid(True, linestyle='-', alpha=0.7)
        if len(resp_times) > 0:
            ax2.set_xlim(0, max(resp_times))
        ax2.set_ylim(0, 30)  # Typical range
        
    elif has_force:
        # Only force data
        fig, ax1 = plt.subplots(1, 1, figsize=(10, 6))
        ax1.plot(time_values[:len(force_values)], force_values, color='#d62728', linewidth=1.5)
        ax1.set_ylabel('Force (N)', fontweight='bold')
        ax1.set_xlabel('Time (s)', fontweight='bold')
        ax1.set_title(f'{title} - Force Signal', fontsize=14)
        ax1.grid(True, linestyle='-', alpha=0.7)
        if len(time_values) > 0:
            ax1.set_xlim(0, max(time_values))
        ax1.set_ylim(-10, 30)
        
    elif has_resp:
        # Only respiration data
        fig, ax2 = plt.subplots(1, 1, figsize=(10, 6))
        resp_times, resp_values = resp_data
        ax2.plot(resp_times, resp_values, color='#9467bd', linewidth=1.5)
        ax2.set_ylabel('Respiration Rate (bpm)', fontweight='bold')
        ax2.set_xlabel('Time (s)', fontweight='bold')
        ax2.set_title(f'{title} - Respiration Rate', fontsize=14)
        ax2.grid(True, linestyle='-', alpha=0.7)
        if len(resp_times) > 0:
            ax2.set_xlim(0, max(resp_times))
        ax2.set_ylim(0, 30)
    else:
        print("No valid data to plot")
        return False
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Graph saved to: {output_path}")
    plt.close()
    
    return True


def xml_to_graph(xml_file_path: Path, output_path: Optional[Path] = None, show_plot: bool = False):
    """
    Convert XML file to graph
    """
    if output_path is None:
        output_path = xml_file_path.with_suffix('.png')
    
    # Parse XML
    time_values, force_values, resp_data = parse_xml_file(xml_file_path)
    
    if time_values is None:
        print(f"Failed to parse {xml_file_path}")
        return False
    
    # Create title from filename
    title = xml_file_path.stem.replace('_', ' ').title()
    
    # Plot
    success = plot_respiratory_signal(time_values, force_values, resp_data, output_path, title)
    
    if show_plot:
        plt.show()
    
    return success


def convert_all_xml_to_graphs(xml_dir: Path, output_dir: Optional[Path] = None):
    """
    Convert all XML files in directory to graphs
    """
    if output_dir is None:
        output_dir = xml_dir / 'graphs'
    output_dir.mkdir(exist_ok=True)
    
    # Find all XML files
    xml_files = list(xml_dir.rglob('*.xml'))
    
    print(f"Found {len(xml_files)} XML files")
    
    converted = 0
    failed = 0
    
    for xml_file in xml_files:
        # Create output path maintaining directory structure
        rel_path = xml_file.relative_to(xml_dir)
        graph_file = output_dir / rel_path.with_suffix('.png')
        graph_file.parent.mkdir(parents=True, exist_ok=True)
        
        if xml_to_graph(xml_file, graph_file):
            converted += 1
        else:
            failed += 1
    
    print(f"\nConversion complete:")
    print(f"  Converted: {converted}")
    print(f"  Failed: {failed}")
    print(f"  Output directory: {output_dir}")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Convert XML files to graphs')
    parser.add_argument('--input', type=str, default='xml_exports', help='Input directory with XML files')
    parser.add_argument('--output', type=str, default=None, help='Output directory for graphs')
    parser.add_argument('--file', type=str, default=None, help='Convert single file')
    parser.add_argument('--show', action='store_true', help='Show plots (for single file)')
    
    args = parser.parse_args()
    
    if args.file:
        # Convert single file
        xml_path = Path(args.file)
        xml_to_graph(xml_path, show_plot=args.show)
    else:
        # Convert all files in directory
        xml_dir = Path(args.input)
        output_dir = Path(args.output) if args.output else None
        convert_all_xml_to_graphs(xml_dir, output_dir)

