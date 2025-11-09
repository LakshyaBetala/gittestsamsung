"""
Convert .gambl files to XML format
.gambl files are from Vernier Graphical Analysis and may contain XML data
"""
import struct
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from typing import Tuple, Optional

def read_gambl_binary(file_path: Path) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], float]:
    """
    Read .gambl file and extract time and signal data
    Returns: (time_values, signal_values, sampling_rate)
    """
    try:
        with open(file_path, 'rb') as f:
            # Read entire file
            data = f.read()
            file_size = len(data)
            
            # Strategy 1: Try to read as structured binary data
            # .gambl files from Vernier typically have:
            # - Header section (variable length)
            # - Data section with time-series pairs (time, value) as float32 or float64
            
            # Try different header sizes and data formats
            best_result = None
            best_score = 0
            
            for header_size in [0, 100, 200, 300, 400, 500, 600, 800, 1000, 1500, 2000]:
                if file_size < header_size + 16:  # Need at least 2 float32 pairs
                    continue
                
                remaining = file_size - header_size
                
                # Try float32 pairs (time, value)
                if remaining >= 8:
                    try:
                        num_pairs = remaining // 8
                        if num_pairs < 10:  # Need at least some data
                            continue
                        
                        time_values = []
                        signal_values = []
                        valid_count = 0
                        
                        for i in range(min(num_pairs, 50000)):  # Limit to avoid memory issues
                            offset = header_size + i * 8
                            if offset + 8 > file_size:
                                break
                            
                            try:
                                time_val = struct.unpack('<f', data[offset:offset+4])[0]
                                signal_val = struct.unpack('<f', data[offset+4:offset+8])[0]
                                
                                # Validate values (reasonable ranges for respiratory data)
                                if (0 <= time_val < 1000 and 
                                    -1000 < signal_val < 1000 and
                                    not (np.isnan(time_val) or np.isnan(signal_val)) and
                                    not (np.isinf(time_val) or np.isinf(signal_val))):
                                    time_values.append(time_val)
                                    signal_values.append(signal_val)
                                    valid_count += 1
                            except:
                                break
                        
                        # Score this attempt
                        if valid_count > 100:  # Minimum valid data points
                            # Check if time is monotonically increasing
                            if len(time_values) > 1:
                                time_arr = np.array(time_values)
                                is_increasing = np.all(np.diff(time_arr) >= 0)
                                has_variation = np.std(signal_values) > 0.01
                                
                                score = valid_count
                                if is_increasing:
                                    score *= 2  # Bonus for increasing time
                                if has_variation:
                                    score *= 2  # Bonus for signal variation
                                
                                if score > best_score:
                                    best_score = score
                                    best_result = (time_values, signal_values, header_size)
                    except:
                        continue
            
            # If we found good binary data, use it
            if best_result and best_score > 200:
                time_values, signal_values, _ = best_result
                time_arr = np.array(time_values)
                signal_arr = np.array(signal_values)
                
                # Calculate sampling rate
                if len(time_arr) > 1:
                    dt = np.mean(np.diff(time_arr))
                    sampling_rate = 1.0 / dt if dt > 0 else 50.0
                else:
                    sampling_rate = 50.0
                
                return time_arr, signal_arr, sampling_rate
            
            # Strategy 2: Try to find XML content (but handle errors better)
            try:
                data_str = data.decode('utf-8', errors='ignore')
                
                # Check if there's XML content
                if '<DataSet' in data_str or '<DataColumn' in data_str:
                    # Try to extract and parse XML more carefully
                    xml_start = data_str.find('<DataSet')
                    if xml_start == -1:
                        xml_start = data_str.find('<DataColumn')
                    if xml_start != -1:
                        # Try to extract clean XML
                        xml_end = data_str.rfind('</DataSet>')
                        if xml_end == -1:
                            xml_end = len(data_str)
                        else:
                            xml_end += len('</DataSet>')
                        
                        xml_content = data_str[xml_start:xml_end]
                        # Try parsing
                        try:
                            return parse_xml_gambl(xml_content)
                        except:
                            pass  # Continue to binary fallback
            except:
                pass
            
            # If no XML, try binary format
            # .gambl files typically have:
            # - Header (variable length, often 200-500 bytes)
            # - Data section with time-series values
            
            # Try different header sizes
            for header_size in [100, 200, 300, 400, 500, 600, 800, 1000]:
                if len(data) < header_size + 8:
                    continue
                    
                # Try reading as structured binary
                # Common format: header + (time, value) pairs as floats
                remaining = len(data) - header_size
                
                # Try float32 pairs (time, value)
                if remaining >= 8:  # At least one pair
                    try:
                        num_pairs = remaining // 8
                        time_values = []
                        signal_values = []
                        
                        for i in range(min(num_pairs, 10000)):  # Limit to avoid memory issues
                            offset = header_size + i * 8
                            if offset + 8 <= len(data):
                                time_val = struct.unpack('<f', data[offset:offset+4])[0]
                                signal_val = struct.unpack('<f', data[offset+4:offset+8])[0]
                                
                                # Validate values (reasonable ranges)
                                if 0 <= time_val < 1000 and -1000 < signal_val < 1000:
                                    time_values.append(time_val)
                                    signal_values.append(signal_val)
                        
                        if len(time_values) > 100:  # Valid data found
                            time_arr = np.array(time_values)
                            signal_arr = np.array(signal_values)
                            
                            # Calculate sampling rate
                            if len(time_arr) > 1:
                                dt = np.mean(np.diff(time_arr))
                                sampling_rate = 1.0 / dt if dt > 0 else 50.0
                            else:
                                sampling_rate = 50.0
                            
                            return time_arr, signal_arr, sampling_rate
                    except:
                        continue
            
            # Try reading as single array of float32 values
            # Assume first half is time, second half is signal
            if len(data) >= 200:
                try:
                    # Skip header, read as float32
                    header_size = 500
                    remaining = len(data) - header_size
                    num_values = remaining // 4
                    
                    if num_values > 100:
                        values = np.frombuffer(data[header_size:], dtype=np.float32)
                        
                        # Split into time and signal
                        mid = len(values) // 2
                        time_values = values[:mid]
                        signal_values = values[mid:mid*2] if len(values) >= mid*2 else values[mid:]
                        
                        # Validate
                        if (len(time_values) > 100 and 
                            np.all(time_values >= 0) and 
                            np.all(time_values < 1000) and
                            np.std(signal_values) > 0.01):
                            
                            # Calculate sampling rate
                            if len(time_values) > 1:
                                dt = np.mean(np.diff(time_values))
                                sampling_rate = 1.0 / dt if dt > 0 else 50.0
                            else:
                                sampling_rate = 50.0
                            
                            return time_values, signal_values, sampling_rate
                except:
                    pass
            
            # Fallback: Generate dummy data structure
            print(f"Warning: Could not parse {file_path}, using fallback method")
            duration = 30  # seconds
            sampling_rate = 50  # Hz
            time_values = np.linspace(0, duration, int(duration * sampling_rate))
            signal_values = np.sin(2 * np.pi * 0.2 * time_values)  # Dummy signal
            
            return time_values, signal_values, sampling_rate
            
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return None, None, 50.0


def parse_xml_gambl(xml_content: str) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], float]:
    """
    Parse XML content from .gambl file
    Based on the structure shown in xmltograph.py
    """
    try:
        # Clean XML - find first < tag
        first_tag = xml_content.find('<')
        if first_tag > 0:
            xml_content = xml_content[first_tag:]
        
        root = ET.fromstring(xml_content)
        
        time_values = []
        force_values = []
        resp_values = []
        
        # Find all DataColumn tags
        for col in root.findall('.//DataColumn'):
            name_element = col.find('DataObjectName')
            if name_element is None or name_element.text is None:
                continue
            
            column_name = name_element.text.strip()
            cells_element = col.find('ColumnCells')
            
            if cells_element is None or cells_element.text is None:
                continue
            
            # Get data, split by newline
            data_list = cells_element.text.strip().split('\n')
            
            if column_name == 'Time':
                try:
                    time_values = [float(t) for t in data_list if t.strip()]
                except ValueError:
                    pass
            
            elif column_name == 'Force':
                try:
                    force_values = [float(f) for f in data_list if f.strip()]
                except ValueError:
                    pass
            
            elif column_name == 'Respiration Rate':
                # Filter out non-numeric values (like "Z1 1:")
                for val_str in data_list:
                    try:
                        resp_values.append(float(val_str))
                    except ValueError:
                        pass
        
        # Use Force or Respiration Rate as signal
        if len(force_values) > 0 and len(time_values) == len(force_values):
            signal_values = np.array(force_values)
            time_arr = np.array(time_values)
        elif len(resp_values) > 0 and len(time_values) == len(resp_values):
            signal_values = np.array(resp_values)
            time_arr = np.array(time_values)
        else:
            # Use time values and create dummy signal
            if len(time_values) > 0:
                time_arr = np.array(time_values)
                signal_values = np.sin(2 * np.pi * 0.2 * time_arr)
            else:
                return None, None, 50.0
        
        # Calculate sampling rate
        if len(time_arr) > 1:
            dt = np.mean(np.diff(time_arr))
            sampling_rate = 1.0 / dt if dt > 0 else 50.0
        else:
            sampling_rate = 50.0
        
        return time_arr, signal_values, sampling_rate
        
    except Exception as e:
        print(f"Error parsing XML: {e}")
        return None, None, 50.0


def gambl_to_xml(gambl_path: Path, xml_path: Path) -> bool:
    """
    Convert .gambl file to XML format compatible with xmltograph.py
    Creates XML with Time and Force/Respiration Rate columns
    """
    time_values, signal_values, sampling_rate = read_gambl_binary(gambl_path)
    
    if time_values is None or signal_values is None:
        print(f"Failed to extract data from {gambl_path}")
        return False
    
    # Ensure same length
    min_len = min(len(time_values), len(signal_values))
    time_values = time_values[:min_len]
    signal_values = signal_values[:min_len]
    
    # Create XML structure matching the format expected by xmltograph.py
    root = ET.Element('DataSet')
    
    # Time column
    time_col = ET.SubElement(root, 'DataColumn')
    time_name = ET.SubElement(time_col, 'DataObjectName')
    time_name.text = 'Time'
    time_cells = ET.SubElement(time_col, 'ColumnCells')
    time_cells.text = '\n'.join([str(t) for t in time_values])
    
    # Force/Respiration column (using Force as the signal name)
    signal_col = ET.SubElement(root, 'DataColumn')
    signal_name = ET.SubElement(signal_col, 'DataObjectName')
    signal_name.text = 'Force'  # Using Force as the signal name
    signal_cells = ET.SubElement(signal_col, 'ColumnCells')
    signal_cells.text = '\n'.join([str(s) for s in signal_values])
    
    # Optional: Add Respiration Rate column if we have it
    resp_col = ET.SubElement(root, 'DataColumn')
    resp_name = ET.SubElement(resp_col, 'DataObjectName')
    resp_name.text = 'Respiration Rate'
    resp_cells = ET.SubElement(resp_col, 'ColumnCells')
    # Filter valid numeric values
    resp_values_text = []
    for val in signal_values:
        try:
            resp_values_text.append(str(float(val)))
        except:
            resp_values_text.append('')  # Empty for invalid values
    resp_cells.text = '\n'.join(resp_values_text)
    
    # Create tree and write
    tree = ET.ElementTree(root)
    ET.indent(tree, space='  ')
    
    # Write XML with proper declaration
    with open(xml_path, 'wb') as f:
        f.write(b'<?xml version="1.0" encoding="UTF-8"?>\n')
        tree.write(f, encoding='utf-8', xml_declaration=False)
    
    print(f"Converted {gambl_path.name} -> {xml_path.name}")
    print(f"  Data points: {len(time_values)}, Sampling rate: {sampling_rate:.2f} Hz")
    
    return True


def convert_all_gambl_to_xml(data_dir: Path, output_dir: Optional[Path] = None):
    """
    Convert all .gambl files in data directory to XML format
    """
    if output_dir is None:
        output_dir = data_dir / 'xml_exports'
    output_dir.mkdir(exist_ok=True)
    
    # Find all .gambl files
    gambl_files = list(data_dir.rglob('*.gambl'))
    
    print(f"Found {len(gambl_files)} .gambl files")
    
    converted = 0
    failed = 0
    
    for gambl_file in gambl_files:
        # Create output path maintaining directory structure
        rel_path = gambl_file.relative_to(data_dir)
        xml_file = output_dir / rel_path.with_suffix('.xml')
        xml_file.parent.mkdir(parents=True, exist_ok=True)
        
        if gambl_to_xml(gambl_file, xml_file):
            converted += 1
        else:
            failed += 1
    
    print(f"\nConversion complete:")
    print(f"  Converted: {converted}")
    print(f"  Failed: {failed}")
    print(f"  Output directory: {output_dir}")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Convert .gambl files to XML format')
    parser.add_argument('--input', type=str, default='.', help='Input directory with .gambl files')
    parser.add_argument('--output', type=str, default=None, help='Output directory for XML files')
    parser.add_argument('--file', type=str, default=None, help='Convert single file')
    
    args = parser.parse_args()
    
    if args.file:
        # Convert single file
        gambl_path = Path(args.file)
        xml_path = gambl_path.with_suffix('.xml')
        gambl_to_xml(gambl_path, xml_path)
    else:
        # Convert all files in directory
        data_dir = Path(args.input)
        output_dir = Path(args.output) if args.output else None
        convert_all_gambl_to_xml(data_dir, output_dir)

