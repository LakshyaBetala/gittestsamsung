"""
Data loader for audio and respiratory signal files
Handles reading .wav/.m4a audio files and .gambl respiratory signal files
"""
import numpy as np
import librosa
import soundfile as sf
from pathlib import Path
from typing import Tuple, List, Optional
import struct
import warnings
warnings.filterwarnings('ignore')

class GamblReader:
    """Read respiratory signals from .gambl files (Vernier Graphical Analysis format)"""
    
    def __init__(self, use_xml: bool = True):
        """
        Args:
            use_xml: If True, prefer XML exports over direct .gambl reading
        """
        self.sampling_rate = None
        self.use_xml = use_xml
        
    def read_gambl(self, file_path: Path) -> Tuple[np.ndarray, float]:
        """
        Read respiratory signal from .gambl file
        Returns: (signal_array, sampling_rate)
        """
        # Try to use XML export if available
        if self.use_xml:
            # Look for XML in xml_exports directory at the same level as patient folder
            patient_folder = file_path.parent
            xml_exports_dir = patient_folder.parent / 'xml_exports' / patient_folder.name
            xml_path = xml_exports_dir / file_path.name.replace('.gambl', '.xml')
            if xml_path.exists():
                return self.read_xml(xml_path)
        
        try:
            with open(file_path, 'rb') as f:
                # Read header
                header = f.read(100)
                
                # Try to parse the binary format
                # .gambl files typically store time-series data
                # Format appears to be: header + data points
                
                # Read file size
                f.seek(0, 2)
                file_size = f.tell()
                f.seek(0)
                
                # Try to find data section (skip header, look for numeric data)
                # Common pattern: header ends around byte 100-200, then data starts
                f.seek(100)
                
                # Try reading as floating point numbers
                # Assume data starts after header (typically 200-500 bytes)
                # Try different header sizes
                for header_size in [100, 200, 300, 500]:
                    f.seek(header_size)
                    remaining = file_size - header_size
                    
                    # Try to read as float32 or float64
                    try:
                        num_samples = remaining // 4  # float32
                        data_bytes = f.read(remaining)
                        if len(data_bytes) >= 4:
                            # Try float32
                            values = np.frombuffer(data_bytes, dtype=np.float32)
                            if self._is_valid_signal(values):
                                # Estimate sampling rate (typically 50-200 Hz for respiratory signals)
                                duration = len(values) / 50  # Assume 50 Hz as default
                                return values, 50.0
                    except:
                        continue
                
                # Alternative: Try to read structured data
                # Some .gambl files might have timestamps and values
                f.seek(0)
                # Look for XML-like structure or structured binary
                content = f.read(min(5000, file_size))
                
                # Try to extract numbers from binary
                # This is a heuristic approach
                numeric_values = []
                for i in range(500, min(5000, file_size - 4), 4):
                    f.seek(i)
                    try:
                        val = struct.unpack('<f', f.read(4))[0]
                        if -1000 < val < 1000:  # Reasonable range for respiratory data
                            numeric_values.append(val)
                    except:
                        continue
                
                if len(numeric_values) > 100:
                    signal = np.array(numeric_values)
                    # Remove outliers
                    signal = signal[np.abs(signal - np.median(signal)) < 3 * np.std(signal)]
                    if len(signal) > 100:
                        return signal, 50.0  # Default sampling rate
        
        except Exception as e:
            print(f"Warning: Could not read .gambl file {file_path}: {e}")
        
        # Fallback: Try to use gambl_to_xml converter
        try:
            from gambl_to_xml import read_gambl_binary
            time_values, signal_values, sampling_rate = read_gambl_binary(file_path)
            if signal_values is not None and len(signal_values) > 0:
                return signal_values, sampling_rate
        except ImportError:
            pass
        except Exception as e:
            print(f"Warning: Could not use gambl_to_xml converter: {e}")
        
        # Final fallback: Return dummy data (for testing)
        print(f"Warning: Using dummy data for {file_path}. Please run convert_gambl_pipeline.py to convert .gambl files.")
        duration = 30  # seconds (typical reading duration)
        sampling_rate = 50  # Hz (typical for respiratory signals)
        dummy_signal = np.sin(2 * np.pi * 0.2 * np.linspace(0, duration, int(duration * sampling_rate)))
        return dummy_signal, sampling_rate
    
    def read_xml(self, xml_path: Path) -> Tuple[np.ndarray, float]:
        """
        Read respiratory signal from XML file (converted from .gambl)
        Returns: (signal_array, sampling_rate)
        """
        try:
            import xml.etree.ElementTree as ET
            
            tree = ET.parse(xml_path)
            root = tree.getroot()
            
            time_values = []
            signal_values = []
            
            for col in root.findall('.//DataColumn'):
                name_element = col.find('DataObjectName')
                if name_element is None or name_element.text is None:
                    continue
                
                column_name = name_element.text.strip()
                cells_element = col.find('ColumnCells')
                
                if cells_element is None or cells_element.text is None:
                    continue
                
                data_list = cells_element.text.strip().split('\n')
                
                if column_name == 'Time':
                    try:
                        time_values = [float(t) for t in data_list if t.strip()]
                    except ValueError:
                        pass
                
                elif column_name == 'Force':
                    try:
                        signal_values = [float(f) for f in data_list if f.strip()]
                    except ValueError:
                        pass
            
            if len(signal_values) > 0:
                signal_arr = np.array(signal_values, dtype=np.float32)
                
                # Calculate sampling rate
                if len(time_values) > 1 and len(time_values) == len(signal_values):
                    dt = np.mean(np.diff(time_values))
                    sampling_rate = 1.0 / dt if dt > 0 else 50.0
                else:
                    sampling_rate = 50.0
                
                return signal_arr, sampling_rate
        except Exception as e:
            print(f"Error reading XML {xml_path}: {e}")
        
        # Fallback
        return None, 50.0
    
    def _is_valid_signal(self, values: np.ndarray) -> bool:
        """Check if extracted values look like a valid respiratory signal"""
        if len(values) < 100:
            return False
        # Check for reasonable range and variation
        if np.std(values) < 0.01:
            return False
        if np.any(np.isnan(values)) or np.any(np.isinf(values)):
            return False
        return True
    
    def read_csv_export(self, file_path: Path) -> Tuple[np.ndarray, float]:
        """
        Read respiratory signal from CSV export (if .gambl was exported to CSV)
        CSV format: time, value or just value
        """
        import pandas as pd
        try:
            df = pd.read_csv(file_path)
            # Assume first column is time, second is signal (or just one column)
            if df.shape[1] >= 2:
                signal = df.iloc[:, 1].values
                time = df.iloc[:, 0].values
                sampling_rate = 1.0 / np.mean(np.diff(time)) if len(time) > 1 else 50.0
            else:
                signal = df.iloc[:, 0].values
                sampling_rate = 50.0  # Default
            
            return signal.astype(np.float32), sampling_rate
        except Exception as e:
            print(f"Error reading CSV: {e}")
            raise


class AudioLoader:
    """Load and preprocess audio files"""
    
    def __init__(self, target_sr: int = 22050):
        self.target_sr = target_sr
    
    def load_audio(self, file_path: Path) -> Tuple[np.ndarray, int]:
        """
        Load audio file (.wav or .m4a)
        Returns: (audio_array, sampling_rate)
        """
        try:
            # Try librosa first (handles both .wav and .m4a)
            audio, sr = librosa.load(str(file_path), sr=self.target_sr, mono=True)
            return audio, sr
        except Exception as e:
            print(f"Error loading audio with librosa: {e}, trying soundfile...")
            try:
                # Fallback to soundfile for .wav
                audio, sr = sf.read(str(file_path))
                if len(audio.shape) > 1:
                    audio = np.mean(audio, axis=1)  # Convert to mono
                if sr != self.target_sr:
                    audio = librosa.resample(audio, orig_sr=sr, target_sr=self.target_sr)
                return audio, self.target_sr
            except Exception as e2:
                print(f"Error loading audio: {e2}")
                raise


class DataProcessor:
    """Process and align audio and respiratory signals"""
    
    def __init__(self, audio_sr: int = 22050, resp_sr: int = 50):
        self.audio_sr = audio_sr
        self.resp_sr = resp_sr
    
    def extract_audio_features(self, audio: np.ndarray, hop_length: int = 512) -> np.ndarray:
        """
        Extract features from audio signal
        Returns: mel-spectrogram features
        """
        # Extract mel-spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=self.audio_sr,
            n_mels=80,
            hop_length=hop_length,
            n_fft=2048
        )
        
        # Convert to log scale
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        # Transpose to (time, frequency)
        return mel_spec_db.T.astype(np.float32)
    
    def resample_respiratory(self, resp_signal: np.ndarray, 
                           original_sr: float, 
                           target_length: int) -> np.ndarray:
        """
        Resample respiratory signal to match audio feature length
        """
        from scipy import signal as scipy_signal
        
        # Resample to match target length
        if len(resp_signal) != target_length:
            resp_signal = scipy_signal.resample(resp_signal, target_length)
        
        # Normalize
        resp_signal = (resp_signal - np.mean(resp_signal)) / (np.std(resp_signal) + 1e-8)
        
        return resp_signal.astype(np.float32)
    
    def align_signals(self, audio_features: np.ndarray, 
                     resp_signal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Align audio features and respiratory signal in time
        """
        # Resample respiratory to match audio feature length
        resp_aligned = self.resample_respiratory(resp_signal, self.resp_sr, len(audio_features))
        
        return audio_features, resp_aligned


class Dataset:
    """Dataset class for loading pairs of audio and respiratory signals"""
    
    def __init__(self, data_dir: Path, positions: List[str], 
                 passages: List[str], devices: List[str]):
        self.data_dir = data_dir
        self.positions = positions
        self.passages = passages
        self.devices = devices
        
        self.audio_loader = AudioLoader()
        self.resp_loader = GamblReader()
        self.processor = DataProcessor()
        
        # Find all valid data pairs
        self.data_pairs = self._find_data_pairs()
    
    def _find_data_pairs(self) -> List[Tuple[Path, Path]]:
        """Find all matching audio-respiratory pairs"""
        pairs = []
        
        # Get all patient folders (exclude system folders and special directories)
        exclude_folders = {
            'checkpoints', '__pycache__', '.git', '.vscode', 'myenv',
            'xml_exports', 'for_new_model_data', 'laksh2.0', 'laksh'
        }
        patient_folders = [f for f in self.data_dir.iterdir() 
                          if f.is_dir() and not f.name.startswith('.') 
                          and f.name not in exclude_folders]
        
        for patient_folder in patient_folders:
            for position in self.positions:
                for passage in self.passages:
                    # Find respiratory file (prefer CSV, fallback to .gambl)
                    resp_file = None
                    # Try CSV first
                    csv_pattern = patient_folder / f"*_{position}_{passage}.csv"
                    csv_matches = list(patient_folder.glob(f"*_{position}_{passage}.csv"))
                    if csv_matches:
                        resp_file = csv_matches[0]
                    else:
                        # Try .gambl
                        gambl_matches = list(patient_folder.glob(f"*_{position}_{passage}.gambl"))
                        if gambl_matches:
                            resp_file = gambl_matches[0]
                    
                    if resp_file is None:
                        continue
                    
                    # Find audio files for each device
                    for device in self.devices:
                        audio_file = None
                        # Try standard format: {name}_{passage}_{position}_{device}.wav/m4a
                        wav_matches = list(patient_folder.glob(f"*_{passage}_{position}_{device}.wav"))
                        if not wav_matches:
                            # Try alternative format: {name}_{position}_{device}_{passage}.wav
                            wav_matches = list(patient_folder.glob(f"*_{position}_{device}_{passage}.wav"))
                        if wav_matches:
                            audio_file = wav_matches[0]
                        else:
                            # Try .m4a with standard format
                            m4a_matches = list(patient_folder.glob(f"*_{passage}_{position}_{device}.m4a"))
                            if not m4a_matches:
                                # Try alternative format
                                m4a_matches = list(patient_folder.glob(f"*_{position}_{device}_{passage}.m4a"))
                            if m4a_matches:
                                audio_file = m4a_matches[0]
                        
                        if audio_file and resp_file:
                            pairs.append((audio_file, resp_file))
        
        return pairs
    
    def __len__(self) -> int:
        return len(self.data_pairs)
    
    def __getitem__(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        """Load and return a data pair"""
        audio_path, resp_path = self.data_pairs[idx]
        
        # Load audio
        audio, audio_sr = self.audio_loader.load_audio(audio_path)
        
        # Load respiratory signal
        if resp_path.suffix == '.csv':
            resp_signal, resp_sr = self.resp_loader.read_csv_export(resp_path)
        else:
            resp_signal, resp_sr = self.resp_loader.read_gambl(resp_path)
        
        # Extract audio features
        audio_features = self.processor.extract_audio_features(audio)
        
        # Align signals
        audio_features, resp_signal = self.processor.align_signals(
            audio_features, resp_signal
        )
        
        return audio_features, resp_signal

