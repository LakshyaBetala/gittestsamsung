"""
Neural network model for converting audio features to respiratory signals
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class AudioToRespiratoryModel(nn.Module):
    """
    Sequence-to-sequence model for converting audio features to respiratory signals
    Architecture:
    - Encoder: Bidirectional LSTM to process audio features
    - Decoder: LSTM to generate respiratory signal
    - Attention mechanism for better alignment
    """
    
    def __init__(self, 
                 input_dim: int = 80,  # Mel-spectrogram features
                 hidden_dim: int = 256,
                 num_layers: int = 2,
                 output_dim: int = 1,  # Respiratory signal (1D)
                 dropout: float = 0.3,
                 use_attention: bool = True):
        super(AudioToRespiratoryModel, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.output_dim = output_dim
        self.use_attention = use_attention
        
        # Encoder: Process audio features
        self.encoder = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Attention mechanism
        if use_attention:
            self.attention = nn.MultiheadAttention(
                embed_dim=hidden_dim * 2,  # Bidirectional
                num_heads=8,
                dropout=dropout,
                batch_first=True
            )
            self.attention_norm = nn.LayerNorm(hidden_dim * 2)
        
        # Projection layer to match decoder input
        encoder_output_dim = hidden_dim * 2  # Bidirectional
        self.encoder_proj = nn.Linear(encoder_output_dim, hidden_dim)
        
        # Decoder: Generate respiratory signal
        self.decoder = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim)
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize model weights"""
        for name, param in self.named_parameters():
            if 'weight' in name:
                if len(param.shape) >= 2:
                    nn.init.xavier_uniform_(param)
                else:
                    nn.init.uniform_(param, -0.1, 0.1)
            elif 'bias' in name:
                nn.init.constant_(param, 0)
    
    def forward(self, audio_features: torch.Tensor, 
                target_length: Optional[int] = None) -> torch.Tensor:
        """
        Forward pass
        Args:
            audio_features: (batch_size, seq_len, input_dim) audio mel-spectrogram
            target_length: Optional target sequence length for respiratory signal
        Returns:
            respiratory_signal: (batch_size, target_length, output_dim)
        """
        batch_size = audio_features.size(0)
        seq_len = audio_features.size(1)
        
        # Encode audio features
        encoder_output, (hidden, cell) = self.encoder(audio_features)
        # encoder_output: (batch_size, seq_len, hidden_dim * 2)
        
        # Apply attention if enabled
        if self.use_attention:
            attn_output, _ = self.attention(
                encoder_output, encoder_output, encoder_output
            )
            encoder_output = self.attention_norm(encoder_output + attn_output)
        
        # Project encoder output
        encoder_output = self.encoder_proj(encoder_output)
        # encoder_output: (batch_size, seq_len, hidden_dim)
        
        # Determine target length
        if target_length is None:
            target_length = seq_len  # Default to same length
        
        # Prepare decoder input
        # Use encoder output as context, repeat for decoder steps
        if target_length != seq_len:
            # Interpolate if lengths differ
            encoder_output = F.interpolate(
                encoder_output.transpose(1, 2),
                size=target_length,
                mode='linear',
                align_corners=False
            ).transpose(1, 2)
        
        # Decode to respiratory signal
        decoder_output, _ = self.decoder(encoder_output)
        
        # Project to output dimension
        respiratory_signal = self.output_proj(decoder_output)
        
        return respiratory_signal
    
    def predict(self, audio_features: torch.Tensor, 
               target_length: Optional[int] = None) -> torch.Tensor:
        """Make prediction (same as forward, but ensures no gradient)"""
        self.eval()
        with torch.no_grad():
            return self.forward(audio_features, target_length)


class SimpleAudioToRespModel(nn.Module):
    """
    Simpler model architecture for faster training/testing
    Uses 1D CNN + LSTM
    """
    
    def __init__(self, 
                 input_dim: int = 80,
                 hidden_dim: int = 128,
                 num_layers: int = 2,
                 output_dim: int = 1,
                 dropout: float = 0.3):
        super(SimpleAudioToRespModel, self).__init__()
        
        # 1D Convolutional layers for feature extraction
        self.conv_layers = nn.Sequential(
            nn.Conv1d(input_dim, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(dropout),
            nn.Conv1d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(32),
        )
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=32,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )
    
    def forward(self, audio_features: torch.Tensor, 
                target_length: Optional[int] = None) -> torch.Tensor:
        """
        Forward pass
        Args:
            audio_features: (batch_size, seq_len, input_dim)
            target_length: Optional target length (ignored for this model)
        Returns:
            respiratory_signal: (batch_size, seq_len, output_dim)
        """
        # Transpose for Conv1d: (batch, channels, seq_len)
        x = audio_features.transpose(1, 2)
        
        # Apply convolutions
        x = self.conv_layers(x)
        
        # Transpose back: (batch, seq_len, channels)
        x = x.transpose(1, 2)
        
        # Apply LSTM
        lstm_out, _ = self.lstm(x)
        
        # Project to output
        respiratory_signal = self.output_proj(lstm_out)
        
        return respiratory_signal

