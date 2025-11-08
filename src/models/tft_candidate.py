"""
Temporal Fusion Transformer (TFT) candidate model for trading predictions.
This is a simplified implementation focusing on key TFT concepts.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
import logging
from typing import Tuple, Dict, Optional, Any
import math

logger = logging.getLogger(__name__)


def safe_roc_auc_score(y_true, y_score):
    """Calculate ROC AUC score with protection against single-class test sets.
    
    Args:
        y_true: True binary labels
        y_score: Target scores (probabilities)
        
    Returns:
        AUC score or NaN if only one class is present
    """
    try:
        # Check if we have both classes
        unique_classes = np.unique(y_true)
        if len(unique_classes) < 2:
            logger.warning(f"Only one class present in y_true: {unique_classes}. Cannot calculate AUC.")
            return float('nan')
        
        return roc_auc_score(y_true, y_score)
    except ValueError as e:
        logger.warning(f"Error calculating AUC: {e}. Returning NaN.")
        return float('nan')


class MultiHeadAttention(nn.Module):
    """Memory-efficient multi-head attention mechanism with gradient checkpointing support."""
    
    def __init__(self, d_model: int, n_heads: int = 8, dropout: float = 0.1, 
                 max_seq_len: int = 1000, use_memory_efficient: bool = True):
        super(MultiHeadAttention, self).__init__()
        
        assert d_model % n_heads == 0, f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.max_seq_len = max_seq_len
        self.use_memory_efficient = use_memory_efficient
        
        # Linear layers
        self.w_q = nn.Linear(d_model, d_model, bias=False)  # Remove bias to save memory
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.d_k)
        
        # Memory management
        self._register_memory_hooks()
    
    def _register_memory_hooks(self):
        """Register hooks for memory monitoring."""
        def memory_hook(module, input, output):
            if torch.cuda.is_available():
                memory_used = torch.cuda.memory_allocated() / 1024**2  # MB
                if memory_used > 1000:  # More than 1GB
                    logger.warning(f"High GPU memory usage in {module.__class__.__name__}: {memory_used:.1f}MB")
        
        self.register_forward_hook(memory_hook)
    
    def _memory_efficient_attention(self, Q, K, V, mask=None):
        """Memory-efficient attention computation using chunking."""
        batch_size, n_heads, seq_len, d_k = Q.shape
        
        # If sequence is short enough, use standard attention
        if seq_len <= 512:
            return self._standard_attention(Q, K, V, mask)
        
        # Chunk-based attention for long sequences
        chunk_size = min(512, seq_len // 2)
        outputs = []
        
        for i in range(0, seq_len, chunk_size):
            end_i = min(i + chunk_size, seq_len)
            Q_chunk = Q[:, :, i:end_i, :]
            
            # Compute attention for this chunk
            scores = torch.matmul(Q_chunk, K.transpose(-2, -1)) / self.scale
            
            if mask is not None:
                mask_chunk = mask[:, :, i:end_i, :]
                scores = scores.masked_fill(mask_chunk == 0, -1e9)
            
            attention_weights = torch.softmax(scores, dim=-1)
            attention_weights = self.dropout(attention_weights)
            
            context_chunk = torch.matmul(attention_weights, V)
            outputs.append(context_chunk)
            
            # Clear intermediate tensors to free memory
            del scores, attention_weights, context_chunk
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        return torch.cat(outputs, dim=2)
    
    def _standard_attention(self, Q, K, V, mask=None):
        """Standard attention computation."""
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attention_weights = torch.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        context = torch.matmul(attention_weights, V)
        return context
    
    def forward(self, query, key, value, mask=None):
        """Forward pass with memory management."""
        try:
            batch_size, seq_len = query.size(0), query.size(1)
            
            # Check sequence length limits
            if seq_len > self.max_seq_len:
                logger.warning(f"Sequence length ({seq_len}) exceeds maximum ({self.max_seq_len}). "
                              f"Consider using a smaller sequence or increasing max_seq_len.")
                # Truncate to maximum length
                query = query[:, :self.max_seq_len, :]
                key = key[:, :self.max_seq_len, :]
                value = value[:, :self.max_seq_len, :]
                if mask is not None:
                    mask = mask[:, :, :self.max_seq_len, :self.max_seq_len]
                seq_len = self.max_seq_len
            
            # Linear transformations with memory monitoring
            Q = self.w_q(query).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
            K = self.w_k(key).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
            V = self.w_v(value).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
            
            # Memory-efficient attention computation
            if self.use_memory_efficient and seq_len > 256:
                context = self._memory_efficient_attention(Q, K, V, mask)
                attention_weights = None  # Don't return weights to save memory
            else:
                context = self._standard_attention(Q, K, V, mask)
                attention_weights = None  # Optionally compute if needed
            
            # Concatenate heads
            context = context.transpose(1, 2).contiguous().view(
                batch_size, seq_len, self.d_model
            )
            
            output = self.w_o(context)
            
            # Clear intermediate tensors
            del Q, K, V, context
            
            return output, attention_weights
            
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                logger.error(f"Out of memory in MultiHeadAttention. "
                           f"Batch size: {batch_size}, Seq len: {seq_len}, "
                           f"Model dim: {self.d_model}, Heads: {self.n_heads}")
                # Try to recover by reducing batch size or sequence length
                torch.cuda.empty_cache()
                raise MemoryError(f"Insufficient memory for attention computation. "
                                f"Try reducing batch_size or sequence_length. Original error: {e}")
            else:
                raise e


class PositionalEncoding(nn.Module):
    """Memory-efficient positional encoding for transformer."""
    
    def __init__(self, d_model: int, max_len: int = 1000, device: str = 'cpu'):
        super(PositionalEncoding, self).__init__()
        
        self.d_model = d_model
        self.max_len = max_len
        self.device = device
        
        # Create positional encoding on demand to save memory
        self._create_positional_encoding()
    
    def _create_positional_encoding(self):
        """Create positional encoding tensor with memory optimization."""
        try:
            # Use smaller max_len to reduce memory footprint
            effective_max_len = min(self.max_len, 1000)  # Cap at 1000 for memory efficiency
            
            pe = torch.zeros(effective_max_len, self.d_model, dtype=torch.float32)
            position = torch.arange(0, effective_max_len, dtype=torch.float32).unsqueeze(1)
            
            # Compute div_term more efficiently
            div_term = torch.exp(torch.arange(0, self.d_model, 2, dtype=torch.float32) * 
                               (-math.log(10000.0) / self.d_model))
            
            pe[:, 0::2] = torch.sin(position * div_term)
            if self.d_model % 2 == 1:
                # Handle odd d_model
                pe[:, 1::2] = torch.cos(position * div_term[:-1])
            else:
                pe[:, 1::2] = torch.cos(position * div_term)
            
            # Store as buffer with proper device placement
            pe = pe.unsqueeze(0).transpose(0, 1)  # Shape: (seq_len, 1, d_model)
            self.register_buffer('pe', pe, persistent=False)  # Don't save in state_dict
            
            logger.debug(f"Created positional encoding: {pe.shape}, device: {pe.device}")
            
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                logger.error(f"Out of memory creating positional encoding. "
                           f"max_len: {self.max_len}, d_model: {self.d_model}")
                # Fallback to smaller encoding
                self.max_len = min(self.max_len // 2, 500)
                logger.warning(f"Reducing max_len to {self.max_len} and retrying")
                self._create_positional_encoding()
            else:
                raise e
    
    def forward(self, x):
        """Forward pass with dynamic positional encoding."""
        seq_len = x.size(1)  # Assuming batch_first=True: (batch, seq, features)
        
        # Check if we need to extend the positional encoding
        if seq_len > self.pe.size(0):
            logger.warning(f"Sequence length ({seq_len}) exceeds positional encoding length ({self.pe.size(0)}). "
                          f"Extending encoding or truncating sequence.")
            
            if seq_len > self.max_len:
                # Truncate sequence if it's too long
                logger.warning(f"Truncating sequence from {seq_len} to {self.max_len}")
                x = x[:, :self.max_len, :]
                seq_len = self.max_len
            else:
                # Extend positional encoding
                self.max_len = seq_len
                self._create_positional_encoding()
        
        # Apply positional encoding
        try:
            # Ensure device compatibility
            if x.device != self.pe.device:
                self.pe = self.pe.to(x.device)
            
            pos_encoding = self.pe[:seq_len, :, :].transpose(0, 1)  # (1, seq_len, d_model)
            return x + pos_encoding
            
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                logger.error(f"Out of memory in positional encoding forward pass. "
                           f"Input shape: {x.shape}, PE shape: {self.pe.shape}")
                torch.cuda.empty_cache()
                raise MemoryError(f"Insufficient memory for positional encoding. "
                                f"Try reducing sequence length. Original error: {e}")
            else:
                raise e
    
    def to(self, device):
        """Override to method for proper device management."""
        self.device = device
        result = super().to(device)
        # Recreate positional encoding on new device
        if hasattr(self, 'pe'):
            self._create_positional_encoding()
        return result


class GatedResidualNetwork(nn.Module):
    """Gated Residual Network (GRN) component."""
    
    def __init__(self, input_size: int, hidden_size: int, dropout: float = 0.1):
        super(GatedResidualNetwork, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.gate = nn.Linear(hidden_size, hidden_size)
        
        if input_size != hidden_size:
            self.skip_connection = nn.Linear(input_size, hidden_size)
        else:
            self.skip_connection = None
    
    def forward(self, x):
        # Primary path
        a = self.linear1(x)
        a = torch.relu(a)
        a = self.linear2(a)
        a = self.dropout(a)
        
        # Gating
        g = torch.sigmoid(self.gate(a))
        
        # Skip connection
        if self.skip_connection is not None:
            x = self.skip_connection(x)
        
        return g * a + (1 - g) * x


class VariableSelectionNetwork(nn.Module):
    """Variable Selection Network for feature selection."""
    
    def __init__(self, input_size: int, hidden_size: int, dropout: float = 0.1):
        super(VariableSelectionNetwork, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        
        # Feature selection weights
        self.feature_weights = nn.Linear(input_size, input_size)
        
        # GRN for each feature
        self.grns = nn.ModuleList([
            GatedResidualNetwork(1, hidden_size, dropout) 
            for _ in range(input_size)
        ])
        
        self.softmax = nn.Softmax(dim=-1)
    
    def forward(self, x):
        # x shape: (batch_size, seq_len, input_size)
        batch_size, seq_len, input_size = x.shape
        
        # Calculate feature weights
        weights = self.softmax(self.feature_weights(x.mean(dim=1)))  # (batch_size, input_size)
        
        # Apply GRN to each feature
        processed_features = []
        for i in range(input_size):
            feature = x[:, :, i:i+1]  # (batch_size, seq_len, 1)
            processed = self.grns[i](feature)  # (batch_size, seq_len, hidden_size)
            processed_features.append(processed)
        
        # Stack and weight features
        processed_features = torch.stack(processed_features, dim=-1)  # (batch_size, seq_len, hidden_size, input_size)
        weights = weights.unsqueeze(1).unsqueeze(2)  # (batch_size, 1, 1, input_size)
        
        # Weighted sum
        output = (processed_features * weights).sum(dim=-1)  # (batch_size, seq_len, hidden_size)
        
        return output, weights.squeeze()


class SimplifiedTFT(nn.Module):
    """Memory-efficient Simplified Temporal Fusion Transformer for trading predictions."""
    
    def __init__(self, 
                 input_size: int,
                 hidden_size: int = 64,
                 n_heads: int = 4,
                 n_layers: int = 2,
                 dropout: float = 0.1,
                 max_seq_len: int = 500,
                 use_gradient_checkpointing: bool = False,
                 device: str = 'cpu'):
        """Initialize Memory-Efficient Simplified TFT.
        
        Args:
            input_size: Number of input features
            hidden_size: Hidden layer size
            n_heads: Number of attention heads
            n_layers: Number of transformer layers
            dropout: Dropout rate
            max_seq_len: Maximum sequence length for memory management
            use_gradient_checkpointing: Whether to use gradient checkpointing
            device: Device to place the model on ('cpu', 'cuda', 'auto')
        """
        super(SimplifiedTFT, self).__init__()
        
        # Validate parameters for memory efficiency
        if hidden_size % n_heads != 0:
            raise ValueError(f"hidden_size ({hidden_size}) must be divisible by n_heads ({n_heads})")
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.max_seq_len = max_seq_len
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.device = self._determine_device(device)
        
        # Memory monitoring
        self.memory_stats = {
            'peak_memory': 0,
            'current_memory': 0,
            'oom_count': 0
        }
        
        # Variable selection with memory optimization
        self.variable_selection = VariableSelectionNetwork(input_size, hidden_size, dropout)
        
        # Memory-efficient positional encoding
        self.pos_encoding = PositionalEncoding(hidden_size, max_len=max_seq_len, device=self.device)
        
        # Transformer layers with memory optimization
        self.transformer_layers = nn.ModuleList([
            self._create_memory_efficient_layer(hidden_size, n_heads, dropout)
            for _ in range(n_layers)
        ])
        
        # Output layers
        self.output_grn = GatedResidualNetwork(hidden_size, hidden_size, dropout)
        self.output_linear = nn.Linear(hidden_size, 1)
        self.sigmoid = nn.Sigmoid()
        
        # Initialize weights and move to device
        self._init_weights()
        self.to(self.device)
        
        # Register memory hooks
        self._register_memory_hooks()
    
    def _determine_device(self, device: str) -> str:
        """Determine the best device for the model."""
        if device == 'auto':
            if torch.cuda.is_available():
                # Check GPU memory
                gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3  # GB
                if gpu_memory >= 4.0:  # At least 4GB GPU memory
                    return 'cuda'
                else:
                    logger.warning(f"GPU has only {gpu_memory:.1f}GB memory, using CPU")
                    return 'cpu'
            else:
                return 'cpu'
        return device
    
    def _create_memory_efficient_layer(self, hidden_size: int, n_heads: int, dropout: float):
        """Create a memory-efficient transformer layer."""
        return nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=n_heads,
            dim_feedforward=hidden_size * 2,  # Reduced from 4x to 2x for memory efficiency
            dropout=dropout,
            batch_first=True,
            norm_first=True  # Pre-norm for better gradient flow and memory efficiency
        )
    
    def _register_memory_hooks(self):
        """Register hooks for memory monitoring."""
        def memory_hook(module, input, output):
            if torch.cuda.is_available() and next(self.parameters()).is_cuda:
                current_memory = torch.cuda.memory_allocated() / 1024**2  # MB
                self.memory_stats['current_memory'] = current_memory
                self.memory_stats['peak_memory'] = max(self.memory_stats['peak_memory'], current_memory)
                
                if current_memory > 2000:  # More than 2GB
                    logger.warning(f"High GPU memory usage: {current_memory:.1f}MB")
        
        self.register_forward_hook(memory_hook)
    
    def _init_weights(self):
        """Initialize model weights with memory-efficient initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                # Use smaller initialization to reduce initial memory footprint
                nn.init.xavier_uniform_(module.weight, gain=0.5)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
    
    def _validate_input(self, x):
        """Validate input tensor for memory safety."""
        batch_size, seq_len, features = x.shape
        
        # Check sequence length
        if seq_len > self.max_seq_len:
            logger.warning(f"Input sequence length ({seq_len}) exceeds maximum ({self.max_seq_len}). "
                          f"Truncating to {self.max_seq_len}.")
            x = x[:, :self.max_seq_len, :]
            seq_len = self.max_seq_len
        
        # Check batch size for memory constraints
        estimated_memory = batch_size * seq_len * self.hidden_size * 4 / 1024**2  # Rough estimate in MB
        if estimated_memory > 1000:  # More than 1GB
            logger.warning(f"Large memory requirement estimated: {estimated_memory:.1f}MB. "
                          f"Consider reducing batch_size or sequence_length.")
        
        # Check feature count
        if features != self.input_size:
            raise ValueError(f"Input features ({features}) don't match model input_size ({self.input_size})")
        
        return x
    
    def forward(self, x):
        """Memory-efficient forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, sequence_length, input_size)
            
        Returns:
            Output probabilities and feature weights
        """
        try:
            # Validate and preprocess input
            x = self._validate_input(x)
            batch_size, seq_len, _ = x.shape
            
            # Variable selection with memory management
            x, feature_weights = self.variable_selection(x)
            
            # Positional encoding
            x = self.pos_encoding(x)
            
            # Transformer layers with optional gradient checkpointing
            if self.use_gradient_checkpointing and self.training:
                # Use gradient checkpointing to trade compute for memory
                for layer in self.transformer_layers:
                    x = torch.utils.checkpoint.checkpoint(layer, x)
            else:
                for layer in self.transformer_layers:
                    x = layer(x)
                    
                    # Clear intermediate activations if not needed for gradients
                    if not self.training:
                        torch.cuda.empty_cache()
            
            # Use last timestep for prediction (or mean pooling for stability)
            if seq_len > 1:
                # Use attention-weighted pooling instead of just last timestep
                attention_weights = torch.softmax(torch.mean(x, dim=-1), dim=1)  # (batch_size, seq_len)
                x = torch.sum(x * attention_weights.unsqueeze(-1), dim=1)  # (batch_size, hidden_size)
            else:
                x = x.squeeze(1)  # (batch_size, hidden_size)
            
            # Output layers
            x = self.output_grn(x)
            x = self.output_linear(x)
            output = self.sigmoid(x).squeeze()
            
            return output, feature_weights
            
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                self.memory_stats['oom_count'] += 1
                logger.error(f"Out of memory in TFT forward pass (OOM #{self.memory_stats['oom_count']}). "
                           f"Input shape: {x.shape if 'x' in locals() else 'unknown'}")
                
                # Clear cache and provide helpful error message
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                
                raise MemoryError(f"Insufficient memory for TFT forward pass. "
                                f"Try reducing batch_size, sequence_length, or hidden_size. "
                                f"Current settings: batch_size={batch_size if 'batch_size' in locals() else 'unknown'}, "
                                f"seq_len={seq_len if 'seq_len' in locals() else 'unknown'}, "
                                f"hidden_size={self.hidden_size}. Original error: {e}")
            else:
                raise e
    
    def get_memory_stats(self):
        """Get current memory statistics."""
        stats = self.memory_stats.copy()
        if torch.cuda.is_available() and next(self.parameters()).is_cuda:
            stats['current_gpu_memory'] = torch.cuda.memory_allocated() / 1024**2
            stats['max_gpu_memory'] = torch.cuda.max_memory_allocated() / 1024**2
            stats['gpu_memory_cached'] = torch.cuda.memory_cached() / 1024**2
        return stats
    
    def optimize_for_inference(self):
        """Optimize model for inference to reduce memory usage."""
        self.eval()
        
        # Disable gradient computation
        for param in self.parameters():
            param.requires_grad = False
        
        # Use half precision if on GPU
        if next(self.parameters()).is_cuda:
            self.half()
        
        logger.info("Model optimized for inference (gradients disabled, half precision if GPU)")
    
    def reset_memory_stats(self):
        """Reset memory statistics."""
        self.memory_stats = {
            'peak_memory': 0,
            'current_memory': 0,
            'oom_count': 0
        }
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()


class TFTTrainerWrapper:
    """Memory-efficient wrapper class for training and using TFT model."""
    
    def __init__(self, 
                 input_size: int,
                 hidden_size: int = 64,
                 n_heads: int = 4,
                 n_layers: int = 2,
                 dropout: float = 0.1,
                 learning_rate: float = 0.001,
                 device: Optional[str] = None,
                 max_seq_len: int = 500,
                 use_gradient_checkpointing: bool = False,
                 mixed_precision: bool = False):
        """Initialize memory-efficient TFT trainer.
        
        Args:
            input_size: Number of input features
            hidden_size: Hidden layer size
            n_heads: Number of attention heads
            n_layers: Number of transformer layers
            dropout: Dropout rate
            learning_rate: Learning rate
            device: Device to use ('cpu', 'cuda', or 'auto')
            max_seq_len: Maximum sequence length for memory management
            use_gradient_checkpointing: Whether to use gradient checkpointing
            mixed_precision: Whether to use mixed precision training
        """
        # Device management with memory considerations
        self.device = self._setup_device(device)
        self.mixed_precision = mixed_precision and self.device.startswith('cuda')
        self.use_gradient_checkpointing = use_gradient_checkpointing
        
        # Memory management settings
        self.max_batch_size = self._calculate_max_batch_size(input_size, hidden_size, max_seq_len)
        self.adaptive_batch_size = True
        
        # Initialize model with memory optimizations
        self.model = SimplifiedTFT(
            input_size=input_size,
            hidden_size=hidden_size,
            n_heads=n_heads,
            n_layers=n_layers,
            dropout=dropout,
            max_seq_len=max_seq_len,
            use_gradient_checkpointing=use_gradient_checkpointing,
            device=self.device
        )
        
        # Initialize optimizer with memory-efficient settings
        self.optimizer = optim.AdamW(  # AdamW is more memory efficient than Adam
            self.model.parameters(), 
            lr=learning_rate,
            weight_decay=0.01,
            eps=1e-6  # Smaller epsilon for better numerical stability
        )
        
        # Loss function
        self.criterion = nn.BCELoss()
        
        # Mixed precision scaler
        if self.mixed_precision:
            self.scaler = torch.cuda.amp.GradScaler()
            logger.info("Mixed precision training enabled")
        
        # Training state
        self.is_fitted = False
        self.training_history = {
            'train_loss': [], 
            'val_loss': [], 
            'val_auc': [],
            'memory_usage': [],
            'batch_sizes': []
        }
        
        # Memory monitoring
        self.memory_monitor = {
            'peak_memory': 0,
            'oom_recoveries': 0,
            'batch_size_reductions': 0
        }
        
        # Log initialization info
        param_count = sum(p.numel() for p in self.model.parameters())
        param_size_mb = param_count * 4 / 1024**2  # Assuming float32
        
        logger.info(f"Initialized memory-efficient TFT model on {self.device}")
        logger.info(f"Model parameters: {param_count:,} ({param_size_mb:.1f}MB)")
        logger.info(f"Max batch size: {self.max_batch_size}")
        logger.info(f"Gradient checkpointing: {use_gradient_checkpointing}")
        logger.info(f"Mixed precision: {self.mixed_precision}")
    
    def _setup_device(self, device: Optional[str]) -> str:
        """Setup device with memory considerations."""
        if device == 'auto' or device is None:
            if torch.cuda.is_available():
                # Check GPU memory
                gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
                if gpu_memory_gb >= 2.0:  # At least 2GB for TFT
                    device = 'cuda'
                    logger.info(f"Using GPU with {gpu_memory_gb:.1f}GB memory")
                else:
                    device = 'cpu'
                    logger.warning(f"GPU has only {gpu_memory_gb:.1f}GB memory, using CPU")
            else:
                device = 'cpu'
                logger.info("CUDA not available, using CPU")
        
        return device
    
    def _calculate_max_batch_size(self, input_size: int, hidden_size: int, max_seq_len: int) -> int:
        """Calculate maximum safe batch size based on available memory."""
        if self.device == 'cpu':
            return 64  # Conservative for CPU
        
        try:
            # Estimate memory requirements
            gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
            
            # Rough estimation: each sample needs ~4 * seq_len * hidden_size * 8 bytes
            # (factor of 8 accounts for forward + backward pass + optimizer states)
            bytes_per_sample = max_seq_len * hidden_size * 4 * 8
            available_memory = gpu_memory_gb * 1024**3 * 0.7  # Use 70% of GPU memory
            
            max_batch_size = int(available_memory / bytes_per_sample)
            max_batch_size = max(1, min(max_batch_size, 128))  # Clamp between 1 and 128
            
            logger.debug(f"Estimated max batch size: {max_batch_size} "
                        f"(GPU: {gpu_memory_gb:.1f}GB, bytes/sample: {bytes_per_sample:,})")
            
            return max_batch_size
            
        except Exception as e:
            logger.warning(f"Error calculating max batch size: {e}, using default 32")
            return 32
    
    def _adaptive_batch_size_training(self, train_loader, start_batch_size: int):
        """Adaptively reduce batch size if OOM occurs."""
        current_batch_size = min(start_batch_size, self.max_batch_size)
        
        while current_batch_size >= 1:
            try:
                # Test with a small batch first
                test_batch = next(iter(train_loader))
                if len(test_batch[0]) > current_batch_size:
                    test_batch = (test_batch[0][:current_batch_size], test_batch[1][:current_batch_size])
                
                # Try forward pass
                with torch.cuda.amp.autocast(enabled=self.mixed_precision):
                    outputs, _ = self.model(test_batch[0])
                    loss = self.criterion(outputs, test_batch[1])
                
                # If successful, use this batch size
                logger.info(f"Using batch size: {current_batch_size}")
                return current_batch_size
                
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    current_batch_size //= 2
                    self.memory_monitor['batch_size_reductions'] += 1
                    logger.warning(f"OOM detected, reducing batch size to {current_batch_size}")
                    
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                else:
                    raise e
        
        raise RuntimeError("Cannot find a suitable batch size, even batch_size=1 causes OOM")
    
    def _monitor_memory_usage(self):
        """Monitor and log memory usage."""
        if torch.cuda.is_available() and self.device.startswith('cuda'):
            current_memory = torch.cuda.memory_allocated() / 1024**2  # MB
            peak_memory = torch.cuda.max_memory_allocated() / 1024**2  # MB
            
            self.memory_monitor['peak_memory'] = max(self.memory_monitor['peak_memory'], peak_memory)
            self.training_history['memory_usage'].append(current_memory)
            
            if current_memory > 1500:  # More than 1.5GB
                logger.warning(f"High memory usage: {current_memory:.1f}MB (peak: {peak_memory:.1f}MB)")
            
            return current_memory
        return 0
    
    def train(self, 
              X_train: np.ndarray, 
              y_train: np.ndarray,
              X_val: Optional[np.ndarray] = None,
              y_val: Optional[np.ndarray] = None,
              epochs: int = 100,
              batch_size: int = 32,
              early_stopping_patience: int = 10,
              gradient_clip_val: float = 1.0) -> Dict[str, Any]:
        """Train the TFT model with memory management."""
        logger.info(f"Training memory-efficient TFT with {len(X_train)} samples for {epochs} epochs")
        
        try:
            # Validate input dimensions
            if len(X_train.shape) != 3:
                raise ValueError(f"X_train must be 3D (batch, seq, features), got shape {X_train.shape}")
            
            # Determine optimal batch size
            if self.adaptive_batch_size:
                effective_batch_size = min(batch_size, self.max_batch_size)
            else:
                effective_batch_size = batch_size
            
            # Convert to tensors with memory management
            logger.info("Converting data to tensors...")
            
            # Use pinned memory for faster GPU transfer
            pin_memory = self.device.startswith('cuda')
            
            train_dataset = TensorDataset(
                torch.FloatTensor(X_train),
                torch.FloatTensor(y_train)
            )
            
            train_loader = DataLoader(
                train_dataset, 
                batch_size=effective_batch_size, 
                shuffle=True,
                pin_memory=pin_memory,
                num_workers=0,  # Avoid multiprocessing issues with CUDA
                drop_last=True  # Ensure consistent batch sizes
            )
            
            # Adaptive batch size adjustment
            if self.adaptive_batch_size:
                try:
                    effective_batch_size = self._adaptive_batch_size_training(train_loader, effective_batch_size)
                    # Recreate data loader with adjusted batch size
                    train_loader = DataLoader(
                        train_dataset, 
                        batch_size=effective_batch_size, 
                        shuffle=True,
                        pin_memory=pin_memory,
                        num_workers=0,
                        drop_last=True
                    )
                except RuntimeError as e:
                    logger.error(f"Failed to determine suitable batch size: {e}")
                    raise MemoryError("Cannot find suitable batch size for training")
            
            # Validation data setup
            val_loader = None
            if X_val is not None and y_val is not None:
                val_dataset = TensorDataset(
                    torch.FloatTensor(X_val),
                    torch.FloatTensor(y_val)
                )
                val_loader = DataLoader(
                    val_dataset, 
                    batch_size=effective_batch_size, 
                    shuffle=False,
                    pin_memory=pin_memory,
                    num_workers=0
                )
            
            # Training loop with memory management
            best_val_loss = float('inf')
            patience_counter = 0
            
            logger.info(f"Starting training with batch size {effective_batch_size}")
            
            for epoch in range(epochs):
                # Training phase
                self.model.train()
                train_loss = 0.0
                batch_count = 0
                
                try:
                    for batch_idx, (batch_X, batch_y) in enumerate(train_loader):
                        # Move to device
                        batch_X = batch_X.to(self.device, non_blocking=True)
                        batch_y = batch_y.to(self.device, non_blocking=True)
                        
                        # Zero gradients
                        self.optimizer.zero_grad()
                        
                        # Forward pass with mixed precision
                        try:
                            with torch.cuda.amp.autocast(enabled=self.mixed_precision):
                                outputs, _ = self.model(batch_X)
                                loss = self.criterion(outputs, batch_y)
                            
                            # Backward pass
                            if self.mixed_precision:
                                self.scaler.scale(loss).backward()
                                
                                # Gradient clipping
                                if gradient_clip_val > 0:
                                    self.scaler.unscale_(self.optimizer)
                                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), gradient_clip_val)
                                
                                self.scaler.step(self.optimizer)
                                self.scaler.update()
                            else:
                                loss.backward()
                                
                                # Gradient clipping
                                if gradient_clip_val > 0:
                                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), gradient_clip_val)
                                
                                self.optimizer.step()
                            
                            train_loss += loss.item()
                            batch_count += 1
                            
                            # Memory cleanup
                            del batch_X, batch_y, outputs, loss
                            
                            # Periodic memory cleanup
                            if batch_idx % 10 == 0 and torch.cuda.is_available():
                                torch.cuda.empty_cache()
                        
                        except RuntimeError as e:
                            if "out of memory" in str(e).lower():
                                logger.error(f"OOM during training at epoch {epoch}, batch {batch_idx}")
                                self.memory_monitor['oom_recoveries'] += 1
                                
                                # Clear cache and skip this batch
                                if torch.cuda.is_available():
                                    torch.cuda.empty_cache()
                                
                                # If too many OOM errors, reduce batch size
                                if self.memory_monitor['oom_recoveries'] > 5:
                                    raise MemoryError("Too many OOM errors during training")
                                
                                continue
                            else:
                                raise e
                    
                    # Calculate average training loss
                    if batch_count > 0:
                        train_loss /= batch_count
                        self.training_history['train_loss'].append(train_loss)
                        self.training_history['batch_sizes'].append(effective_batch_size)
                    
                    # Monitor memory usage
                    current_memory = self._monitor_memory_usage()
                    
                    # Validation phase
                    val_loss = None
                    val_auc = None
                    
                    if val_loader is not None:
                        val_loss, val_auc = self._validate_model(val_loader)
                        self.training_history['val_loss'].append(val_loss)
                        self.training_history['val_auc'].append(val_auc)
                        
                        # Early stopping check
                        if val_loss < best_val_loss:
                            best_val_loss = val_loss
                            patience_counter = 0
                        else:
                            patience_counter += 1
                    
                    # Logging
                    if epoch % 10 == 0 or epoch == epochs - 1:
                        log_msg = f"Epoch {epoch+1}/{epochs}: train_loss={train_loss:.4f}"
                        if val_loss is not None:
                            log_msg += f", val_loss={val_loss:.4f}"
                        if val_auc is not None:
                            log_msg += f", val_auc={val_auc:.4f}"
                        if current_memory > 0:
                            log_msg += f", memory={current_memory:.0f}MB"
                        logger.info(log_msg)
                    
                    # Early stopping
                    if patience_counter >= early_stopping_patience:
                        logger.info(f"Early stopping at epoch {epoch+1}")
                        break
                
                except Exception as e:
                    logger.error(f"Error in epoch {epoch}: {e}")
                    if "out of memory" in str(e).lower():
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        raise MemoryError(f"Training failed due to memory issues: {e}")
                    else:
                        raise e
            
            self.is_fitted = True
            
            # Final memory cleanup
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # Return training results
            results = {
                'final_train_loss': self.training_history['train_loss'][-1] if self.training_history['train_loss'] else None,
                'final_val_loss': self.training_history['val_loss'][-1] if self.training_history['val_loss'] else None,
                'final_val_auc': self.training_history['val_auc'][-1] if self.training_history['val_auc'] else None,
                'epochs_trained': len(self.training_history['train_loss']),
                'effective_batch_size': effective_batch_size,
                'memory_stats': self.memory_monitor.copy(),
                'peak_memory_mb': self.memory_monitor['peak_memory']
            }
            
            logger.info(f"Training completed. Final results: {results}")
            return results
            
        except Exception as e:
            logger.error(f"Training failed: {e}")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            raise e
    
    def _validate_model(self, val_loader) -> Tuple[float, float]:
        """Validate model with memory management."""
        self.model.eval()
        val_loss = 0.0
        all_predictions = []
        all_targets = []
        
        try:
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    batch_X = batch_X.to(self.device, non_blocking=True)
                    batch_y = batch_y.to(self.device, non_blocking=True)
                    
                    with torch.cuda.amp.autocast(enabled=self.mixed_precision):
                        outputs, _ = self.model(batch_X)
                        loss = self.criterion(outputs, batch_y)
                    
                    val_loss += loss.item()
                    
                    # Collect predictions for AUC calculation
                    all_predictions.extend(outputs.cpu().numpy())
                    all_targets.extend(batch_y.cpu().numpy())
                    
                    # Memory cleanup
                    del batch_X, batch_y, outputs, loss
            
            val_loss /= len(val_loader)
            
            # Calculate AUC
            val_auc = safe_roc_auc_score(all_targets, all_predictions)
            if np.isnan(val_auc):
                val_auc = 0.5  # Default AUC for single-class scenarios
            
            return val_loss, val_auc
            
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                logger.error("OOM during validation")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                return float('inf'), 0.0
            else:
                raise e
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        if not self.is_fitted:
            raise ValueError("Model must be trained before making predictions")
        
        self.model.eval()
        X_tensor = torch.FloatTensor(X).to(self.device)
        
        with torch.no_grad():
            outputs, _ = self.model(X_tensor)
            probabilities = outputs.cpu().numpy()
        
        return probabilities
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        probabilities = self.predict_proba(X)
        return (probabilities > 0.5).astype(int)
    
    def get_feature_importance(self, X: np.ndarray) -> np.ndarray:
        """Get feature importance from variable selection network."""
        if not self.is_fitted:
            raise ValueError("Model must be trained before getting feature importance")
        
        self.model.eval()
        X_tensor = torch.FloatTensor(X).to(self.device)
        
        with torch.no_grad():
            _, feature_weights = self.model(X_tensor)
            importance = feature_weights.mean(dim=0).cpu().numpy()
        
        return importance
    
    def save_model(self, filepath: str):
        """Save model to file."""
        if not self.is_fitted:
            raise ValueError("Model must be trained before saving")
        
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'model_config': {
                'input_size': self.model.input_size,
                'hidden_size': self.model.hidden_size,
            },
            'training_history': self.training_history,
            'is_fitted': self.is_fitted
        }, filepath)
        
        logger.info(f"Model saved to {filepath}")
    
    @classmethod
    def from_checkpoint(cls, filepath: str, device: Optional[str] = None):
        """Load model from checkpoint file (recommended method).
        
        Args:
            filepath: Path to checkpoint file
            device: Device to load model on (None for auto-detect)
            
        Returns:
            TFTTrainerWrapper instance with loaded model
        """
        # Determine device
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # Load checkpoint to get config
        checkpoint = torch.load(filepath, map_location=device)
        
        if 'model_config' not in checkpoint:
            raise ValueError(f"Checkpoint {filepath} does not contain model_config. "
                           "Cannot determine model architecture.")
        
        config = checkpoint['model_config']
        logger.info(f"Loading model from checkpoint with config: {config}")
        
        # Create new instance with correct architecture (with defaults for missing keys)
        instance = cls(
            input_size=config['input_size'],
            hidden_size=config.get('hidden_size', 64),
            n_heads=config.get('n_heads', 4),
            n_layers=config.get('n_layers', 2),
            max_seq_len=config.get('max_seq_len', 500),
            device=device
        )
        
        # Load state dicts
        instance.model.load_state_dict(checkpoint['model_state_dict'])
        
        # Load optimizer state if available (optional for inference)
        if 'optimizer_state_dict' in checkpoint:
            try:
                instance.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            except Exception as e:
                logger.warning(f"Could not load optimizer state: {e}. Continuing with fresh optimizer.")
        else:
            logger.info("No optimizer state found in checkpoint (OK for inference)")
        
        # Load training history and memory stats
        instance.training_history = checkpoint.get('training_history', instance.training_history)
        instance.memory_monitor = checkpoint.get('memory_monitor', instance.memory_monitor)
        
        instance.is_fitted = True
        logger.info(f"✓ Model loaded successfully with input_size={instance.model.input_size}")
        
        return instance
    
    def load_model(self, filepath: str):
        """Load model from file."""
        checkpoint = torch.load(filepath, map_location=self.device)
        
        # Check if model config is saved and reinitialize if needed
        if 'model_config' in checkpoint:
            config = checkpoint['model_config']
            logger.info(f"Loading model with config: {config}")
            
            # Reinitialize model with correct architecture (with defaults for missing keys)
            self.model = SimplifiedTFT(
                input_size=config['input_size'],
                hidden_size=config.get('hidden_size', 64),
                n_heads=config.get('n_heads', 4),
                n_layers=config.get('n_layers', 2),
                max_seq_len=config.get('max_seq_len', 500),
                device=self.device
            )
            
            # Reinitialize optimizer with new model parameters
            self.optimizer = optim.AdamW(
                self.model.parameters(), 
                lr=0.001,
                weight_decay=0.01,
                eps=1e-6
            )
        else:
            logger.warning("No model_config found in checkpoint. "
                         "Model architecture must match the saved model.")
        
        # Load model state
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        # Load optimizer state if available
        if 'optimizer_state_dict' in checkpoint:
            try:
                self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            except Exception as e:
                logger.warning(f"Could not load optimizer state: {e}. Continuing with fresh optimizer.")
        
        # Load training history
        self.training_history = checkpoint.get('training_history', self.training_history)
        self.is_fitted = checkpoint.get('is_fitted', True)
        
        logger.info(f"Model loaded from {filepath} with input_size={self.model.input_size}")


# Example usage
if __name__ == "__main__":
    import os
    
    # Skip examples in CI environments to avoid output and training
    if os.getenv('CI') or os.getenv('GITHUB_ACTIONS') or os.getenv('PYTEST_CURRENT_TEST'):
        print("Skipping TFT model example in CI environment")
        exit(0)
    
    # Generate sample sequence data
    np.random.seed(42)
    n_samples = 1000
    sequence_length = 60
    n_features = 20
    
    X = np.random.randn(n_samples, sequence_length, n_features)
    y = np.random.randint(0, 2, n_samples)
    
    # Split data
    split_idx = int(0.8 * len(X))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    # Initialize and train model
    model = TFTTrainerWrapper(input_size=n_features, hidden_size=32, n_heads=4)
    
    # Train model
    metrics = model.train(X_train, y_train, X_test, y_test, epochs=20, batch_size=16)
    print(f"Training metrics: {metrics}")
    
    # Make predictions
    predictions = model.predict_proba(X_test)
    print(f"Sample predictions: {predictions[:10]}")


# Example usage (SAFE - uses synthetic data if real data not available)
if __name__ == "__main__":
    import os
    
    # Skip examples in CI environments to avoid output and training
    if os.getenv('CI') or os.getenv('GITHUB_ACTIONS') or os.getenv('PYTEST_CURRENT_TEST'):
        print("Skipping TFT model example in CI environment")
        exit(0)
    
    # Generate sample sequence data
    np.random.seed(42)
    n_samples = 1000
    sequence_length = 60
    n_features = 20
    
    X = np.random.randn(n_samples, sequence_length, n_features)
    y = np.random.randint(0, 2, n_samples)
    
    # Split data
    split_idx = int(0.8 * len(X))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    print("TFT Model Example with Memory Management")
    print("="*50)
    
    try:
        # Initialize and train model with memory management
        model = TFTTrainerWrapper(
            input_size=n_features, 
            hidden_size=32, 
            n_heads=4,
            device='auto',  # Automatically choose best device
            max_seq_len=sequence_length,
            use_gradient_checkpointing=True,
            mixed_precision=True
        )
        
        print(f"Model initialized on {model.device}")
        print(f"Max batch size: {model.max_batch_size}")
        
        # Train model with memory management
        metrics = model.train(
            X_train, y_train, 
            X_test, y_test, 
            epochs=20, 
            batch_size=16,
            early_stopping_patience=5
        )
        
        print(f"Training metrics: {metrics}")
        
        # Get memory report
        memory_report = model.get_memory_report()
        print(f"Memory report: {memory_report}")
        
        # Make predictions
        predictions = model.predict_proba(X_test)
        print(f"Predictions shape: {predictions.shape}")
        
        # Save model
        model.save_model('models/tft_model_memory_efficient.pth')
        print("✅ TFT model example completed successfully with memory management")
        
    except Exception as e:
        print(f"❌ TFT model example failed: {e}")
        if "memory" in str(e).lower():
            print("This is likely due to insufficient memory. Try reducing batch_size or hidden_size.")