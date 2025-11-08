"""
LSTM model for sequence-based trading predictions.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
import logging
from typing import Tuple, Dict, Optional, Any
import matplotlib.pyplot as plt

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


class LSTMTrader(nn.Module):
    """LSTM model for trading predictions."""
    
    def __init__(self, 
                 input_size: int,
                 hidden_size: int = 64,
                 num_layers: int = 2,
                 dropout: float = 0.2,
                 bidirectional: bool = False):
        """Initialize LSTM model.
        
        Args:
            input_size: Number of input features
            hidden_size: Hidden layer size
            num_layers: Number of LSTM layers
            dropout: Dropout rate
            bidirectional: Whether to use bidirectional LSTM
        """
        super(LSTMTrader, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
            batch_first=True
        )
        
        # Calculate output size
        lstm_output_size = hidden_size * 2 if bidirectional else hidden_size
        
        # Fully connected layers
        self.fc1 = nn.Linear(lstm_output_size, hidden_size // 2)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_size // 2, 1)
        self.sigmoid = nn.Sigmoid()
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize model weights."""
        for name, param in self.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                param.data.fill_(0)
    
    def forward(self, x):
        """Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, sequence_length, input_size)
            
        Returns:
            Output probabilities
        """
        # LSTM forward pass
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # Use the last output
        if self.bidirectional:
            # Concatenate forward and backward hidden states
            output = torch.cat((hidden[-2], hidden[-1]), dim=1)
        else:
            output = hidden[-1]
        
        # Fully connected layers
        output = self.fc1(output)
        output = torch.relu(output)
        output = self.dropout(output)
        output = self.fc2(output)
        output = self.sigmoid(output)
        
        return output.squeeze()


class LSTMTrainerWrapper:
    """Wrapper class for training and using LSTM model."""
    
    def __init__(self, 
                 input_size: int,
                 hidden_size: int = 64,
                 num_layers: int = 2,
                 dropout: float = 0.2,
                 bidirectional: bool = False,
                 learning_rate: float = 0.001,
                 device: Optional[str] = None):
        """Initialize LSTM trainer.
        
        Args:
            input_size: Number of input features
            hidden_size: Hidden layer size
            num_layers: Number of LSTM layers
            dropout: Dropout rate
            bidirectional: Whether to use bidirectional LSTM
            learning_rate: Learning rate
            device: Device to use ('cpu' or 'cuda')
        """
        self.device = torch.device(device) if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize model
        self.model = LSTMTrader(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=bidirectional
        ).to(self.device)
        
        # Initialize optimizer and loss function
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        self.criterion = nn.BCELoss()
        
        self.is_fitted = False
        self.training_history = {'train_loss': [], 'val_loss': [], 'val_auc': []}
        
        logger.info(f"Initialized LSTM model on {self.device}")
        logger.info(f"Model parameters: {sum(p.numel() for p in self.model.parameters())}")
    
    def train(self, 
              X_train: np.ndarray, 
              y_train: np.ndarray,
              X_val: Optional[np.ndarray] = None,
              y_val: Optional[np.ndarray] = None,
              epochs: int = 100,
              batch_size: int = 32,
              early_stopping_patience: int = 10) -> Dict[str, Any]:
        """Train the LSTM model.
        
        Args:
            X_train: Training sequences (samples, sequence_length, features)
            y_train: Training targets
            X_val: Validation sequences
            y_val: Validation targets
            epochs: Number of training epochs
            batch_size: Batch size
            early_stopping_patience: Early stopping patience
            
        Returns:
            Training metrics dictionary
        """
        logger.info(f"Training LSTM with {len(X_train)} samples for {epochs} epochs")
        
        # Memory optimization: Use smaller batch size for large datasets
        if len(X_train) > 5000:
            batch_size = min(batch_size, 16)
            logger.info(f"Large dataset detected, reducing batch size to {batch_size} for memory efficiency")
        
        # Clear any cached memory
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
        
        # Convert to tensors with memory-efficient approach
        try:
            X_train_tensor = torch.FloatTensor(X_train).to(self.device)
            y_train_tensor = torch.FloatTensor(y_train).to(self.device)
        except RuntimeError as e:
            logger.error(f"Memory error loading training data: {e}")
            logger.info("Attempting with CPU and smaller batch size...")
            self.device = torch.device('cpu')
            self.model = self.model.to(self.device)
            batch_size = 8  # Very small batch size for memory-constrained systems
            X_train_tensor = torch.FloatTensor(X_train).to(self.device)
            y_train_tensor = torch.FloatTensor(y_train).to(self.device)
        
        # Create data loader
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
                                 num_workers=0, pin_memory=False)  # Disable multiprocessing for memory
        
        # Validation data with memory management
        if X_val is not None and y_val is not None:
            try:
                X_val_tensor = torch.FloatTensor(X_val).to(self.device)
                y_val_tensor = torch.FloatTensor(y_val).to(self.device)
            except RuntimeError as e:
                logger.warning(f"Memory error loading validation data: {e}")
                logger.info("Skipping validation due to memory constraints")
                X_val_tensor = None
                y_val_tensor = None
        else:
            X_val_tensor = None
            y_val_tensor = None
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(epochs):
            # Training phase
            self.model.train()
            train_loss = 0.0
            
            for batch_X, batch_y in train_loader:
                self.optimizer.zero_grad()
                
                outputs = self.model(batch_X)
                loss = self.criterion(outputs, batch_y)
                
                loss.backward()
                self.optimizer.step()
                
                train_loss += loss.item()
            
            train_loss /= len(train_loader)
            self.training_history['train_loss'].append(train_loss)
            
            # Validation phase (only if validation data was successfully loaded)
            if X_val_tensor is not None and y_val_tensor is not None:
                self.model.eval()
                with torch.no_grad():
                    val_outputs = self.model(X_val_tensor)
                    val_loss = self.criterion(val_outputs, y_val_tensor).item()
                    
                    # Calculate AUC
                    val_proba = val_outputs.cpu().numpy()
                    val_auc = safe_roc_auc_score(y_val, val_proba)
                    
                    self.training_history['val_loss'].append(val_loss)
                    self.training_history['val_auc'].append(val_auc)
                
                # Early stopping
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    # Save best model
                    torch.save(self.model.state_dict(), 'best_lstm_model.pth')
                else:
                    patience_counter += 1
                
                if patience_counter >= early_stopping_patience:
                    logger.info(f"Early stopping at epoch {epoch}")
                    # Load best model
                    self.model.load_state_dict(torch.load('best_lstm_model.pth'))
                    break
                
                if epoch % 10 == 0:
                    # Safe logging of AUC (handle NaN values)
                    auc_str = f"{val_auc:.4f}" if not np.isnan(val_auc) else "NaN (single class)"
                    logger.info(f"Epoch {epoch}: Train Loss: {train_loss:.4f}, "
                              f"Val Loss: {val_loss:.4f}, Val AUC: {auc_str}")
            else:
                if epoch % 10 == 0:
                    logger.info(f"Epoch {epoch}: Train Loss: {train_loss:.4f}")
        
        self.is_fitted = True
        
        # Calculate final metrics with safe AUC handling
        metrics = {'final_train_loss': train_loss}
        if X_val is not None and y_val is not None:
            # Handle NaN AUC values in final metrics
            final_auc = val_auc if not np.isnan(val_auc) else 0.5
            metrics.update({
                'final_val_loss': val_loss,
                'final_val_auc': final_auc,
                'best_val_loss': best_val_loss,
                'auc_valid': not np.isnan(val_auc)  # Flag indicating if AUC is valid
            })
        
        logger.info("Training complete")
        return metrics
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions.
        
        Args:
            X: Input sequences
            
        Returns:
            Predicted classes
        """
        if not self.is_fitted:
            raise ValueError("Model must be trained before making predictions")
        
        probabilities = self.predict_proba(X)
        return (probabilities > 0.5).astype(int)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities.
        
        Args:
            X: Input sequences
            
        Returns:
            Predicted probabilities
        """
        if not self.is_fitted:
            raise ValueError("Model must be trained before making predictions")
        
        self.model.eval()
        X_tensor = torch.FloatTensor(X).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(X_tensor)
            probabilities = outputs.cpu().numpy()
        
        return probabilities
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """Evaluate model performance.
        
        Args:
            X_test: Test sequences
            y_test: Test targets
            
        Returns:
            Evaluation metrics
        """
        if not self.is_fitted:
            raise ValueError("Model must be trained before evaluation")
        
        # Make predictions
        y_pred = self.predict(X_test)
        y_proba = self.predict_proba(X_test)
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'auc': safe_roc_auc_score(y_test, y_proba),
            'classification_report': classification_report(y_test, y_pred, output_dict=True)
        }
        
        logger.info(f"Test accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"Test AUC: {metrics['auc']:.4f}")
        
        return metrics
    
    def plot_training_history(self):
        """Plot training history."""
        if not self.training_history['train_loss']:
            raise ValueError("No training history available")
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # Plot loss
        axes[0].plot(self.training_history['train_loss'], label='Train Loss')
        if self.training_history['val_loss']:
            axes[0].plot(self.training_history['val_loss'], label='Val Loss')
        axes[0].set_title('Training Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        
        # Plot AUC
        if self.training_history['val_auc']:
            axes[1].plot(self.training_history['val_auc'], label='Val AUC')
            axes[1].set_title('Validation AUC')
            axes[1].set_xlabel('Epoch')
            axes[1].set_ylabel('AUC')
            axes[1].legend()
        
        plt.tight_layout()
        plt.show()
    
    def save_model(self, filepath: str):
        """Save model to file.
        
        Args:
            filepath: Path to save the model
        """
        if not self.is_fitted:
            raise ValueError("Model must be trained before saving")
        
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'model_config': {
                'input_size': self.model.input_size,
                'hidden_size': self.model.hidden_size,
                'num_layers': self.model.num_layers,
                'bidirectional': self.model.bidirectional
            },
            'training_history': self.training_history,
            'is_fitted': self.is_fitted
        }, filepath)
        
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load model from file.
        
        Args:
            filepath: Path to load the model from
        """
        checkpoint = torch.load(filepath, map_location=self.device)
        
        # Recreate model with saved config
        config = checkpoint['model_config']
        self.model = LSTMTrader(**config).to(self.device)
        
        # Load state dict
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        # Load training history
        self.training_history = checkpoint['training_history']
        self.is_fitted = checkpoint['is_fitted']
        
        logger.info(f"Model loaded from {filepath}")


# Example usage
if __name__ == "__main__":
    import os
    
    # Skip examples in CI environments to avoid output and training
    if os.getenv('CI') or os.getenv('GITHUB_ACTIONS') or os.getenv('PYTEST_CURRENT_TEST'):
        print("Skipping LSTM model example in CI environment")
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
    model = LSTMTrainerWrapper(input_size=n_features, hidden_size=32, num_layers=2)
    
    # Train model
    metrics = model.train(X_train, y_train, X_test, y_test, epochs=50, batch_size=16)
    print(f"Training metrics: {metrics}")
    
    # Evaluate model
    eval_metrics = model.evaluate(X_test, y_test)
    print(f"Test metrics: {eval_metrics}")
    
    # Save model
    model.save_model('models/lstm_model.pth')
    
    # Make predictions
    predictions = model.predict_proba(X_test)
    print(f"Sample predictions: {predictions[:10]}")