"""
Data loading and preprocessing utilities with enhanced security.
"""

import pandas as pd
import numpy as np
from typing import Optional, Tuple, List
import logging
from pathlib import Path
import hashlib
import os
import warnings

# Suppress pandas warnings for cleaner output
warnings.filterwarnings('ignore', category=pd.errors.PerformanceWarning)

try:
    from ..utils.file_security import (
        validate_path, validate_file_extension, validate_file_size,
        ALLOWED_DATA_EXTENSIONS, MAX_DATA_FILE_SIZE, FileSecurityError
    )
    from ..utils.input_validation import validate_dataframe, validate_ohlcv_data, ValidationError
    from ..utils.numerical_safety import safe_divide, safe_percentage
except ImportError:
    # Fallback for standalone execution
    class FileSecurityError(Exception): pass
    class ValidationError(Exception): pass
    
    def validate_path(p, base=None): return Path(p)
    def validate_file_extension(p, ext): return True
    def validate_file_size(p, size): return True
    def validate_dataframe(df, **kwargs): return df
    def validate_ohlcv_data(df): return df
    def safe_divide(a, b, default=0): return a / b if b != 0 else default
    def safe_percentage(a, b, default=0): return (a / b * 100) if b != 0 else default
    
    ALLOWED_DATA_EXTENSIONS = {'.csv', '.json', '.parquet', '.pkl', '.h5'}
    MAX_DATA_FILE_SIZE = 1024 * 1024 * 1024

logger = logging.getLogger(__name__)


class DataLoader:
    """Data loading and preprocessing utilities with enhanced security."""
    
    def __init__(self, data_path: str = "data/", base_dir: Optional[str] = None):
        """Initialize data loader with security constraints.
        
        Args:
            data_path: Path to data directory
            base_dir: Base directory to restrict file access to
        """
        try:
            # Validate and secure the data path
            self.data_path = validate_path(data_path, base_dir)
            self.base_dir = Path(base_dir) if base_dir else None
            
            # Create directory securely
            self.data_path.mkdir(parents=True, exist_ok=True)
            
            # File integrity tracking
            self._file_hashes = {}
            self._load_stats = {
                'files_loaded': 0,
                'total_rows': 0,
                'errors': 0,
                'last_load': None
            }
            
            logger.info(f"DataLoader initialized with path: {self.data_path}")
            
        except Exception as e:
            logger.error(f"Failed to initialize DataLoader: {e}")
            raise
    
    def load_ohlcv(self, filepath: str, verify_integrity: bool = True) -> pd.DataFrame:
        """Load OHLCV data from CSV file with security validation.
        
        Args:
            filepath: Path to CSV file
            verify_integrity: Whether to verify file integrity
            
        Returns:
            DataFrame with OHLCV data
            
        Raises:
            FileSecurityError: If file security validation fails
            ValidationError: If data validation fails
        """
        try:
            # Security validation
            secure_path = validate_path(filepath, self.base_dir)
            validate_file_extension(secure_path, ALLOWED_DATA_EXTENSIONS)
            validate_file_size(secure_path, MAX_DATA_FILE_SIZE)
            
            # Check if file exists and is readable
            if not secure_path.exists():
                raise FileNotFoundError(f"File not found: {secure_path}")
            
            if not os.access(secure_path, os.R_OK):
                raise PermissionError(f"File not readable: {secure_path}")
            
            # File integrity check
            if verify_integrity:
                current_hash = self._calculate_file_hash(secure_path)
                stored_hash = self._file_hashes.get(str(secure_path))
                
                if stored_hash and stored_hash != current_hash:
                    logger.warning(f"File integrity check failed for {secure_path}")
                    logger.warning("File may have been modified since last load")
                
                self._file_hashes[str(secure_path)] = current_hash
            
            # Load data with size limits
            try:
                # Read in chunks to handle large files safely
                chunk_size = 10000
                chunks = []
                total_rows = 0
                
                for chunk in pd.read_csv(secure_path, index_col=0, parse_dates=True, chunksize=chunk_size):
                    total_rows += len(chunk)
                    
                    # Prevent memory exhaustion
                    if total_rows > 1000000:  # 1M rows limit
                        raise ValidationError(f"File too large: {total_rows} rows exceeds limit")
                    
                    chunks.append(chunk)
                
                if not chunks:
                    raise ValidationError("No data found in file")
                
                df = pd.concat(chunks, ignore_index=False)
                
            except pd.errors.EmptyDataError:
                raise ValidationError("File is empty or contains no valid data")
            except pd.errors.ParserError as e:
                raise ValidationError(f"Failed to parse CSV file: {e}")
            
            # Validate DataFrame structure
            df = validate_dataframe(df, min_rows=1, max_rows=1000000)
            
            # Ensure required columns exist
            required_cols = ['open', 'high', 'low', 'close', 'volume']
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                raise ValidationError(f"Missing required columns: {missing_cols}")
            
            # Validate OHLCV data relationships
            df = validate_ohlcv_data(df)
            
            # Additional data quality checks
            df = self._clean_ohlcv_data(df)
            
            # Update statistics
            self._load_stats['files_loaded'] += 1
            self._load_stats['total_rows'] += len(df)
            self._load_stats['last_load'] = pd.Timestamp.now()
            
            logger.info(f"Securely loaded {len(df)} candles from {secure_path}")
            return df
            
        except (FileSecurityError, ValidationError):
            self._load_stats['errors'] += 1
            raise
        except Exception as e:
            self._load_stats['errors'] += 1
            logger.error(f"Failed to load data from {filepath}: {e}")
            raise ValidationError(f"Data loading failed: {e}")
    
    def _calculate_file_hash(self, filepath: Path) -> str:
        """Calculate SHA-256 hash of file for integrity checking."""
        hash_sha256 = hashlib.sha256()
        try:
            with open(filepath, 'rb') as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    hash_sha256.update(chunk)
            return hash_sha256.hexdigest()
        except Exception as e:
            logger.warning(f"Failed to calculate file hash: {e}")
            return ""
    
    def _clean_ohlcv_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean OHLCV data.
        
        Args:
            df: Raw OHLCV DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        # Remove duplicates
        df = df.drop_duplicates()
        
        # Sort by timestamp
        df = df.sort_index()
        
        # Remove rows with invalid OHLC relationships
        invalid_mask = (
            (df['high'] < df['low']) |
            (df['high'] < df['open']) |
            (df['high'] < df['close']) |
            (df['low'] > df['open']) |
            (df['low'] > df['close']) |
            (df['volume'] < 0)
        )
        
        if invalid_mask.any():
            logger.warning(f"Removing {invalid_mask.sum()} invalid candles")
            df = df[~invalid_mask]
        
        # Handle missing values
        df = df.dropna()
        
        # Ensure positive prices and volumes
        price_cols = ['open', 'high', 'low', 'close']
        df[price_cols] = df[price_cols].abs()
        df['volume'] = df['volume'].abs()
        
        return df
    
    def split_data(self, 
                   df: pd.DataFrame, 
                   train_ratio: float = 0.7,
                   val_ratio: float = 0.15) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split data into train/validation/test sets chronologically.
        
        Args:
            df: Input DataFrame
            train_ratio: Ratio for training data
            val_ratio: Ratio for validation data
            
        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        n = len(df)
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))
        
        train_df = df.iloc[:train_end].copy()
        val_df = df.iloc[train_end:val_end].copy()
        test_df = df.iloc[val_end:].copy()
        
        logger.info(f"Data split - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
        
        return train_df, val_df, test_df
    
    def create_walk_forward_splits(self, 
                                  df: pd.DataFrame, 
                                  n_splits: int = 5,
                                  train_size: int = 5000,
                                  test_size: int = 1000) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
        """Create walk-forward validation splits.
        
        Args:
            df: Input DataFrame
            n_splits: Number of splits
            train_size: Size of training window
            test_size: Size of test window
            
        Returns:
            List of (train_df, test_df) tuples
        """
        splits = []
        
        for i in range(n_splits):
            start_idx = i * test_size
            train_start = start_idx
            train_end = start_idx + train_size
            test_start = train_end
            test_end = test_start + test_size
            
            if test_end > len(df):
                break
            
            train_df = df.iloc[train_start:train_end].copy()
            test_df = df.iloc[test_start:test_end].copy()
            
            splits.append((train_df, test_df))
        
        logger.info(f"Created {len(splits)} walk-forward splits")
        return splits
    
    def resample_data(self, df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
        """Resample OHLCV data to different timeframe.
        
        Args:
            df: Input OHLCV DataFrame
            timeframe: Target timeframe (e.g., '1H', '1D')
            
        Returns:
            Resampled DataFrame
        """
        try:
            resampled = df.resample(timeframe).agg({
                'open': 'first',
                'high': 'max',
                'low': 'min',
                'close': 'last',
                'volume': 'sum'
            }).dropna()
            
            logger.info(f"Resampled to {timeframe}: {len(df)} -> {len(resampled)} candles")
            return resampled
            
        except Exception as e:
            logger.error(f"Failed to resample data: {e}")
            raise
    
    def save_processed_data(self, df: pd.DataFrame, filename: str, overwrite: bool = False) -> str:
        """Save processed data to CSV with security validation.
        
        Args:
            df: DataFrame to save
            filename: Output filename
            overwrite: Whether to overwrite existing files
            
        Returns:
            Path to saved file
            
        Raises:
            FileSecurityError: If file security validation fails
            ValidationError: If data validation fails
        """
        try:
            # Validate input data
            df = validate_dataframe(df, min_rows=1)
            
            # Secure filename validation
            from ..utils.input_validation import validate_filename
            clean_filename = validate_filename(filename)
            
            # Construct secure path
            filepath = validate_path(self.data_path / clean_filename, self.base_dir)
            
            # Check if file exists and handle overwrite
            if filepath.exists() and not overwrite:
                raise FileExistsError(f"File already exists: {filepath}. Use overwrite=True to replace.")
            
            # Validate file extension
            validate_file_extension(filepath, ALLOWED_DATA_EXTENSIONS)
            
            # Create backup if overwriting
            backup_path = None
            if filepath.exists() and overwrite:
                backup_path = filepath.with_suffix(f'.backup{filepath.suffix}')
                try:
                    filepath.rename(backup_path)
                    logger.info(f"Created backup: {backup_path}")
                except Exception as e:
                    logger.warning(f"Failed to create backup: {e}")
            
            # Save data with error handling
            try:
                df.to_csv(filepath, index=True)
                
                # Verify the saved file
                if filepath.stat().st_size == 0:
                    raise ValidationError("Saved file is empty")
                
                # Calculate and store file hash
                file_hash = self._calculate_file_hash(filepath)
                self._file_hashes[str(filepath)] = file_hash
                
                # Remove backup if save was successful
                if backup_path and backup_path.exists():
                    backup_path.unlink()
                
                logger.info(f"Securely saved processed data to {filepath}")
                return str(filepath)
                
            except Exception as e:
                # Restore backup if save failed
                if backup_path and backup_path.exists():
                    try:
                        backup_path.rename(filepath)
                        logger.info("Restored backup after failed save")
                    except Exception as restore_error:
                        logger.error(f"Failed to restore backup: {restore_error}")
                
                raise ValidationError(f"Failed to save data: {e}")
                
        except Exception as e:
            logger.error(f"Failed to save processed data: {e}")
            raise
    
    def get_load_statistics(self) -> dict:
        """Get data loading statistics."""
        return {
            **self._load_stats,
            'tracked_files': len(self._file_hashes),
            'data_directory': str(self.data_path),
            'base_directory': str(self.base_dir) if self.base_dir else None
        }
    
    def verify_file_integrity(self, filepath: str) -> bool:
        """Verify file integrity using stored hash."""
        try:
            secure_path = validate_path(filepath, self.base_dir)
            stored_hash = self._file_hashes.get(str(secure_path))
            
            if not stored_hash:
                logger.warning(f"No stored hash for file: {secure_path}")
                return False
            
            current_hash = self._calculate_file_hash(secure_path)
            
            if stored_hash == current_hash:
                logger.debug(f"File integrity verified: {secure_path}")
                return True
            else:
                logger.warning(f"File integrity check failed: {secure_path}")
                return False
                
        except Exception as e:
            logger.error(f"Failed to verify file integrity: {e}")
            return False
    
    def get_latest_data(self, symbol: str, timeframe: str) -> Optional[pd.DataFrame]:
        """Get latest data file for symbol and timeframe.
        
        Args:
            symbol: Trading pair symbol
            timeframe: Timeframe
            
        Returns:
            DataFrame if file exists, None otherwise
        """
        symbol_clean = symbol.replace('/', '_')
        filename = f"{symbol_clean}_{timeframe}.csv"
        filepath = self.data_path / filename
        
        if filepath.exists():
            return self.load_ohlcv(str(filepath))
        
        return None


# Example usage
if __name__ == "__main__":
    import os
    
    # Skip examples in CI environments to avoid file access and output
    if os.getenv('CI') or os.getenv('GITHUB_ACTIONS') or os.getenv('PYTEST_CURRENT_TEST'):
        print("Skipping data loader example in CI environment")
        exit(0)
    
    loader = DataLoader()
    
    # Load sample data
    df = loader.load_ohlcv("data/BTC_USDT_5m.csv")
    print(f"Loaded {len(df)} candles")
    
    # Split data
    train_df, val_df, test_df = loader.split_data(df)
    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    
    # Create walk-forward splits
    splits = loader.create_walk_forward_splits(df, n_splits=3)
    print(f"Created {len(splits)} walk-forward splits")