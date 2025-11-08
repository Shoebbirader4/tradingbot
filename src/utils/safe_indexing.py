"""
Safe indexing utilities for DataFrames and Series to prevent IndexError.
"""

import pandas as pd
import numpy as np
from typing import Any, Optional, Union
import logging

logger = logging.getLogger(__name__)


def safe_iloc(df: Union[pd.DataFrame, pd.Series], index: int, default: Any = None) -> Any:
    """Safely access DataFrame/Series by integer location.
    
    Args:
        df: DataFrame or Series to access
        index: Integer index (can be negative for reverse indexing)
        default: Default value to return if index is out of bounds
        
    Returns:
        Value at index or default if out of bounds
    """
    if df is None or len(df) == 0:
        logger.debug(f"Empty DataFrame/Series, returning default: {default}")
        return default
    
    try:
        # Handle negative indexing
        if index < 0:
            if abs(index) > len(df):
                logger.debug(f"Negative index {index} out of bounds for length {len(df)}, returning default")
                return default
        else:
            if index >= len(df):
                logger.debug(f"Index {index} out of bounds for length {len(df)}, returning default")
                return default
        
        return df.iloc[index]
    except (IndexError, KeyError) as e:
        logger.debug(f"Error accessing index {index}: {e}, returning default")
        return default


def safe_iloc_slice(df: Union[pd.DataFrame, pd.Series], start: Optional[int] = None, 
                   end: Optional[int] = None, default: Any = None) -> Union[pd.DataFrame, pd.Series, Any]:
    """Safely slice DataFrame/Series by integer location.
    
    Args:
        df: DataFrame or Series to slice
        start: Start index (inclusive)
        end: End index (exclusive)
        default: Default value to return if slice would be empty
        
    Returns:
        Sliced DataFrame/Series or default if empty
    """
    if df is None or len(df) == 0:
        logger.debug("Empty DataFrame/Series, returning default")
        return default
    
    try:
        result = df.iloc[start:end]
        if len(result) == 0 and default is not None:
            logger.debug("Slice resulted in empty DataFrame/Series, returning default")
            return default
        return result
    except (IndexError, KeyError) as e:
        logger.debug(f"Error slicing [{start}:{end}]: {e}, returning default")
        return default


def safe_loc(df: Union[pd.DataFrame, pd.Series], key: Any, default: Any = None) -> Any:
    """Safely access DataFrame/Series by label.
    
    Args:
        df: DataFrame or Series to access
        key: Label key to access
        default: Default value to return if key not found
        
    Returns:
        Value at key or default if not found
    """
    if df is None or len(df) == 0:
        logger.debug(f"Empty DataFrame/Series, returning default: {default}")
        return default
    
    try:
        return df.loc[key]
    except (IndexError, KeyError) as e:
        logger.debug(f"Error accessing key {key}: {e}, returning default")
        return default


def safe_get_last(df: Union[pd.DataFrame, pd.Series], default: Any = None) -> Any:
    """Safely get the last element of DataFrame/Series.
    
    Args:
        df: DataFrame or Series
        default: Default value if empty
        
    Returns:
        Last element or default
    """
    return safe_iloc(df, -1, default)


def safe_get_first(df: Union[pd.DataFrame, pd.Series], default: Any = None) -> Any:
    """Safely get the first element of DataFrame/Series.
    
    Args:
        df: DataFrame or Series
        default: Default value if empty
        
    Returns:
        First element or default
    """
    return safe_iloc(df, 0, default)


def safe_get_column(df: pd.DataFrame, column: str, default: Any = None) -> pd.Series:
    """Safely get a column from DataFrame.
    
    Args:
        df: DataFrame
        column: Column name
        default: Default value if column doesn't exist
        
    Returns:
        Column Series or default
    """
    if df is None or len(df) == 0:
        logger.debug(f"Empty DataFrame, returning default: {default}")
        return default
    
    if column not in df.columns:
        logger.debug(f"Column '{column}' not found, returning default")
        return default
    
    return df[column]


def safe_split_data(df: Union[pd.DataFrame, pd.Series], split_ratio: float = 0.8, 
                   min_train_size: int = 1, min_test_size: int = 1) -> tuple:
    """Safely split DataFrame/Series into train/test sets.
    
    Args:
        df: DataFrame or Series to split
        split_ratio: Ratio for training data (0.0 to 1.0)
        min_train_size: Minimum training samples required
        min_test_size: Minimum test samples required
        
    Returns:
        Tuple of (train_data, test_data) or (None, None) if split not possible
    """
    if df is None or len(df) == 0:
        logger.error("Cannot split empty DataFrame/Series")
        return None, None
    
    total_size = len(df)
    split_idx = int(total_size * split_ratio)
    
    # Check minimum sizes
    train_size = split_idx
    test_size = total_size - split_idx
    
    if train_size < min_train_size:
        logger.error(f"Training set too small: {train_size} < {min_train_size}")
        return None, None
    
    if test_size < min_test_size:
        logger.error(f"Test set too small: {test_size} < {min_test_size}")
        return None, None
    
    try:
        train_data = df.iloc[:split_idx]
        test_data = df.iloc[split_idx:]
        
        logger.debug(f"Split data: {len(train_data)} train, {len(test_data)} test samples")
        return train_data, test_data
        
    except Exception as e:
        logger.error(f"Error splitting data: {e}")
        return None, None


def validate_dataframe_not_empty(df: pd.DataFrame, name: str = "DataFrame") -> bool:
    """Validate that DataFrame is not empty and log appropriate messages.
    
    Args:
        df: DataFrame to validate
        name: Name for logging purposes
        
    Returns:
        True if DataFrame is valid, False otherwise
    """
    if df is None:
        logger.error(f"{name} is None")
        return False
    
    if len(df) == 0:
        logger.error(f"{name} is empty")
        return False
    
    if df.empty:
        logger.error(f"{name} is empty (no columns)")
        return False
    
    return True


def safe_sequence_slice(df: pd.DataFrame, sequence_length: int, 
                       feature_cols: list, default: Any = None) -> Optional[np.ndarray]:
    """Safely extract sequence data for LSTM/RNN models.
    
    Args:
        df: DataFrame with features
        sequence_length: Required sequence length
        feature_cols: List of feature column names
        default: Default value if sequence cannot be created
        
    Returns:
        Sequence array or default if not possible
    """
    if not validate_dataframe_not_empty(df, "Feature DataFrame"):
        return default
    
    if len(df) < sequence_length:
        logger.warning(f"Insufficient data for sequence: {len(df)} < {sequence_length}")
        return default
    
    # Check if all feature columns exist
    missing_cols = [col for col in feature_cols if col not in df.columns]
    if missing_cols:
        logger.error(f"Missing feature columns: {missing_cols}")
        return default
    
    try:
        sequence_data = df[feature_cols].iloc[-sequence_length:].values
        if sequence_data.shape[0] != sequence_length:
            logger.error(f"Sequence shape mismatch: got {sequence_data.shape[0]}, expected {sequence_length}")
            return default
        
        return sequence_data
    except Exception as e:
        logger.error(f"Error creating sequence: {e}")
        return default


# Example usage and testing
if __name__ == "__main__":
    import os
    
    # Skip examples in CI environments to avoid output
    if os.getenv('CI') or os.getenv('GITHUB_ACTIONS') or os.getenv('PYTEST_CURRENT_TEST'):
        # Silent test for CI - just verify imports work
        try:
            empty_df = pd.DataFrame()
            result = safe_get_last(empty_df, 'default')
            assert result == 'default'
            exit(0)
        except Exception:
            exit(1)
    
    # Test the safe indexing functions
    print("Testing safe indexing utilities...")
    
    # Test with empty DataFrame
    empty_df = pd.DataFrame()
    print(f"Empty DataFrame last element: {safe_get_last(empty_df, 'default')}")
    
    # Test with normal DataFrame
    test_df = pd.DataFrame({'A': [1, 2, 3, 4, 5], 'B': [10, 20, 30, 40, 50]})
    print(f"Normal DataFrame last element: {safe_get_last(test_df)}")
    print(f"Normal DataFrame first element: {safe_get_first(test_df)}")
    
    # Test safe split
    train, test = safe_split_data(test_df, split_ratio=0.6)
    if train is not None and test is not None:
        print(f"Split successful: {len(train)} train, {len(test)} test")
    else:
        print("Split failed")
    
    # Test with too small DataFrame
    small_df = pd.DataFrame({'A': [1]})
    train_small, test_small = safe_split_data(small_df, min_train_size=1, min_test_size=1)
    print(f"Small DataFrame split: {train_small is not None}")
    
    print("Safe indexing utilities test complete!")