"""
Input validation and sanitization utilities.
"""

import re
import pandas as pd
import numpy as np
from typing import Any, Union, Optional, List, Dict
from decimal import Decimal, InvalidOperation
import logging

logger = logging.getLogger(__name__)

class ValidationError(Exception):
    """Raised when input validation fails."""
    pass

# Regex patterns for validation
SYMBOL_PATTERN = re.compile(r'^[A-Z]{2,10}/[A-Z]{2,10}$')
TIMEFRAME_PATTERN = re.compile(r'^[1-9]\d*[mhd]$|^1w$|^1M$')
FILENAME_PATTERN = re.compile(r'^[a-zA-Z0-9_\-\.]+$')

# Safe ranges for numerical inputs
SAFE_RANGES = {
    'price': (0.0, 1e12),
    'volume': (0.0, 1e15),
    'percentage': (0.0, 100.0),
    'risk_percentage': (0.001, 50.0),
    'capital': (1.0, 1e12),
    'days': (1, 3650),  # Max 10 years
    'epochs': (1, 10000),
    'batch_size': (1, 10000),
    'learning_rate': (1e-8, 1.0),
}

def validate_symbol(symbol: str) -> str:
    """
    Validate trading symbol format.
    
    Args:
        symbol: Trading symbol (e.g., 'BTC/USDT')
        
    Returns:
        Validated symbol
        
    Raises:
        ValidationError: If symbol format is invalid
    """
    if not isinstance(symbol, str):
        raise ValidationError("Symbol must be a string")
    
    symbol = symbol.strip().upper()
    
    if not SYMBOL_PATTERN.match(symbol):
        raise ValidationError(
            f"Invalid symbol format: {symbol}. "
            "Expected format: BASE/QUOTE (e.g., BTC/USDT)"
        )
    
    return symbol

def validate_timeframe(timeframe: str) -> str:
    """
    Validate timeframe format.
    
    Args:
        timeframe: Timeframe string (e.g., '1h', '5m', '1d')
        
    Returns:
        Validated timeframe
        
    Raises:
        ValidationError: If timeframe format is invalid
    """
    if not isinstance(timeframe, str):
        raise ValidationError("Timeframe must be a string")
    
    timeframe = timeframe.strip().lower()
    
    if not TIMEFRAME_PATTERN.match(timeframe):
        raise ValidationError(
            f"Invalid timeframe format: {timeframe}. "
            "Expected formats: 1m, 5m, 1h, 4h, 1d, 1w, 1M"
        )
    
    return timeframe

def validate_filename(filename: str) -> str:
    """
    Validate filename for safety.
    
    Args:
        filename: Filename to validate
        
    Returns:
        Validated filename
        
    Raises:
        ValidationError: If filename is unsafe
    """
    if not isinstance(filename, str):
        raise ValidationError("Filename must be a string")
    
    filename = filename.strip()
    
    if not filename:
        raise ValidationError("Filename cannot be empty")
    
    if not FILENAME_PATTERN.match(filename):
        raise ValidationError(
            f"Invalid filename: {filename}. "
            "Only alphanumeric characters, underscores, hyphens, and dots allowed"
        )
    
    # Check for reserved names
    reserved_names = {'con', 'prn', 'aux', 'nul', 'com1', 'com2', 'com3', 'com4', 
                     'com5', 'com6', 'com7', 'com8', 'com9', 'lpt1', 'lpt2', 
                     'lpt3', 'lpt4', 'lpt5', 'lpt6', 'lpt7', 'lpt8', 'lpt9'}
    
    if filename.lower().split('.')[0] in reserved_names:
        raise ValidationError(f"Reserved filename: {filename}")
    
    return filename

def validate_numerical_input(value: Union[int, float, str], 
                           param_name: str, 
                           min_val: Optional[float] = None,
                           max_val: Optional[float] = None,
                           allow_zero: bool = True) -> float:
    """
    Validate numerical input with range checking.
    
    Args:
        value: Value to validate
        param_name: Parameter name for error messages
        min_val: Minimum allowed value
        max_val: Maximum allowed value
        allow_zero: Whether zero is allowed
        
    Returns:
        Validated float value
        
    Raises:
        ValidationError: If validation fails
    """
    try:
        if isinstance(value, str):
            # Use Decimal for precise conversion
            decimal_val = Decimal(value.strip())
            float_val = float(decimal_val)
        else:
            float_val = float(value)
    except (ValueError, InvalidOperation, TypeError):
        raise ValidationError(f"Invalid {param_name}: {value}. Must be a number")
    
    # Check for NaN and infinity
    if not np.isfinite(float_val):
        raise ValidationError(f"Invalid {param_name}: {value}. Must be finite")
    
    # Check zero
    if not allow_zero and float_val == 0:
        raise ValidationError(f"Invalid {param_name}: {value}. Zero not allowed")
    
    # Check range from SAFE_RANGES if available
    if param_name in SAFE_RANGES:
        safe_min, safe_max = SAFE_RANGES[param_name]
        min_val = min_val or safe_min
        max_val = max_val or safe_max
    
    # Range validation
    if min_val is not None and float_val < min_val:
        raise ValidationError(f"Invalid {param_name}: {value}. Must be >= {min_val}")
    
    if max_val is not None and float_val > max_val:
        raise ValidationError(f"Invalid {param_name}: {value}. Must be <= {max_val}")
    
    return float_val

def validate_dataframe(df: pd.DataFrame, 
                      required_columns: Optional[List[str]] = None,
                      min_rows: int = 1,
                      max_rows: Optional[int] = None) -> pd.DataFrame:
    """
    Validate DataFrame structure and content.
    
    Args:
        df: DataFrame to validate
        required_columns: List of required column names
        min_rows: Minimum number of rows
        max_rows: Maximum number of rows
        
    Returns:
        Validated DataFrame
        
    Raises:
        ValidationError: If validation fails
    """
    if not isinstance(df, pd.DataFrame):
        raise ValidationError("Input must be a pandas DataFrame")
    
    if df.empty:
        raise ValidationError("DataFrame cannot be empty")
    
    # Check row count
    if len(df) < min_rows:
        raise ValidationError(f"DataFrame must have at least {min_rows} rows, got {len(df)}")
    
    if max_rows and len(df) > max_rows:
        raise ValidationError(f"DataFrame too large: {len(df)} rows > {max_rows}")
    
    # Check required columns
    if required_columns:
        missing_cols = set(required_columns) - set(df.columns)
        if missing_cols:
            raise ValidationError(f"Missing required columns: {missing_cols}")
    
    # Check for suspicious data
    for col in df.select_dtypes(include=[np.number]).columns:
        if df[col].isnull().all():
            raise ValidationError(f"Column '{col}' contains only null values")
        
        if np.isinf(df[col]).any():
            raise ValidationError(f"Column '{col}' contains infinite values")
    
    return df

def validate_ohlcv_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate OHLCV data structure and relationships.
    
    Args:
        df: OHLCV DataFrame
        
    Returns:
        Validated DataFrame
        
    Raises:
        ValidationError: If validation fails
    """
    required_columns = ['open', 'high', 'low', 'close', 'volume']
    df = validate_dataframe(df, required_columns)
    
    # Validate OHLC relationships
    invalid_ohlc = (
        (df['high'] < df['low']) |
        (df['high'] < df['open']) |
        (df['high'] < df['close']) |
        (df['low'] > df['open']) |
        (df['low'] > df['close'])
    )
    
    if invalid_ohlc.any():
        invalid_count = invalid_ohlc.sum()
        raise ValidationError(f"Invalid OHLC relationships in {invalid_count} rows")
    
    # Validate positive values
    for col in ['open', 'high', 'low', 'close', 'volume']:
        if (df[col] <= 0).any():
            raise ValidationError(f"Column '{col}' contains non-positive values")
    
    return df

def sanitize_string_input(value: str, max_length: int = 1000) -> str:
    """
    Sanitize string input to prevent injection attacks.
    
    Args:
        value: String to sanitize
        max_length: Maximum allowed length
        
    Returns:
        Sanitized string
        
    Raises:
        ValidationError: If validation fails
    """
    if not isinstance(value, str):
        raise ValidationError("Input must be a string")
    
    # Remove null bytes and control characters
    sanitized = ''.join(char for char in value if ord(char) >= 32 or char in '\t\n\r')
    
    # Limit length
    if len(sanitized) > max_length:
        raise ValidationError(f"String too long: {len(sanitized)} > {max_length}")
    
    # Remove potentially dangerous patterns
    dangerous_patterns = [
        r'<script[^>]*>.*?</script>',  # Script tags
        r'javascript:',                # JavaScript URLs
        r'on\w+\s*=',                 # Event handlers
        r'eval\s*\(',                 # eval() calls
        r'exec\s*\(',                 # exec() calls
    ]
    
    for pattern in dangerous_patterns:
        if re.search(pattern, sanitized, re.IGNORECASE):
            raise ValidationError("Input contains potentially dangerous content")
    
    return sanitized.strip()

def validate_model_parameters(params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Validate machine learning model parameters.
    
    Args:
        params: Dictionary of parameters
        
    Returns:
        Validated parameters
        
    Raises:
        ValidationError: If validation fails
    """
    if not isinstance(params, dict):
        raise ValidationError("Parameters must be a dictionary")
    
    validated = {}
    
    for key, value in params.items():
        # Sanitize key
        clean_key = sanitize_string_input(str(key), 100)
        
        # Validate common parameters
        if key == 'learning_rate':
            validated[clean_key] = validate_numerical_input(value, 'learning_rate')
        elif key == 'epochs':
            validated[clean_key] = int(validate_numerical_input(value, 'epochs'))
        elif key == 'batch_size':
            validated[clean_key] = int(validate_numerical_input(value, 'batch_size'))
        elif key in ['n_estimators', 'max_depth', 'min_samples_split']:
            validated[clean_key] = int(validate_numerical_input(value, key, min_val=1))
        else:
            # Generic validation for other parameters
            if isinstance(value, str):
                validated[clean_key] = sanitize_string_input(value)
            elif isinstance(value, (int, float)):
                validated[clean_key] = validate_numerical_input(value, key)
            else:
                validated[clean_key] = value
    
    return validated

def validate_exchange_credentials(credentials: Dict[str, str]) -> Dict[str, str]:
    """
    Validate exchange API credentials.
    
    Args:
        credentials: Dictionary of credentials
        
    Returns:
        Validated credentials
        
    Raises:
        ValidationError: If validation fails
    """
    if not isinstance(credentials, dict):
        raise ValidationError("Credentials must be a dictionary")
    
    required_keys = ['apiKey', 'secret']
    for key in required_keys:
        if key not in credentials:
            raise ValidationError(f"Missing required credential: {key}")
        
        if not isinstance(credentials[key], str):
            raise ValidationError(f"Credential '{key}' must be a string")
        
        if not credentials[key].strip():
            raise ValidationError(f"Credential '{key}' cannot be empty")
    
    # Validate API key format (basic check)
    api_key = credentials['apiKey']
    if len(api_key) < 10 or len(api_key) > 200:
        raise ValidationError("API key length is suspicious")
    
    # Check for obvious test/dummy keys
    dummy_patterns = ['test', 'demo', 'fake', 'dummy', '123456', 'abcdef']
    for pattern in dummy_patterns:
        if pattern.lower() in api_key.lower():
            logger.warning(f"API key contains suspicious pattern: {pattern}")
    
    return credentials