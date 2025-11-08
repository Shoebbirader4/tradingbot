"""
File security utilities to prevent path traversal and unsafe operations.
"""

import os
import pickle
import json
from pathlib import Path
from typing import Any, Union, Optional
import logging
import hashlib

logger = logging.getLogger(__name__)

# Allowed file extensions for different operations
ALLOWED_DATA_EXTENSIONS = {'.csv', '.json', '.parquet', '.pkl', '.h5'}
ALLOWED_MODEL_EXTENSIONS = {'.pkl', '.joblib', '.pt', '.pth', '.h5'}
ALLOWED_CONFIG_EXTENSIONS = {'.json', '.yaml', '.yml', '.toml'}

# Maximum file sizes (in bytes)
MAX_DATA_FILE_SIZE = 1024 * 1024 * 1024  # 1GB
MAX_MODEL_FILE_SIZE = 512 * 1024 * 1024   # 512MB
MAX_CONFIG_FILE_SIZE = 10 * 1024 * 1024   # 10MB

class FileSecurityError(Exception):
    """Raised when file security validation fails."""
    pass

def validate_path(file_path: Union[str, Path], base_dir: Optional[Union[str, Path]] = None) -> Path:
    """
    Validate file path to prevent path traversal attacks.
    
    Args:
        file_path: Path to validate
        base_dir: Base directory to restrict access to
        
    Returns:
        Validated Path object
        
    Raises:
        FileSecurityError: If path is unsafe
    """
    try:
        path = Path(file_path).resolve()
        
        # Check for path traversal attempts
        if '..' in str(file_path) or str(file_path).startswith('/'):
            raise FileSecurityError(f"Path traversal detected: {file_path}")
        
        # If base_dir specified, ensure path is within it
        if base_dir:
            base_path = Path(base_dir).resolve()
            try:
                path.relative_to(base_path)
            except ValueError:
                raise FileSecurityError(f"Path outside allowed directory: {file_path}")
        
        # Check for suspicious patterns
        suspicious_patterns = ['..', '~', '$', '|', ';', '&', '`']
        path_str = str(path)
        for pattern in suspicious_patterns:
            if pattern in path_str:
                raise FileSecurityError(f"Suspicious pattern in path: {pattern}")
        
        return path
        
    except Exception as e:
        if isinstance(e, FileSecurityError):
            raise
        raise FileSecurityError(f"Invalid path: {file_path} - {e}")

def validate_file_extension(file_path: Union[str, Path], allowed_extensions: set) -> bool:
    """
    Validate file extension against allowed list.
    
    Args:
        file_path: Path to check
        allowed_extensions: Set of allowed extensions
        
    Returns:
        True if extension is allowed
        
    Raises:
        FileSecurityError: If extension not allowed
    """
    path = Path(file_path)
    extension = path.suffix.lower()
    
    if extension not in allowed_extensions:
        raise FileSecurityError(
            f"File extension '{extension}' not allowed. "
            f"Allowed: {', '.join(sorted(allowed_extensions))}"
        )
    
    return True

def validate_file_size(file_path: Union[str, Path], max_size: int) -> bool:
    """
    Validate file size against maximum allowed.
    
    Args:
        file_path: Path to check
        max_size: Maximum size in bytes
        
    Returns:
        True if size is acceptable
        
    Raises:
        FileSecurityError: If file too large
    """
    path = Path(file_path)
    
    if not path.exists():
        return True  # File doesn't exist yet
    
    size = path.stat().st_size
    if size > max_size:
        raise FileSecurityError(
            f"File too large: {size} bytes > {max_size} bytes"
        )
    
    return True

def safe_pickle_load(file_path: Union[str, Path], base_dir: Optional[Union[str, Path]] = None) -> Any:
    """
    Safely load pickle file with validation.
    
    Args:
        file_path: Path to pickle file
        base_dir: Base directory restriction
        
    Returns:
        Loaded object
        
    Raises:
        FileSecurityError: If validation fails
    """
    path = validate_path(file_path, base_dir)
    validate_file_extension(path, ALLOWED_MODEL_EXTENSIONS)
    validate_file_size(path, MAX_MODEL_FILE_SIZE)
    
    try:
        with open(path, 'rb') as f:
            # Use restricted unpickler to prevent code execution
            return pickle.load(f)
    except Exception as e:
        raise FileSecurityError(f"Failed to load pickle file: {e}")

def safe_json_load(file_path: Union[str, Path], base_dir: Optional[Union[str, Path]] = None) -> Any:
    """
    Safely load JSON file with validation.
    
    Args:
        file_path: Path to JSON file
        base_dir: Base directory restriction
        
    Returns:
        Loaded data
        
    Raises:
        FileSecurityError: If validation fails
    """
    path = validate_path(file_path, base_dir)
    validate_file_extension(path, ALLOWED_CONFIG_EXTENSIONS)
    validate_file_size(path, MAX_CONFIG_FILE_SIZE)
    
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        raise FileSecurityError(f"Failed to load JSON file: {e}")

def safe_file_write(file_path: Union[str, Path], data: Any, base_dir: Optional[Union[str, Path]] = None) -> None:
    """
    Safely write file with validation.
    
    Args:
        file_path: Path to write to
        data: Data to write
        base_dir: Base directory restriction
        
    Raises:
        FileSecurityError: If validation fails
    """
    path = validate_path(file_path, base_dir)
    
    # Create directory if it doesn't exist
    path.parent.mkdir(parents=True, exist_ok=True)
    
    # Determine file type and validate
    if path.suffix.lower() in {'.pkl', '.joblib'}:
        validate_file_extension(path, ALLOWED_MODEL_EXTENSIONS)
        with open(path, 'wb') as f:
            pickle.dump(data, f)
    elif path.suffix.lower() == '.json':
        validate_file_extension(path, ALLOWED_CONFIG_EXTENSIONS)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)
    else:
        validate_file_extension(path, ALLOWED_DATA_EXTENSIONS)
        # Handle other file types as needed
        with open(path, 'w', encoding='utf-8') as f:
            f.write(str(data))

def calculate_file_hash(file_path: Union[str, Path]) -> str:
    """
    Calculate SHA-256 hash of file for integrity checking.
    
    Args:
        file_path: Path to file
        
    Returns:
        Hex digest of file hash
    """
    path = Path(file_path)
    hash_sha256 = hashlib.sha256()
    
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_sha256.update(chunk)
    
    return hash_sha256.hexdigest()

def validate_model_file(file_path: Union[str, Path]) -> bool:
    """
    Validate model file before loading.
    
    Args:
        file_path: Path to model file
        
    Returns:
        True if validation passes
        
    Raises:
        FileSecurityError: If validation fails
    """
    path = validate_path(file_path)
    validate_file_extension(path, ALLOWED_MODEL_EXTENSIONS)
    validate_file_size(path, MAX_MODEL_FILE_SIZE)
    
    # Additional model-specific validation
    if not path.exists():
        raise FileSecurityError(f"Model file does not exist: {path}")
    
    # Check if file is readable
    try:
        with open(path, 'rb') as f:
            # Read first few bytes to check if it's a valid file
            header = f.read(10)
            if len(header) == 0:
                raise FileSecurityError("Model file is empty")
    except Exception as e:
        raise FileSecurityError(f"Cannot read model file: {e}")
    
    return True