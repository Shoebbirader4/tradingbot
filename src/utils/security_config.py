"""
Security configuration and constants for the trading system.
"""

import os
from typing import Dict, List, Set
from pathlib import Path

# File Security Settings
MAX_FILE_SIZES = {
    'data': 1024 * 1024 * 1024,      # 1GB for data files
    'model': 512 * 1024 * 1024,      # 512MB for model files
    'config': 10 * 1024 * 1024,      # 10MB for config files
    'log': 100 * 1024 * 1024,        # 100MB for log files
}

ALLOWED_EXTENSIONS = {
    'data': {'.csv', '.json', '.parquet', '.h5', '.feather'},
    'model': {'.pkl', '.joblib', '.pt', '.pth', '.h5', '.onnx'},
    'config': {'.json', '.yaml', '.yml', '.toml', '.ini'},
    'script': {'.py'},
    'log': {'.log', '.txt'},
}

# Directory Security
ALLOWED_BASE_DIRS = {
    'data',
    'models', 
    'logs',
    'outputs',
    'temp',
    'cache'
}

RESTRICTED_PATHS = {
    '/',
    '/etc',
    '/usr',
    '/bin',
    '/sbin',
    '/var',
    '/tmp',
    '/home',
    'C:\\Windows',
    'C:\\Program Files',
    'C:\\Users',
}

# API Security Settings
API_RATE_LIMITS = {
    'default': {'requests': 100, 'period': 60},      # 100 requests per minute
    'data_fetch': {'requests': 10, 'period': 60},    # 10 data requests per minute
    'trading': {'requests': 5, 'period': 60},        # 5 trading requests per minute
    'auth': {'requests': 3, 'period': 300},          # 3 auth attempts per 5 minutes
}

# Authentication Settings
AUTH_SETTINGS = {
    'token_expiry': 3600,           # 1 hour
    'refresh_threshold': 300,       # 5 minutes before expiry
    'max_failed_attempts': 5,       # Lock after 5 failed attempts
    'lockout_duration': 900,        # 15 minutes lockout
    'password_min_length': 12,
    'require_special_chars': True,
}

# Data Validation Limits
DATA_LIMITS = {
    'max_rows': 1000000,           # 1M rows per dataset
    'max_columns': 1000,           # 1K columns per dataset
    'max_memory_mb': 2048,         # 2GB memory limit
    'max_string_length': 10000,    # 10K characters per string
    'max_array_size': 100000,      # 100K elements per array
}

# Numerical Safety Ranges
SAFE_RANGES = {
    'price': (0.0, 1e12),
    'volume': (0.0, 1e15),
    'percentage': (-100.0, 1000.0),
    'risk_percentage': (0.001, 50.0),
    'capital': (1.0, 1e12),
    'leverage': (1.0, 100.0),
    'days': (1, 3650),
    'epochs': (1, 10000),
    'batch_size': (1, 10000),
    'learning_rate': (1e-8, 1.0),
}

# Exchange Security Settings
EXCHANGE_SETTINGS = {
    'connection_timeout': 30,
    'read_timeout': 60,
    'max_retries': 3,
    'backoff_factor': 2,
    'max_backoff': 60,
    'health_check_interval': 300,
    'max_connection_attempts': 5,
}

# Model Security Settings
MODEL_SETTINGS = {
    'max_model_size_mb': 512,
    'allowed_model_types': {'xgboost', 'sklearn', 'pytorch', 'tensorflow'},
    'pickle_protocol_version': 4,
    'verify_model_integrity': True,
    'sandbox_model_loading': True,
}

# Logging Security Settings
LOGGING_SETTINGS = {
    'max_log_size_mb': 100,
    'max_log_files': 10,
    'log_rotation_interval': 'daily',
    'sensitive_fields': {
        'password', 'secret', 'key', 'token', 'credential',
        'apiKey', 'privateKey', 'passphrase'
    },
    'log_levels': {
        'production': 'WARNING',
        'development': 'DEBUG',
        'testing': 'INFO'
    }
}

# Network Security Settings
NETWORK_SETTINGS = {
    'allowed_hosts': {
        'api.binance.com',
        'api.coinbase.com', 
        'api.kraken.com',
        'api.bitfinex.com',
        'localhost',
        '127.0.0.1'
    },
    'blocked_ips': set(),
    'use_ssl': True,
    'verify_ssl': True,
    'user_agent': 'StrumindTrader/1.0',
}

# Environment Security
ENVIRONMENT_SETTINGS = {
    'required_env_vars': {
        'STRUMIND_ENV',  # production, development, testing
    },
    'optional_env_vars': {
        'EXCHANGE_API_KEY',
        'EXCHANGE_SECRET',
        'DATABASE_URL',
        'REDIS_URL',
        'LOG_LEVEL',
    },
    'sensitive_env_vars': {
        'EXCHANGE_API_KEY',
        'EXCHANGE_SECRET', 
        'DATABASE_PASSWORD',
        'JWT_SECRET',
        'ENCRYPTION_KEY',
    }
}

class SecurityConfig:
    """Security configuration manager."""
    
    def __init__(self, environment: str = None):
        """Initialize security configuration.
        
        Args:
            environment: Environment name (production, development, testing)
        """
        self.environment = environment or os.getenv('STRUMIND_ENV', 'development')
        self._load_environment_config()
    
    def _load_environment_config(self):
        """Load environment-specific security settings."""
        if self.environment == 'production':
            self._apply_production_settings()
        elif self.environment == 'testing':
            self._apply_testing_settings()
        else:
            self._apply_development_settings()
    
    def _apply_production_settings(self):
        """Apply strict security settings for production."""
        # Stricter rate limits
        API_RATE_LIMITS['default']['requests'] = 50
        API_RATE_LIMITS['trading']['requests'] = 3
        
        # Stricter data limits
        DATA_LIMITS['max_rows'] = 500000
        DATA_LIMITS['max_memory_mb'] = 1024
        
        # Enhanced authentication
        AUTH_SETTINGS['token_expiry'] = 1800  # 30 minutes
        AUTH_SETTINGS['max_failed_attempts'] = 3
        
        # Stricter file limits
        MAX_FILE_SIZES['data'] = 512 * 1024 * 1024  # 512MB
        
    def _apply_testing_settings(self):
        """Apply relaxed settings for testing."""
        # More lenient rate limits
        API_RATE_LIMITS['default']['requests'] = 1000
        
        # Smaller data limits for faster tests
        DATA_LIMITS['max_rows'] = 10000
        DATA_LIMITS['max_memory_mb'] = 256
        
        # Shorter timeouts for faster tests
        EXCHANGE_SETTINGS['connection_timeout'] = 5
        EXCHANGE_SETTINGS['read_timeout'] = 10
        
    def _apply_development_settings(self):
        """Apply balanced settings for development."""
        # Standard settings (already defined above)
        pass
    
    def get_file_size_limit(self, file_type: str) -> int:
        """Get file size limit for given type."""
        return MAX_FILE_SIZES.get(file_type, MAX_FILE_SIZES['data'])
    
    def get_allowed_extensions(self, file_type: str) -> Set[str]:
        """Get allowed extensions for given file type."""
        return ALLOWED_EXTENSIONS.get(file_type, set())
    
    def get_rate_limit(self, endpoint: str) -> Dict[str, int]:
        """Get rate limit for given endpoint."""
        return API_RATE_LIMITS.get(endpoint, API_RATE_LIMITS['default'])
    
    def is_path_allowed(self, path: Path) -> bool:
        """Check if path is in allowed directories."""
        path_str = str(path.resolve())
        
        # Check against restricted paths
        for restricted in RESTRICTED_PATHS:
            if path_str.startswith(restricted):
                return False
        
        # Check if in allowed base directories
        try:
            relative_path = path.relative_to(Path.cwd())
            base_dir = relative_path.parts[0] if relative_path.parts else ''
            return base_dir in ALLOWED_BASE_DIRS
        except ValueError:
            # Path is outside current directory
            return False
    
    def validate_environment(self) -> List[str]:
        """Validate environment configuration and return issues."""
        issues = []
        
        # Check required environment variables
        for var in ENVIRONMENT_SETTINGS['required_env_vars']:
            if not os.getenv(var):
                issues.append(f"Missing required environment variable: {var}")
        
        # Check sensitive variables are not logged
        for var in ENVIRONMENT_SETTINGS['sensitive_env_vars']:
            if os.getenv(var) and len(os.getenv(var)) < 10:
                issues.append(f"Suspicious short value for sensitive variable: {var}")
        
        # Check file permissions
        for base_dir in ALLOWED_BASE_DIRS:
            dir_path = Path(base_dir)
            if dir_path.exists():
                if not os.access(dir_path, os.R_OK | os.W_OK):
                    issues.append(f"Insufficient permissions for directory: {base_dir}")
        
        return issues
    
    def get_security_headers(self) -> Dict[str, str]:
        """Get security headers for HTTP requests."""
        return {
            'User-Agent': NETWORK_SETTINGS['user_agent'],
            'Accept': 'application/json',
            'Content-Type': 'application/json',
            'X-Requested-With': 'StrumindTrader',
        }
    
    def sanitize_log_data(self, data: Dict) -> Dict:
        """Remove sensitive data from log entries."""
        sanitized = data.copy()
        
        for key in list(sanitized.keys()):
            if any(sensitive in key.lower() for sensitive in LOGGING_SETTINGS['sensitive_fields']):
                sanitized[key] = '[REDACTED]'
        
        return sanitized

# Global security configuration instance
security_config = SecurityConfig()

def get_security_config() -> SecurityConfig:
    """Get global security configuration instance."""
    return security_config