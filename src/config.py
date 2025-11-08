"""
Configuration management for Strumind Trader with enhanced security.
Loads settings from environment variables with sensible defaults and validation.
"""

import os
from typing import Optional, Dict, Any, List
from dotenv import load_dotenv
import logging
import re
from pathlib import Path

# Load environment variables from .env file
load_dotenv()

try:
    from .utils.input_validation import validate_numerical_input, sanitize_string_input, ValidationError
    from .utils.security_config import security_config, SAFE_RANGES
except ImportError:
    # Fallback for standalone execution
    class ValidationError(Exception): pass
    
    def validate_numerical_input(v, n, **kwargs): return float(v)
    def sanitize_string_input(s, **kwargs): return str(s)
    
    SAFE_RANGES = {
        'risk_percentage': (0.001, 50.0),
        'capital': (1.0, 1e12),
    }
    
    class MockSecurityConfig:
        def sanitize_log_data(self, data): return data
        def validate_environment(self): return []
    
    security_config = MockSecurityConfig()

logger = logging.getLogger(__name__)


class Config:
    """Centralized configuration class with enhanced security validation."""
    
    def __init__(self):
        """Initialize configuration with validation."""
        self._validation_errors = []
        self._security_warnings = []
        self._load_and_validate_config()
    
    def _load_and_validate_config(self):
        """Load and validate all configuration parameters."""
        try:
            # Exchange settings with validation
            self.EXCHANGE_API_KEY = self._validate_api_key(os.getenv('EXCHANGE_API_KEY', ''))
            self.EXCHANGE_SECRET = self._validate_api_secret(os.getenv('EXCHANGE_SECRET', ''))
            self.EXCHANGE_TESTNET = self._validate_boolean(os.getenv('EXCHANGE_TESTNET', 'true'))
            self.EXCHANGE_SANDBOX = self._validate_boolean(os.getenv('EXCHANGE_SANDBOX', 'true'))
            
            # Trading parameters with validation
            self.RISK_PER_TRADE = self._validate_risk_parameter(os.getenv('RISK_PER_TRADE', '0.01'))
            self.MAX_DRAWDOWN = self._validate_risk_parameter(os.getenv('MAX_DRAWDOWN', '0.10'))
            self.MAX_POSITIONS = self._validate_integer(os.getenv('MAX_POSITIONS', '3'), 'max_positions', 1, 20)
            self.STOP_LOSS_ATR_MULTIPLIER = self._validate_float(os.getenv('STOP_LOSS_ATR_MULTIPLIER', '2.0'), 'multiplier', 0.1, 10.0)
            self.TAKE_PROFIT_ATR_MULTIPLIER = self._validate_float(os.getenv('TAKE_PROFIT_ATR_MULTIPLIER', '3.0'), 'multiplier', 0.1, 10.0)
            
            # Model parameters with validation
            self.PREDICTION_THRESHOLD = self._validate_float(os.getenv('PREDICTION_THRESHOLD', '0.6'), 'threshold', 0.0, 1.0)
            self.TARGET_RETURN_THRESHOLD = self._validate_float(os.getenv('TARGET_RETURN_THRESHOLD', '0.002'), 'threshold', 0.0, 1.0)
            self.LOOKBACK_WINDOW = self._validate_integer(os.getenv('LOOKBACK_WINDOW', '60'), 'window', 1, 1000)
            self.TARGET_HORIZON = self._validate_integer(os.getenv('TARGET_HORIZON', '5'), 'horizon', 1, 100)
            
            # Data settings with validation
            self.DEFAULT_SYMBOL = self._validate_symbol(os.getenv('DEFAULT_SYMBOL', 'BTC/USDT'))
            self.DEFAULT_TIMEFRAME = self._validate_timeframe(os.getenv('DEFAULT_TIMEFRAME', '5m'))
            self.DATA_PATH = self._validate_path(os.getenv('DATA_PATH', 'data/'))
            
            # Monitoring with validation
            self.PROMETHEUS_PORT = self._validate_port(os.getenv('PROMETHEUS_PORT', '8000'))
            self.LOG_LEVEL = self._validate_log_level(os.getenv('LOG_LEVEL', 'INFO'))
            self.METRICS_ENABLED = self._validate_boolean(os.getenv('METRICS_ENABLED', 'true'))
            
            # API Security with validation
            self.API_KEY = self._validate_api_key(os.getenv('API_KEY', ''))
            self.API_SECRET = self._validate_api_secret(os.getenv('API_SECRET', ''))
            self.API_PORT = self._validate_port(os.getenv('API_PORT', '8001'))
            
            # Additional settings
            self.METRICS_AUTO_START = self._validate_boolean(os.getenv('METRICS_AUTO_START', 'false'))
            self.TRANSACTION_COST = self._validate_float(os.getenv('TRANSACTION_COST', '0.001'), 'cost', 0.0, 0.1)
            self.SLIPPAGE = self._validate_float(os.getenv('SLIPPAGE', '0.0005'), 'slippage', 0.0, 0.1)
            self.INITIAL_CAPITAL = self._validate_capital(os.getenv('INITIAL_CAPITAL', '10000.0'))
            self.ENABLE_ORDERBOOK_FEATURES = self._validate_boolean(os.getenv('ENABLE_ORDERBOOK_FEATURES', 'false'))
            
        except Exception as e:
            logger.error(f"Configuration loading failed: {e}")
            self._validation_errors.append(f"Configuration loading error: {e}")
    
    def _validate_api_key(self, value: str) -> str:
        """Validate API key format and security."""
        if not value:
            return ''
        
        # Basic format validation
        if len(value) < 10:
            self._security_warnings.append("API key is suspiciously short")
        
        if len(value) > 200:
            self._validation_errors.append("API key is too long")
            return ''
        
        # Check for obvious test patterns
        test_patterns = ['test', 'demo', 'fake', 'sample', '123456']
        for pattern in test_patterns:
            if pattern.lower() in value.lower():
                self._security_warnings.append(f"API key contains test pattern: {pattern}")
        
        # Sanitize for logging
        return sanitize_string_input(value, max_length=200)
    
    def _validate_api_secret(self, value: str) -> str:
        """Validate API secret format and security."""
        if not value:
            return ''
        
        # Similar validation to API key
        if len(value) < 10:
            self._security_warnings.append("API secret is suspiciously short")
        
        if len(value) > 500:
            self._validation_errors.append("API secret is too long")
            return ''
        
        return sanitize_string_input(value, max_length=500)
    
    def _validate_boolean(self, value: str) -> bool:
        """Validate boolean configuration value."""
        if isinstance(value, bool):
            return value
        
        if isinstance(value, str):
            return value.lower() in ('true', '1', 'yes', 'on')
        
        return bool(value)
    
    def _validate_risk_parameter(self, value: str) -> float:
        """Validate risk-related parameters."""
        try:
            float_val = validate_numerical_input(value, 'risk_percentage')
            
            # Additional risk-specific validation
            if float_val <= 0:
                self._validation_errors.append("Risk parameters must be positive")
                return 0.01  # Safe default
            
            if float_val > 0.5:  # 50% risk is extremely high
                self._security_warnings.append(f"Very high risk parameter: {float_val}")
            
            return float_val
            
        except ValidationError as e:
            self._validation_errors.append(f"Invalid risk parameter: {e}")
            return 0.01  # Safe default
    
    def _validate_integer(self, value: str, param_name: str, min_val: int, max_val: int) -> int:
        """Validate integer configuration parameter."""
        try:
            int_val = int(validate_numerical_input(value, param_name, min_val=min_val, max_val=max_val))
            return int_val
        except (ValidationError, ValueError) as e:
            self._validation_errors.append(f"Invalid {param_name}: {e}")
            return max(min_val, 1)  # Safe default
    
    def _validate_float(self, value: str, param_name: str, min_val: float, max_val: float) -> float:
        """Validate float configuration parameter."""
        try:
            float_val = validate_numerical_input(value, param_name, min_val=min_val, max_val=max_val)
            return float_val
        except ValidationError as e:
            self._validation_errors.append(f"Invalid {param_name}: {e}")
            return min_val  # Safe default
    
    def _validate_symbol(self, value: str) -> str:
        """Validate trading symbol format."""
        try:
            # Basic symbol validation
            symbol_pattern = re.compile(r'^[A-Z]{2,10}/[A-Z]{2,10}$')
            clean_value = value.strip().upper()
            
            if not symbol_pattern.match(clean_value):
                self._validation_errors.append(f"Invalid symbol format: {value}")
                return 'BTC/USDT'  # Safe default
            
            return clean_value
            
        except Exception as e:
            self._validation_errors.append(f"Symbol validation error: {e}")
            return 'BTC/USDT'
    
    def _validate_timeframe(self, value: str) -> str:
        """Validate timeframe format."""
        try:
            timeframe_pattern = re.compile(r'^[1-9]\d*[mhd]$|^1w$|^1M$')
            clean_value = value.strip().lower()
            
            if not timeframe_pattern.match(clean_value):
                self._validation_errors.append(f"Invalid timeframe format: {value}")
                return '5m'  # Safe default
            
            return clean_value
            
        except Exception as e:
            self._validation_errors.append(f"Timeframe validation error: {e}")
            return '5m'
    
    def _validate_path(self, value: str) -> str:
        """Validate file path for security."""
        try:
            path = Path(value)
            
            # Check for path traversal attempts
            if '..' in str(path) or str(path).startswith('/'):
                self._security_warnings.append(f"Suspicious path detected: {value}")
                return 'data/'  # Safe default
            
            # Ensure path is relative and safe
            safe_path = Path(value).resolve()
            return str(safe_path)
            
        except Exception as e:
            self._validation_errors.append(f"Path validation error: {e}")
            return 'data/'
    
    def _validate_port(self, value: str) -> int:
        """Validate port number."""
        try:
            port = int(value)
            
            if port < 1024 or port > 65535:
                self._validation_errors.append(f"Port out of safe range: {port}")
                return 8000  # Safe default
            
            return port
            
        except ValueError as e:
            self._validation_errors.append(f"Invalid port number: {e}")
            return 8000
    
    def _validate_log_level(self, value: str) -> str:
        """Validate logging level."""
        valid_levels = {'DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'}
        clean_value = value.upper()
        
        if clean_value not in valid_levels:
            self._validation_errors.append(f"Invalid log level: {value}")
            return 'INFO'  # Safe default
        
        return clean_value
    
    def _validate_capital(self, value: str) -> float:
        """Validate initial capital amount."""
        try:
            capital = validate_numerical_input(value, 'capital')
            
            if capital <= 0:
                self._validation_errors.append("Initial capital must be positive")
                return 10000.0  # Safe default
            
            if capital > 1e12:  # 1 trillion limit
                self._security_warnings.append(f"Very large capital amount: {capital}")
            
            return capital
            
        except ValidationError as e:
            self._validation_errors.append(f"Invalid capital amount: {e}")
            return 10000.0
    
    # Trading parameters
    RISK_PER_TRADE: float = float(os.getenv('RISK_PER_TRADE', '0.01'))
    MAX_DRAWDOWN: float = float(os.getenv('MAX_DRAWDOWN', '0.10'))
    MAX_POSITIONS: int = int(os.getenv('MAX_POSITIONS', '3'))
    STOP_LOSS_ATR_MULTIPLIER: float = float(os.getenv('STOP_LOSS_ATR_MULTIPLIER', '2.0'))
    TAKE_PROFIT_ATR_MULTIPLIER: float = float(os.getenv('TAKE_PROFIT_ATR_MULTIPLIER', '3.0'))
    
    # Model parameters
    PREDICTION_THRESHOLD: float = float(os.getenv('PREDICTION_THRESHOLD', '0.6'))
    TARGET_RETURN_THRESHOLD: float = float(os.getenv('TARGET_RETURN_THRESHOLD', '0.002'))
    LOOKBACK_WINDOW: int = int(os.getenv('LOOKBACK_WINDOW', '60'))
    TARGET_HORIZON: int = int(os.getenv('TARGET_HORIZON', '5'))
    
    # Data settings
    DEFAULT_SYMBOL: str = os.getenv('DEFAULT_SYMBOL', 'BTC/USDT')
    DEFAULT_TIMEFRAME: str = os.getenv('DEFAULT_TIMEFRAME', '5m')
    DATA_PATH: str = os.getenv('DATA_PATH', 'data/')
    
    # Monitoring
    PROMETHEUS_PORT: int = int(os.getenv('PROMETHEUS_PORT', '8000'))
    LOG_LEVEL: str = os.getenv('LOG_LEVEL', 'INFO')
    METRICS_ENABLED: bool = os.getenv('METRICS_ENABLED', 'true').lower() == 'true'
    
    # API Security
    API_KEY: str = os.getenv('API_KEY', '')
    API_SECRET: str = os.getenv('API_SECRET', '')
    API_PORT: int = int(os.getenv('API_PORT', '8001'))
    
    # Metrics System Control
    METRICS_AUTO_START: bool = os.getenv('METRICS_AUTO_START', 'false').lower() == 'true'
    
    # Backtesting
    TRANSACTION_COST: float = float(os.getenv('TRANSACTION_COST', '0.001'))
    SLIPPAGE: float = float(os.getenv('SLIPPAGE', '0.0005'))
    
    # Trading Capital
    INITIAL_CAPITAL: float = float(os.getenv('INITIAL_CAPITAL', '10000.0'))
    
    # Feature Engineering
    ENABLE_ORDERBOOK_FEATURES: bool = os.getenv('ENABLE_ORDERBOOK_FEATURES', 'false').lower() == 'true'
    
    def get_validation_errors(self) -> List[str]:
        """Get list of validation errors."""
        return self._validation_errors.copy()
    
    def get_security_warnings(self) -> List[str]:
        """Get list of security warnings."""
        return self._security_warnings.copy()
    
    def has_validation_errors(self) -> bool:
        """Check if there are any validation errors."""
        return len(self._validation_errors) > 0
    
    def has_security_warnings(self) -> bool:
        """Check if there are any security warnings."""
        return len(self._security_warnings) > 0
    
    def validate(self, require_api_keys: bool = True) -> bool:
        """Validate critical configuration parameters.
        
        Args:
            require_api_keys: Whether to require API keys for validation.
                            Set to False for testing, backtesting, or other non-live contexts.
        
        Returns:
            True if validation passes
            
        Raises:
            ValueError: If validation fails
        """
        # Check for existing validation errors
        if self._validation_errors:
            error_msg = "; ".join(self._validation_errors)
            raise ValueError(f"Configuration validation failed: {error_msg}")
        
        # Only validate API keys if explicitly required and not in testnet mode
        if require_api_keys and not self.EXCHANGE_TESTNET:
            if not self.EXCHANGE_API_KEY:
                raise ValueError("EXCHANGE_API_KEY required for live trading")
            
            if not self.EXCHANGE_SECRET:
                raise ValueError("EXCHANGE_SECRET required for live trading")
            
            # Additional API key security checks
            if len(self.EXCHANGE_API_KEY) < 20:
                raise ValueError("EXCHANGE_API_KEY appears to be invalid (too short)")
            
            if len(self.EXCHANGE_SECRET) < 20:
                raise ValueError("EXCHANGE_SECRET appears to be invalid (too short)")
        
        # Enhanced trading parameter validation
        if self.RISK_PER_TRADE <= 0 or self.RISK_PER_TRADE > 0.1:
            raise ValueError("RISK_PER_TRADE must be between 0 and 0.1")
            
        if self.MAX_DRAWDOWN <= 0 or self.MAX_DRAWDOWN > 0.5:
            raise ValueError("MAX_DRAWDOWN must be between 0 and 0.5")
        
        # Validate risk relationship
        if self.RISK_PER_TRADE * self.MAX_POSITIONS > self.MAX_DRAWDOWN:
            raise ValueError("Risk per trade * max positions exceeds max drawdown limit")
        
        # Validate model parameters
        if self.PREDICTION_THRESHOLD < 0.5 or self.PREDICTION_THRESHOLD > 1.0:
            raise ValueError("PREDICTION_THRESHOLD must be between 0.5 and 1.0")
        
        # Validate paths exist and are accessible
        data_path = Path(self.DATA_PATH)
        if not data_path.exists():
            try:
                data_path.mkdir(parents=True, exist_ok=True)
            except Exception as e:
                raise ValueError(f"Cannot create data directory: {e}")
        
        # Log security warnings if any
        if self._security_warnings:
            for warning in self._security_warnings:
                logger.warning(f"Security warning: {warning}")
        
        return True
    
    def validate_for_live_trading(self) -> bool:
        """Validate configuration specifically for live trading.
        
        This method enforces all validation rules including API key requirements.
        Use this before starting live trading operations.
        """
        return self.validate(require_api_keys=True)
    
    def validate_basic(self) -> bool:
        """Validate basic configuration without requiring API keys.
        
        This method only validates trading parameters, not API credentials.
        Safe to use in testing, backtesting, and development environments.
        """
        return self.validate(require_api_keys=False)
    
    @staticmethod
    def is_testing_environment() -> bool:
        """Detect if we're running in a testing environment."""
        import sys
        
        # Check for common testing indicators
        testing_indicators = [
            'pytest' in sys.modules,
            'unittest' in sys.modules,
            'test' in sys.argv[0] if sys.argv else False,
            os.getenv('CI') == 'true',  # Common CI environment variable
            os.getenv('TESTING') == 'true',
            os.getenv('PYTEST_CURRENT_TEST') is not None,
        ]
        
        return any(testing_indicators)
    
    def validate_for_context(self, context: str = "auto") -> bool:
        """Validate configuration based on the runtime context.
        
        Args:
            context: Runtime context. Options:
                   - "auto": Auto-detect based on environment
                   - "live": Live trading (requires API keys)
                   - "paper": Paper trading (basic validation only)
                   - "backtest": Backtesting (basic validation only)
                   - "test": Testing (basic validation only)
        
        Returns:
            True if validation passes
        """
        if context == "auto":
            # Auto-detect context
            if self.is_testing_environment():
                context = "test"
            elif self.EXCHANGE_TESTNET or self.EXCHANGE_SANDBOX:
                context = "paper"
            else:
                context = "live"
        
        if context in ["live"]:
            return self.validate_for_live_trading()
        else:
            return self.validate_basic()
    
    def get_exchange_config(self) -> dict:
        """Get exchange configuration dictionary with security enhancements."""
        config = {
            'apiKey': self.EXCHANGE_API_KEY,
            'secret': self.EXCHANGE_SECRET,
            'sandbox': self.EXCHANGE_SANDBOX,
            'enableRateLimit': True,
            'timeout': 30000,  # 30 second timeout
            'rateLimit': 100,  # Minimum 100ms between requests
            'options': {
                'defaultType': 'spot',  # Restrict to spot trading
                'adjustForTimeDifference': True,
                'recvWindow': 5000,  # 5 second receive window
            }
        }
        
        if self.EXCHANGE_TESTNET:
            config['urls'] = {
                'api': {
                    'public': 'https://testnet.binance.vision/api',
                    'private': 'https://testnet.binance.vision/api',
                }
            }
        
        return config
    
    def get_sanitized_config(self) -> Dict[str, Any]:
        """Get configuration with sensitive data removed for logging."""
        sanitized = {}
        
        for attr_name in dir(self):
            if not attr_name.startswith('_') and not callable(getattr(self, attr_name)):
                value = getattr(self, attr_name)
                
                # Sanitize sensitive fields
                if any(sensitive in attr_name.lower() for sensitive in ['key', 'secret', 'password', 'token']):
                    if value:
                        sanitized[attr_name] = '[REDACTED]'
                    else:
                        sanitized[attr_name] = '[NOT_SET]'
                else:
                    sanitized[attr_name] = value
        
        return security_config.sanitize_log_data(sanitized)
    
    def validate_environment_security(self) -> List[str]:
        """Validate environment security and return issues."""
        issues = []
        
        # Check for sensitive data in environment
        sensitive_vars = ['EXCHANGE_API_KEY', 'EXCHANGE_SECRET', 'API_KEY', 'API_SECRET']
        for var in sensitive_vars:
            value = os.getenv(var, '')
            if value and len(value) < 10:
                issues.append(f"Suspicious short value for {var}")
        
        # Check file permissions
        env_file = Path('.env')
        if env_file.exists():
            stat = env_file.stat()
            # Check if file is readable by others (Unix-like systems)
            if hasattr(stat, 'st_mode') and (stat.st_mode & 0o044):
                issues.append(".env file has overly permissive permissions")
        
        # Validate data directory security
        data_path = Path(self.DATA_PATH)
        if data_path.exists():
            if not os.access(data_path, os.R_OK | os.W_OK):
                issues.append(f"Insufficient permissions for data directory: {data_path}")
        
        return issues


# Global config instance
config = Config()

# Conditional validation on import - only validate basic parameters
# API key validation is deferred to when live trading is actually needed
try:
    config.validate_basic()
    
    # Log security warnings if any
    if config.has_security_warnings():
        for warning in config.get_security_warnings():
            logger.warning(f"Configuration security warning: {warning}")
    
    # Check environment security
    env_issues = config.validate_environment_security()
    for issue in env_issues:
        logger.warning(f"Environment security issue: {issue}")
        
except ValueError as e:
    logger.warning(f"Configuration validation warning: {e}")
    # Don't raise on import - let the application handle validation when needed
except Exception as e:
    logger.error(f"Configuration initialization error: {e}")
    # Create a minimal fallback config
    config = Config()