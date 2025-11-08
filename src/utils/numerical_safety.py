"""
Numerical safety utilities for preventing division by zero, overflow, and other numerical issues.
"""

import numpy as np
import math
from typing import Union, Optional, Any
import logging

logger = logging.getLogger(__name__)

# Constants for numerical safety
EPSILON = 1e-12  # Very small number to prevent division by zero
MAX_SAFE_VALUE = 1e15  # Maximum safe value to prevent overflow
MIN_SAFE_VALUE = -1e15  # Minimum safe value to prevent underflow
MAX_PERCENTAGE = 1000.0  # Maximum percentage (1000%)
MIN_PERCENTAGE = -100.0  # Minimum percentage (-100%)

def safe_divide(numerator: Union[float, int], 
                denominator: Union[float, int], 
                default: float = 0.0,
                epsilon: float = EPSILON) -> float:
    """Safely divide two numbers, preventing division by zero.
    
    Args:
        numerator: The numerator
        denominator: The denominator
        default: Value to return if division is unsafe
        epsilon: Minimum value for denominator to be considered non-zero
        
    Returns:
        Safe division result or default value
    """
    try:
        # Validate inputs
        if not isinstance(numerator, (int, float)) or not np.isfinite(numerator):
            logger.debug(f"Invalid numerator: {numerator}, returning default")
            return default
        
        if not isinstance(denominator, (int, float)) or not np.isfinite(denominator):
            logger.debug(f"Invalid denominator: {denominator}, returning default")
            return default
        
        # Check for division by zero or very small denominator
        if abs(denominator) < epsilon:
            logger.debug(f"Denominator too small: {denominator}, returning default")
            return default
        
        # Perform division
        result = numerator / denominator
        
        # Check for overflow/underflow
        if not np.isfinite(result):
            logger.warning(f"Division resulted in non-finite value: {numerator}/{denominator}")
            return default
        
        # Clamp to safe range
        if abs(result) > MAX_SAFE_VALUE:
            logger.warning(f"Division result too large: {result}, clamping")
            return math.copysign(MAX_SAFE_VALUE, result)
        
        return float(result)
        
    except Exception as e:
        logger.error(f"Error in safe_divide({numerator}, {denominator}): {e}")
        return default

def safe_percentage(value: Union[float, int], 
                   base: Union[float, int], 
                   default: float = 0.0) -> float:
    """Safely calculate percentage change.
    
    Args:
        value: Current value
        base: Base value
        default: Default value if calculation fails
        
    Returns:
        Percentage change or default
    """
    try:
        if not isinstance(value, (int, float)) or not isinstance(base, (int, float)):
            return default
        
        if not np.isfinite(value) or not np.isfinite(base):
            return default
        
        if abs(base) < EPSILON:
            # Handle zero base case
            if abs(value) < EPSILON:
                return 0.0  # 0% change from 0 to 0
            else:
                # Infinite percentage change, return max/min
                return MAX_PERCENTAGE if value > 0 else MIN_PERCENTAGE
        
        percentage = ((value - base) / base) * 100
        
        # Clamp to reasonable percentage range
        return np.clip(percentage, MIN_PERCENTAGE, MAX_PERCENTAGE)
        
    except Exception as e:
        logger.error(f"Error calculating percentage: {e}")
        return default

def safe_ratio(numerator: Union[float, int], 
               denominator: Union[float, int], 
               default: float = 1.0) -> float:
    """Safely calculate ratio between two values.
    
    Args:
        numerator: Numerator value
        denominator: Denominator value  
        default: Default ratio if calculation fails
        
    Returns:
        Safe ratio or default
    """
    return safe_divide(numerator, denominator, default)

def safe_average(values: list, default: float = 0.0) -> float:
    """Safely calculate average of a list of values.
    
    Args:
        values: List of numeric values
        default: Default value if calculation fails
        
    Returns:
        Safe average or default
    """
    try:
        if not values:
            return default
        
        # Filter valid values
        valid_values = []
        for v in values:
            if isinstance(v, (int, float)) and np.isfinite(v):
                valid_values.append(v)
        
        if not valid_values:
            return default
        
        avg = sum(valid_values) / len(valid_values)
        
        if not np.isfinite(avg):
            return default
        
        return float(avg)
        
    except Exception as e:
        logger.error(f"Error calculating safe average: {e}")
        return default

def safe_sum(values: list, default: float = 0.0) -> float:
    """Safely sum a list of values.
    
    Args:
        values: List of numeric values
        default: Default value if calculation fails
        
    Returns:
        Safe sum or default
    """
    try:
        if not values:
            return default
        
        total = 0.0
        for v in values:
            if isinstance(v, (int, float)) and np.isfinite(v):
                total += v
        
        if not np.isfinite(total):
            return default
        
        return float(total)
        
    except Exception as e:
        logger.error(f"Error calculating safe sum: {e}")
        return default

def safe_sqrt(value: Union[float, int], default: float = 0.0) -> float:
    """Safely calculate square root.
    
    Args:
        value: Input value
        default: Default value if calculation fails
        
    Returns:
        Safe square root or default
    """
    try:
        if not isinstance(value, (int, float)) or not np.isfinite(value):
            return default
        
        if value < 0:
            logger.debug(f"Negative value for sqrt: {value}, returning default")
            return default
        
        result = math.sqrt(value)
        
        if not np.isfinite(result):
            return default
        
        return float(result)
        
    except Exception as e:
        logger.error(f"Error calculating sqrt({value}): {e}")
        return default

def safe_log(value: Union[float, int], 
             base: Optional[Union[float, int]] = None, 
             default: float = 0.0) -> float:
    """Safely calculate logarithm.
    
    Args:
        value: Input value
        base: Logarithm base (natural log if None)
        default: Default value if calculation fails
        
    Returns:
        Safe logarithm or default
    """
    try:
        if not isinstance(value, (int, float)) or not np.isfinite(value):
            return default
        
        if value <= 0:
            logger.debug(f"Non-positive value for log: {value}, returning default")
            return default
        
        if base is None:
            result = math.log(value)
        else:
            if not isinstance(base, (int, float)) or base <= 0 or base == 1:
                logger.debug(f"Invalid log base: {base}, using natural log")
                result = math.log(value)
            else:
                result = math.log(value, base)
        
        if not np.isfinite(result):
            return default
        
        return float(result)
        
    except Exception as e:
        logger.error(f"Error calculating log({value}, {base}): {e}")
        return default

def safe_power(base: Union[float, int], 
               exponent: Union[float, int], 
               default: float = 1.0) -> float:
    """Safely calculate power (base^exponent).
    
    Args:
        base: Base value
        exponent: Exponent value
        default: Default value if calculation fails
        
    Returns:
        Safe power or default
    """
    try:
        if not isinstance(base, (int, float)) or not isinstance(exponent, (int, float)):
            return default
        
        if not np.isfinite(base) or not np.isfinite(exponent):
            return default
        
        # Handle special cases
        if base == 0 and exponent < 0:
            logger.debug("0^negative_exponent is undefined, returning default")
            return default
        
        if base < 0 and not isinstance(exponent, int):
            logger.debug("Negative base with non-integer exponent, returning default")
            return default
        
        result = math.pow(base, exponent)
        
        if not np.isfinite(result):
            return default
        
        # Check for overflow
        if abs(result) > MAX_SAFE_VALUE:
            logger.warning(f"Power result too large: {base}^{exponent}, returning clamped value")
            return math.copysign(MAX_SAFE_VALUE, result)
        
        return float(result)
        
    except Exception as e:
        logger.error(f"Error calculating {base}^{exponent}: {e}")
        return default

def clamp_value(value: Union[float, int], 
                min_val: Union[float, int] = MIN_SAFE_VALUE, 
                max_val: Union[float, int] = MAX_SAFE_VALUE) -> float:
    """Clamp value to safe range.
    
    Args:
        value: Input value
        min_val: Minimum allowed value
        max_val: Maximum allowed value
        
    Returns:
        Clamped value
    """
    try:
        if not isinstance(value, (int, float)) or not np.isfinite(value):
            return 0.0
        
        return float(np.clip(value, min_val, max_val))
        
    except Exception as e:
        logger.error(f"Error clamping value {value}: {e}")
        return 0.0

def is_safe_number(value: Any) -> bool:
    """Check if a value is a safe finite number.
    
    Args:
        value: Value to check
        
    Returns:
        True if value is a safe finite number
    """
    try:
        return (isinstance(value, (int, float)) and 
                np.isfinite(value) and 
                MIN_SAFE_VALUE <= value <= MAX_SAFE_VALUE)
    except Exception:
        return False

def safe_annualize_return(period_return: float, 
                         periods_per_year: float, 
                         default: float = 0.0) -> float:
    """Safely annualize a period return.
    
    Args:
        period_return: Return for the period (as decimal, e.g., 0.1 for 10%)
        periods_per_year: Number of periods per year
        default: Default value if calculation fails
        
    Returns:
        Annualized return or default
    """
    try:
        if not is_safe_number(period_return) or not is_safe_number(periods_per_year):
            return default
        
        if periods_per_year <= 0:
            return default
        
        # For very small returns, use linear approximation to avoid numerical issues
        if abs(period_return) < 0.001:  # Less than 0.1%
            return period_return * periods_per_year
        
        # Use compound formula: (1 + r)^n - 1
        compound_factor = safe_power(1 + period_return, periods_per_year, 1.0)
        annualized = compound_factor - 1
        
        # Clamp to reasonable range
        return np.clip(annualized, -0.99, 100.0)  # -99% to 10,000%
        
    except Exception as e:
        logger.error(f"Error annualizing return: {e}")
        return default

def safe_sharpe_ratio(returns: list, 
                     risk_free_rate: float = 0.0, 
                     periods_per_year: float = 252.0) -> float:
    """Safely calculate Sharpe ratio.
    
    Args:
        returns: List of period returns
        risk_free_rate: Risk-free rate (annual)
        periods_per_year: Periods per year for annualization
        
    Returns:
        Sharpe ratio or 0.0 if calculation fails
    """
    try:
        if not returns or len(returns) < 2:
            return 0.0
        
        # Filter valid returns
        valid_returns = [r for r in returns if is_safe_number(r)]
        
        if len(valid_returns) < 2:
            return 0.0
        
        # Calculate statistics
        mean_return = safe_average(valid_returns, 0.0)
        
        # Calculate standard deviation safely
        if len(valid_returns) < 2:
            return 0.0
        
        variance = safe_average([(r - mean_return) ** 2 for r in valid_returns], 0.0)
        std_dev = safe_sqrt(variance, 0.0)
        
        if std_dev == 0.0:
            return 0.0
        
        # Convert risk-free rate to period rate
        period_risk_free = safe_divide(risk_free_rate, periods_per_year, 0.0)
        
        # Calculate excess return
        excess_return = mean_return - period_risk_free
        
        # Calculate Sharpe ratio
        sharpe = safe_divide(excess_return, std_dev, 0.0)
        
        # Annualize
        annualized_sharpe = sharpe * safe_sqrt(periods_per_year, 1.0)
        
        # Clamp to reasonable range
        return np.clip(annualized_sharpe, -10.0, 10.0)
        
    except Exception as e:
        logger.error(f"Error calculating Sharpe ratio: {e}")
        return 0.0