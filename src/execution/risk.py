"""
Risk management system for trading operations.
"""

import logging
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
from dataclasses import dataclass
import numpy as np

try:
    from ..config import config
except ImportError:
    # Fallback for direct execution
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).parent.parent))
    from config import config

logger = logging.getLogger(__name__)


def infer_periods_per_year_from_trades(trade_history: List[Dict], 
                                       default_frequency: str = 'daily') -> float:
    """Infer periods per year from trade frequency with comprehensive safety checks.
    
    Args:
        trade_history: List of trade dictionaries with 'exit_time' field
        default_frequency: Default frequency assumption ('daily', 'hourly', '4h', '1h', '15m', '5m', '1m')
        
    Returns:
        Number of periods per year for annualization
        
    Note:
        This function now uses more conservative bounds and better error handling
        to prevent unrealistic period estimates that could skew risk calculations.
    """
    # Define realistic frequency mappings with conservative bounds
    frequency_defaults = {
        'yearly': 1.0,
        'quarterly': 4.0,
        'monthly': 12.0,
        'weekly': 52.0,
        'daily': 252.0,      # Trading days per year
        '4h': 252.0 * 6,     # 6 periods per trading day
        '1h': 252.0 * 24,    # 24 periods per trading day (conservative)
        '30m': 252.0 * 48,   # 48 periods per trading day
        '15m': 252.0 * 96,   # 96 periods per trading day
        '5m': 252.0 * 288,   # 288 periods per trading day
        '1m': 252.0 * 1440   # 1440 periods per trading day
    }
    
    # Get default based on frequency
    default_periods = frequency_defaults.get(default_frequency, 252.0)
    
    # Early return for insufficient data
    if not trade_history or len(trade_history) < 3:  # Need at least 3 trades for reliable estimate
        logger.debug(f"Insufficient trade history ({len(trade_history) if trade_history else 0} trades), "
                    f"using {default_frequency} default: {default_periods}")
        return default_periods
    
    try:
        # Extract and validate exit times
        exit_times = []
        invalid_times = 0
        
        for i, trade in enumerate(trade_history):
            if 'exit_time' not in trade:
                invalid_times += 1
                continue
                
            exit_time = trade['exit_time']
            
            # Validate exit_time type and value
            if exit_time is None:
                invalid_times += 1
                continue
                
            # Convert to datetime if it's a string
            if isinstance(exit_time, str):
                try:
                    exit_time = datetime.fromisoformat(exit_time.replace('Z', '+00:00'))
                except (ValueError, AttributeError):
                    logger.warning(f"Invalid exit_time format in trade {i}: {exit_time}")
                    invalid_times += 1
                    continue
            
            # Ensure it's a datetime object
            if not isinstance(exit_time, datetime):
                logger.warning(f"exit_time is not datetime object in trade {i}: {type(exit_time)}")
                invalid_times += 1
                continue
                
            exit_times.append(exit_time)
        
        # Check if we have enough valid times after filtering
        if len(exit_times) < 3:
            logger.warning(f"Only {len(exit_times)} valid exit times found out of {len(trade_history)} trades "
                          f"({invalid_times} invalid). Using {default_frequency} default: {default_periods}")
            return default_periods
        
        # Sort times and calculate time differences with validation
        exit_times.sort()
        time_diffs_seconds = []
        
        for i in range(1, len(exit_times)):
            try:
                time_diff = exit_times[i] - exit_times[i-1]
                
                # Validate time difference
                if time_diff.total_seconds() <= 0:
                    logger.warning(f"Non-positive time difference found: {time_diff}")
                    continue
                
                # Check for unreasonably large gaps (more than 1 year)
                if time_diff.total_seconds() > 365.25 * 24 * 60 * 60:
                    logger.warning(f"Unreasonably large time gap found: {time_diff.days} days")
                    continue
                
                # Check for unreasonably small gaps (less than 1 second)
                if time_diff.total_seconds() < 1:
                    logger.warning(f"Unreasonably small time gap found: {time_diff.total_seconds()} seconds")
                    continue
                
                time_diffs_seconds.append(time_diff.total_seconds())
                
            except (AttributeError, TypeError, OverflowError) as e:
                logger.warning(f"Error calculating time difference at index {i}: {e}")
                continue
        
        # Check if we have enough valid time differences
        if len(time_diffs_seconds) < 2:
            logger.warning(f"Only {len(time_diffs_seconds)} valid time differences found. "
                          f"Using {default_frequency} default: {default_periods}")
            return default_periods
        
        # Use median to avoid outliers, with additional validation
        try:
            median_seconds = float(np.median(time_diffs_seconds))
            
            # Validate median result
            if not np.isfinite(median_seconds) or median_seconds <= 0:
                logger.warning(f"Invalid median time difference: {median_seconds}. "
                              f"Using {default_frequency} default: {default_periods}")
                return default_periods
            
        except (ValueError, TypeError) as e:
            logger.warning(f"Error calculating median time difference: {e}. "
                          f"Using {default_frequency} default: {default_periods}")
            return default_periods
        
        # Calculate periods per year with safety checks
        try:
            # Use trading year (252 days) for more conservative estimates
            seconds_per_trading_year = 252 * 24 * 60 * 60  # Trading year
            estimated_periods = seconds_per_trading_year / median_seconds
            
            # Validate calculation result
            if not np.isfinite(estimated_periods) or estimated_periods <= 0:
                logger.warning(f"Invalid estimated periods: {estimated_periods}. "
                              f"Using {default_frequency} default: {default_periods}")
                return default_periods
            
        except (ZeroDivisionError, OverflowError, ValueError) as e:
            logger.warning(f"Error calculating estimated periods: {e}. "
                          f"Using {default_frequency} default: {default_periods}")
            return default_periods
        
        # Apply conservative and realistic bounds
        # Lower bound: Weekly frequency (52 periods/year)
        # Upper bound: 1-minute frequency during trading hours (252 * 1440 = 362,880 periods/year)
        min_periods = 52.0          # Weekly
        max_periods = 252.0 * 1440  # 1-minute during trading days
        
        # Additional sanity checks based on common trading frequencies
        if estimated_periods > max_periods:
            logger.warning(f"Estimated periods ({estimated_periods:.0f}) exceeds maximum realistic bound "
                          f"({max_periods:.0f}). Median time diff: {median_seconds:.1f}s. "
                          f"Using maximum bound.")
            estimated_periods = max_periods
            
        elif estimated_periods < min_periods:
            logger.warning(f"Estimated periods ({estimated_periods:.1f}) below minimum realistic bound "
                          f"({min_periods}). Median time diff: {median_seconds:.1f}s. "
                          f"Using minimum bound.")
            estimated_periods = min_periods
        
        # Final validation and rounding
        final_periods = float(np.clip(estimated_periods, min_periods, max_periods))
        
        # Log detailed information for transparency
        logger.info(f"Inferred {final_periods:.1f} periods per year from {len(exit_times)} trades")
        logger.debug(f"Trade analysis: {len(time_diffs_seconds)} valid time differences, "
                    f"median: {median_seconds:.1f}s ({median_seconds/3600:.2f}h), "
                    f"raw estimate: {estimated_periods:.1f}")
        
        return final_periods
        
    except Exception as e:
        logger.error(f"Unexpected error in period inference: {e}. "
                    f"Using {default_frequency} default: {default_periods}")
        return default_periods


@dataclass
class RiskMetrics:
    """Risk metrics tracking.
    
    Note: Drawdown values are stored as positive percentages (0.0 to 1.0).
    - current_drawdown = 0.0 means no drawdown (at peak)
    - current_drawdown = 0.1 means 10% drawdown from peak
    - max_drawdown tracks the maximum drawdown experienced
    """
    total_exposure: float = 0.0
    unrealized_pnl: float = 0.0
    realized_pnl: float = 0.0
    max_drawdown: float = 0.0  # Maximum drawdown as positive percentage (0.0 to 1.0)
    current_drawdown: float = 0.0  # Current drawdown as positive percentage (0.0 to 1.0)
    peak_equity: float = 0.0
    var_95: float = 0.0  # Value at Risk 95%
    sharpe_ratio: float = 0.0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    last_updated: datetime = None


class RiskManager:
    """Comprehensive risk management system."""
    
    def __init__(self, 
                 initial_capital: float = 10000.0,
                 max_drawdown_pct: float = 0.10,
                 max_daily_loss_pct: float = 0.05,
                 max_positions: int = 3,
                 max_exposure_pct: float = 0.95,
                 risk_per_trade_pct: float = 0.02):
        """Initialize risk manager.
        
        Args:
            initial_capital: Starting capital
            max_drawdown_pct: Maximum allowed drawdown (as percentage)
            max_daily_loss_pct: Maximum daily loss (as percentage)
            max_positions: Maximum number of concurrent positions
            max_exposure_pct: Maximum portfolio exposure (as percentage)
            risk_per_trade_pct: Risk per trade (as percentage of capital)
        """
        self.initial_capital = initial_capital
        self.max_drawdown_pct = max_drawdown_pct
        self.max_daily_loss_pct = max_daily_loss_pct
        self.max_positions = max_positions
        self.max_exposure_pct = max_exposure_pct
        self.risk_per_trade_pct = risk_per_trade_pct
        
        # Risk state
        self.metrics = RiskMetrics()
        self.daily_pnl_history: List[float] = []
        self.trade_history: List[Dict] = []
        self.position_count = 0
        self.kill_switch_active = False
        self.last_reset_date = datetime.now().date()
        
        # Alerts
        self.alert_thresholds = {
            'drawdown_warning': max_drawdown_pct * 0.7,  # 70% of max drawdown
            'daily_loss_warning': max_daily_loss_pct * 0.7,  # 70% of max daily loss
            'exposure_warning': max_exposure_pct * 0.9  # 90% of max exposure
        }
        
        logger.info(f"Initialized risk manager with ${initial_capital} capital")
        
        # Metrics API integration
        self.metrics_api = None
    
    def can_trade(self) -> bool:
        """Check if trading is allowed based on risk constraints.
        
        Returns:
            True if trading is allowed, False otherwise
        """
        if self.kill_switch_active:
            logger.warning("Trading blocked: Kill switch is active")
            return False
        
        # Check maximum positions
        if self.position_count >= self.max_positions:
            logger.warning(f"Trading blocked: Maximum positions ({self.max_positions}) reached")
            return False
        
        # Check drawdown limit
        if self.metrics.current_drawdown >= self.max_drawdown_pct:
            logger.warning(f"Trading blocked: Drawdown limit exceeded ({self.metrics.current_drawdown:.2%})")
            return False
        
        # Check daily loss limit
        today_pnl = self.get_daily_pnl()
        if today_pnl <= -self.max_daily_loss_pct * self.initial_capital:
            logger.warning(f"Trading blocked: Daily loss limit exceeded (${today_pnl:.2f})")
            return False
        
        # Check exposure limit
        max_exposure = self.initial_capital * self.max_exposure_pct
        if self.metrics.total_exposure >= max_exposure:
            logger.warning(f"Trading blocked: Exposure limit exceeded (${self.metrics.total_exposure:.2f})")
            return False
        
        return True
    
    def calculate_position_size(self, price: float, atr: float, available_capital: float) -> float:
        """Calculate position size based on risk management rules with comprehensive safety checks.
        
        Args:
            price: Current price
            atr: Average True Range for volatility
            available_capital: Available capital for trading
            
        Returns:
            Position size in base currency units
            
        Note:
            This method includes multiple layers of safety checks to prevent:
            - Division by zero errors
            - Unreasonably large positions that could cause financial loss
            - Invalid input parameters
            - Calculation overflow/underflow
            - System crashes from edge cases
        """
        # Input validation with detailed error messages
        try:
            # Validate available capital
            if not isinstance(available_capital, (int, float)) or not np.isfinite(available_capital):
                logger.error(f"Invalid available_capital type or value: {available_capital} ({type(available_capital)})")
                return 0.0
            
            if available_capital <= 0:
                logger.warning(f"Available capital is zero or negative: ${available_capital:.2f}")
                return 0.0
            
            # Validate price
            if not isinstance(price, (int, float)) or not np.isfinite(price):
                logger.error(f"Invalid price type or value: {price} ({type(price)})")
                return 0.0
            
            if price <= 0:
                logger.error(f"Invalid price: ${price:.6f}")
                return 0.0
            
            # Validate ATR (can be None, will be handled by validate_atr)
            if atr is not None and (not isinstance(atr, (int, float)) or not np.isfinite(atr)):
                logger.warning(f"Invalid ATR type or value: {atr} ({type(atr)}), will use fallback")
                atr = None
            
        except Exception as e:
            logger.error(f"Error during input validation: {e}")
            return 0.0
        
        try:
            # Validate and sanitize ATR with enhanced error handling
            validated_atr = self.validate_atr(atr, price)
            
            # Calculate risk amount with bounds checking
            if not (0 < self.risk_per_trade_pct <= 1.0):
                logger.error(f"Invalid risk_per_trade_pct: {self.risk_per_trade_pct}. Must be between 0 and 1.")
                return 0.0
            
            risk_amount = available_capital * self.risk_per_trade_pct
            
            # Validate risk amount
            if risk_amount <= 0 or not np.isfinite(risk_amount):
                logger.error(f"Invalid risk amount calculated: ${risk_amount:.2f}")
                return 0.0
            
            # Get stop loss multiplier with validation
            try:
                stop_multiplier = getattr(config, 'STOP_LOSS_ATR_MULTIPLIER', 2.0)
                if not isinstance(stop_multiplier, (int, float)) or stop_multiplier <= 0:
                    logger.warning(f"Invalid STOP_LOSS_ATR_MULTIPLIER: {stop_multiplier}, using default 2.0")
                    stop_multiplier = 2.0
            except Exception as e:
                logger.warning(f"Error accessing STOP_LOSS_ATR_MULTIPLIER: {e}, using default 2.0")
                stop_multiplier = 2.0
            
            # Calculate stop distance with multiple safety layers
            stop_distance = validated_atr * stop_multiplier
            
            # CRITICAL SAFETY CHECKS for stop distance
            min_stop_distance = price * 0.001  # Minimum 0.1% of price
            max_stop_distance = price * 0.2    # Maximum 20% of price (very wide stop)
            
            if stop_distance <= 0 or not np.isfinite(stop_distance):
                logger.warning(f"Invalid stop distance calculated: {stop_distance}, using minimum")
                stop_distance = min_stop_distance
            elif stop_distance < min_stop_distance:
                logger.warning(f"Stop distance too small ({stop_distance:.6f}), using minimum ({min_stop_distance:.6f})")
                stop_distance = min_stop_distance
            elif stop_distance > max_stop_distance:
                logger.warning(f"Stop distance too large ({stop_distance:.6f}), clamping to maximum ({max_stop_distance:.6f})")
                stop_distance = max_stop_distance
            
            # Calculate position size with division-by-zero protection
            if stop_distance <= 0:
                logger.error("Stop distance is zero or negative after validation")
                return 0.0
            
            position_size = risk_amount / stop_distance
            
            # Validate position size calculation result
            if not np.isfinite(position_size) or position_size <= 0:
                logger.error(f"Invalid position size calculated: {position_size}")
                return 0.0
            
            # Apply exposure limits with validation
            try:
                if not (0 < self.max_exposure_pct <= 1.0):
                    logger.error(f"Invalid max_exposure_pct: {self.max_exposure_pct}")
                    return 0.0
                
                max_position_value = available_capital * self.max_exposure_pct
                max_position_size = max_position_value / price
                
                if max_position_size <= 0 or not np.isfinite(max_position_size):
                    logger.error(f"Invalid max position size: {max_position_size}")
                    return 0.0
                
                # Apply the smaller of risk-based or exposure-based position size
                position_size = min(position_size, max_position_size)
                
            except Exception as e:
                logger.error(f"Error applying exposure limits: {e}")
                return 0.0
            
            # Final comprehensive safety checks
            if position_size <= 0:
                logger.warning("Final position size is zero or negative")
                return 0.0
            
            # Check for unreasonably large positions (multiple validation layers)
            position_value = position_size * price
            
            # Sanity check 1: Position value vs available capital
            if position_value > available_capital * 1.01:  # Allow 1% tolerance for rounding
                logger.error(f"Position value (${position_value:.2f}) exceeds available capital (${available_capital:.2f})")
                # Use conservative fallback: 0.5% of capital
                fallback_size = (available_capital * 0.005) / price
                logger.warning(f"Using conservative fallback position size: {fallback_size:.8f}")
                position_size = fallback_size
            
            # Sanity check 2: Position size reasonableness
            min_position_size = (available_capital * 0.0001) / price  # 0.01% minimum
            max_reasonable_size = (available_capital * 0.5) / price   # 50% maximum
            
            if position_size < min_position_size:
                logger.warning(f"Position size ({position_size:.8f}) below minimum threshold, using minimum")
                position_size = min_position_size
            elif position_size > max_reasonable_size:
                logger.warning(f"Position size ({position_size:.8f}) above reasonable maximum, clamping")
                position_size = max_reasonable_size
            
            # Final validation of result
            final_position_value = position_size * price
            if not (0 < final_position_value <= available_capital):
                logger.error(f"Final position validation failed: value=${final_position_value:.2f}, capital=${available_capital:.2f}")
                return 0.0
            
            # Log detailed calculation for transparency and debugging
            logger.debug("Position sizing calculation details:")
            logger.debug(f"  Available capital: ${available_capital:.2f}")
            logger.debug(f"  Price: ${price:.6f}")
            logger.debug(f"  Risk per trade: {self.risk_per_trade_pct:.2%}")
            logger.debug(f"  Risk amount: ${risk_amount:.2f}")
            logger.debug(f"  Original ATR: {atr if atr is not None else 'None'}")
            logger.debug(f"  Validated ATR: {validated_atr:.6f}")
            logger.debug(f"  Stop multiplier: {stop_multiplier}")
            logger.debug(f"  Stop distance: {stop_distance:.6f}")
            logger.debug(f"  Max exposure: {self.max_exposure_pct:.1%}")
            logger.debug(f"  Calculated size: {position_size:.8f}")
            logger.debug(f"  Position value: ${final_position_value:.2f}")
            logger.debug(f"  Position % of capital: {(final_position_value/available_capital)*100:.2f}%")
            
            return float(position_size)
            
        except Exception as e:
            logger.error(f"Unexpected error in position size calculation: {e}")
            logger.error(f"Inputs: price={price}, atr={atr}, capital={available_capital}")
            return 0.0
    
    def validate_atr(self, atr: float, price: float) -> float:
        """Validate and sanitize ATR values with comprehensive safety checks.
        
        Args:
            atr: Average True Range value (can be None)
            price: Current price (must be positive)
            
        Returns:
            Validated ATR value within reasonable bounds
            
        Note:
            ATR validation is critical for position sizing safety. This method ensures:
            - ATR is never zero or negative (prevents division by zero)
            - ATR is within reasonable bounds relative to price
            - Fallback values are realistic for the asset price
        """
        try:
            # Validate price first (required for ATR validation)
            if not isinstance(price, (int, float)) or not np.isfinite(price) or price <= 0:
                logger.error(f"Invalid price for ATR validation: {price}")
                raise ValueError(f"Price must be positive finite number, got: {price}")
            
            # Handle None or invalid ATR values
            if atr is None:
                logger.debug("ATR is None, using price-based fallback")
                # Use 0.5% of price as conservative ATR estimate
                fallback_atr = price * 0.005
                logger.debug(f"ATR fallback: {fallback_atr:.6f} (0.5% of price)")
                return fallback_atr
            
            # Validate ATR type and finiteness
            if not isinstance(atr, (int, float)):
                logger.warning(f"ATR is not numeric ({type(atr)}), using fallback")
                return price * 0.005
            
            if not np.isfinite(atr):
                logger.warning(f"ATR is not finite ({atr}), using fallback")
                return price * 0.005
            
            # Handle zero or negative ATR
            if atr <= 0:
                logger.warning(f"ATR is zero or negative ({atr:.8f}), using price-based fallback")
                return price * 0.005
            
            # Define reasonable ATR bounds based on market characteristics
            # These bounds are based on typical market volatility ranges
            
            # Minimum ATR: 0.005% of price (very low volatility)
            # This prevents extremely small ATR values that could lead to huge position sizes
            min_atr_pct = 0.00005  # 0.005%
            min_atr = price * min_atr_pct
            
            # Maximum ATR: 15% of price (extremely high volatility)
            # This prevents unreasonably large ATR values that could lead to tiny position sizes
            max_atr_pct = 0.15  # 15%
            max_atr = price * max_atr_pct
            
            # Typical ATR ranges for reference:
            # - Forex major pairs: 0.5% - 2% of price
            # - Crypto: 2% - 8% of price  
            # - Stocks: 1% - 5% of price
            # - Commodities: 1% - 6% of price
            
            # Check if ATR is unreasonably small
            if atr < min_atr:
                atr_pct = (atr / price) * 100
                min_pct = min_atr_pct * 100
                logger.warning(f"ATR ({atr:.8f}) is very small relative to price ({price:.2f}): "
                              f"{atr_pct:.4f}% < {min_pct:.4f}% minimum")
                logger.warning(f"Using minimum ATR: {min_atr:.6f}")
                return min_atr
            
            # Check if ATR is unreasonably large
            if atr > max_atr:
                atr_pct = (atr / price) * 100
                max_pct = max_atr_pct * 100
                logger.warning(f"ATR ({atr:.6f}) is very large relative to price ({price:.2f}): "
                              f"{atr_pct:.2f}% > {max_pct:.1f}% maximum")
                logger.warning(f"Clamping to maximum ATR: {max_atr:.6f}")
                return max_atr
            
            # ATR is within reasonable bounds
            atr_pct = (atr / price) * 100
            logger.debug(f"ATR validation passed: {atr:.6f} ({atr_pct:.3f}% of price)")
            
            return float(atr)
            
        except Exception as e:
            logger.error(f"Error in ATR validation: {e}")
            logger.error(f"Inputs: atr={atr}, price={price}")
            # Return conservative fallback
            fallback_atr = max(price * 0.005, 0.01)  # At least 0.5% of price or $0.01
            logger.warning(f"Using emergency ATR fallback: {fallback_atr:.6f}")
            return fallback_atr
    
    def validate_risk_parameters(self) -> Dict[str, Any]:
        """Validate all risk management parameters for safety and consistency.
        
        Returns:
            Dictionary with validation results and recommendations
        """
        validation = {
            'valid': True,
            'warnings': [],
            'errors': [],
            'recommendations': []
        }
        
        try:
            # Validate initial capital
            if not isinstance(self.initial_capital, (int, float)) or self.initial_capital <= 0:
                validation['errors'].append(f"Invalid initial_capital: {self.initial_capital}")
                validation['valid'] = False
            elif self.initial_capital < 1000:
                validation['warnings'].append(f"Very small initial capital: ${self.initial_capital}")
                validation['recommendations'].append("Consider using at least $1,000 for realistic trading")
            
            # Validate percentage parameters
            pct_params = {
                'max_drawdown_pct': self.max_drawdown_pct,
                'max_daily_loss_pct': self.max_daily_loss_pct,
                'max_exposure_pct': self.max_exposure_pct,
                'risk_per_trade_pct': self.risk_per_trade_pct
            }
            
            for param_name, value in pct_params.items():
                if not isinstance(value, (int, float)) or not (0 < value <= 1.0):
                    validation['errors'].append(f"Invalid {param_name}: {value} (must be between 0 and 1)")
                    validation['valid'] = False
            
            # Validate position limits
            if not isinstance(self.max_positions, int) or self.max_positions <= 0:
                validation['errors'].append(f"Invalid max_positions: {self.max_positions}")
                validation['valid'] = False
            elif self.max_positions > 20:
                validation['warnings'].append(f"Very high max_positions: {self.max_positions}")
                validation['recommendations'].append("Consider limiting positions to reduce complexity")
            
            # Check parameter relationships
            if self.risk_per_trade_pct > self.max_daily_loss_pct:
                validation['warnings'].append("Risk per trade exceeds daily loss limit")
                validation['recommendations'].append("Ensure risk_per_trade_pct <= max_daily_loss_pct")
            
            if self.max_daily_loss_pct > self.max_drawdown_pct:
                validation['warnings'].append("Daily loss limit exceeds drawdown limit")
                validation['recommendations'].append("Consider max_daily_loss_pct <= max_drawdown_pct")
            
            # Check for overly conservative settings
            if self.risk_per_trade_pct < 0.005:  # Less than 0.5%
                validation['warnings'].append(f"Very conservative risk per trade: {self.risk_per_trade_pct:.1%}")
                validation['recommendations'].append("Consider if 0.5-2% risk per trade might be more appropriate")
            
            # Check for overly aggressive settings
            if self.risk_per_trade_pct > 0.05:  # More than 5%
                validation['warnings'].append(f"Aggressive risk per trade: {self.risk_per_trade_pct:.1%}")
                validation['recommendations'].append("Consider reducing risk per trade to 1-3% for safety")
            
            if self.max_exposure_pct > 0.95:  # More than 95%
                validation['warnings'].append(f"Very high exposure limit: {self.max_exposure_pct:.1%}")
                validation['recommendations'].append("Consider keeping some cash reserve (80-90% max exposure)")
            
        except Exception as e:
            validation['errors'].append(f"Validation error: {e}")
            validation['valid'] = False
        
        return validation
    
    def on_position_opened(self, position) -> None:
        """Handle position opening event.
        
        Args:
            position: Position object
        """
        self.position_count += 1
        
        # Update exposure
        position_value = position.size * position.entry_price
        self.metrics.total_exposure += position_value
        
        logger.info(f"Position opened: {position.symbol} {position.side} "
                   f"${position_value:.2f} (total positions: {self.position_count})")
        
        # Check warnings
        self._check_warnings()
    
    def on_position_closed(self, position, realized_pnl: float) -> None:
        """Handle position closing event.
        
        Args:
            position: Position object
            realized_pnl: Realized PnL from the trade
        """
        self.position_count = max(0, self.position_count - 1)
        
        # Update exposure
        position_value = position.size * position.entry_price
        self.metrics.total_exposure = max(0, self.metrics.total_exposure - position_value)
        
        # Update PnL
        self.metrics.realized_pnl += realized_pnl
        
        # Record trade
        trade_record = {
            'symbol': position.symbol,
            'side': position.side,
            'size': position.size,
            'entry_price': position.entry_price,
            'entry_time': position.entry_time,
            'exit_time': datetime.now(),
            'pnl': realized_pnl,
            'pnl_pct': (realized_pnl / (position.size * position.entry_price)) * 100
        }
        self.trade_history.append(trade_record)
        
        logger.info(f"Position closed: {position.symbol} PnL=${realized_pnl:.2f} "
                   f"(total positions: {self.position_count})")
        
        # Update metrics
        self._update_performance_metrics()
    
    def update_metrics(self, 
                      total_exposure: float = None,
                      unrealized_pnl: float = None,
                      realized_pnl: float = None) -> None:
        """Update risk metrics with comprehensive safety checks.
        
        Args:
            total_exposure: Current total exposure
            unrealized_pnl: Current unrealized PnL
            realized_pnl: Current realized PnL
        """
        try:
            # Validate and update total exposure
            if total_exposure is not None:
                if not isinstance(total_exposure, (int, float)) or not np.isfinite(total_exposure):
                    logger.warning(f"Invalid total_exposure: {total_exposure}, keeping current value")
                elif total_exposure < 0:
                    logger.warning(f"Negative total_exposure: {total_exposure}, setting to 0")
                    self.metrics.total_exposure = 0.0
                else:
                    self.metrics.total_exposure = float(total_exposure)
            
            # Validate and update unrealized PnL
            if unrealized_pnl is not None:
                if not isinstance(unrealized_pnl, (int, float)) or not np.isfinite(unrealized_pnl):
                    logger.warning(f"Invalid unrealized_pnl: {unrealized_pnl}, keeping current value")
                else:
                    self.metrics.unrealized_pnl = float(unrealized_pnl)
            
            # Validate and update realized PnL
            if realized_pnl is not None:
                if not isinstance(realized_pnl, (int, float)) or not np.isfinite(realized_pnl):
                    logger.warning(f"Invalid realized_pnl: {realized_pnl}, keeping current value")
                else:
                    self.metrics.realized_pnl = float(realized_pnl)
            
            # Calculate current equity with safety checks
            try:
                current_equity = self.initial_capital + self.metrics.realized_pnl + self.metrics.unrealized_pnl
                
                # Validate equity calculation
                if not np.isfinite(current_equity):
                    logger.error(f"Invalid current equity calculation: {current_equity}")
                    logger.error(f"Components: initial={self.initial_capital}, "
                               f"realized={self.metrics.realized_pnl}, unrealized={self.metrics.unrealized_pnl}")
                    return
                
            except Exception as e:
                logger.error(f"Error calculating current equity: {e}")
                return
            
            # Update peak equity with validation
            try:
                # Initialize peak equity if not set
                if self.metrics.peak_equity <= 0:
                    self.metrics.peak_equity = max(self.initial_capital, current_equity)
                    logger.debug(f"Initialized peak equity: ${self.metrics.peak_equity:.2f}")
                
                # Update peak if current equity is higher
                if current_equity > self.metrics.peak_equity:
                    old_peak = self.metrics.peak_equity
                    self.metrics.peak_equity = current_equity
                    logger.debug(f"New peak equity: ${self.metrics.peak_equity:.2f} (was ${old_peak:.2f})")
                
            except Exception as e:
                logger.error(f"Error updating peak equity: {e}")
            
            # Calculate drawdown with comprehensive safety checks
            try:
                if self.metrics.peak_equity > 0:
                    # Calculate drawdown as positive percentage: (peak - current) / peak
                    raw_drawdown = (self.metrics.peak_equity - current_equity) / self.metrics.peak_equity
                    
                    # Validate drawdown calculation
                    if not np.isfinite(raw_drawdown):
                        logger.error(f"Invalid drawdown calculation: {raw_drawdown}")
                        logger.error(f"Peak: {self.metrics.peak_equity}, Current: {current_equity}")
                    else:
                        # Ensure drawdown is non-negative (can't have negative drawdown)
                        self.metrics.current_drawdown = max(0.0, float(raw_drawdown))
                        
                        # Update max drawdown (maximum positive drawdown experienced)
                        if self.metrics.current_drawdown > self.metrics.max_drawdown:
                            old_max = self.metrics.max_drawdown
                            self.metrics.max_drawdown = self.metrics.current_drawdown
                            logger.info(f"New max drawdown: {self.metrics.max_drawdown:.2%} "
                                      f"(was {old_max:.2%})")
                        
                        # Log significant drawdown changes
                        if self.metrics.current_drawdown > 0.01:  # More than 1%
                            logger.debug(f"Current drawdown: {self.metrics.current_drawdown:.2%} "
                                       f"(${self.metrics.peak_equity - current_equity:.2f})")
                else:
                    logger.warning("Peak equity is zero or negative, cannot calculate drawdown")
                    
            except Exception as e:
                logger.error(f"Error calculating drawdown: {e}")
            
            # Update timestamp
            self.metrics.last_updated = datetime.now()
            
            # Reset daily tracking if new day
            try:
                self._check_daily_reset()
            except Exception as e:
                logger.error(f"Error in daily reset check: {e}")
            
            # Check warnings and kill switch
            try:
                self._check_warnings()
            except Exception as e:
                logger.error(f"Error checking warnings: {e}")
            
            # Log metrics update for debugging
            logger.debug(f"Metrics updated - Equity: ${current_equity:.2f}, "
                        f"Drawdown: {self.metrics.current_drawdown:.2%}, "
                        f"Exposure: ${self.metrics.total_exposure:.2f}")
            
        except Exception as e:
            logger.error(f"Critical error in update_metrics: {e}")
            logger.error(f"Inputs: exposure={total_exposure}, "
                        f"unrealized={unrealized_pnl}, realized={realized_pnl}")
    
    def safe_calculate_sharpe_ratio(self, returns: List[float], risk_free_rate: float = 0.02) -> float:
        """Calculate Sharpe ratio with comprehensive error handling.
        
        Args:
            returns: List of period returns
            risk_free_rate: Annual risk-free rate (default 2%)
            
        Returns:
            Sharpe ratio (0.0 if calculation fails)
        """
        try:
            if not returns or len(returns) < 2:
                logger.debug("Insufficient returns data for Sharpe ratio calculation")
                return 0.0
            
            # Validate returns data
            valid_returns = []
            for ret in returns:
                if isinstance(ret, (int, float)) and np.isfinite(ret):
                    valid_returns.append(float(ret))
                else:
                    logger.debug(f"Skipping invalid return: {ret}")
            
            if len(valid_returns) < 2:
                logger.warning("No valid returns for Sharpe ratio calculation")
                return 0.0
            
            # Calculate statistics
            mean_return = np.mean(valid_returns)
            std_return = np.std(valid_returns, ddof=1)  # Sample standard deviation
            
            # Validate calculations
            if not np.isfinite(mean_return) or not np.isfinite(std_return):
                logger.warning(f"Invalid return statistics: mean={mean_return}, std={std_return}")
                return 0.0
            
            if std_return <= 0:
                logger.debug(f"Zero or negative return volatility: {std_return}")
                return 0.0
            
            # Infer periods per year for annualization
            try:
                periods_per_year = infer_periods_per_year_from_trades(self.trade_history)
            except Exception as e:
                logger.warning(f"Error inferring periods per year: {e}, using default 252")
                periods_per_year = 252.0
            
            # Convert risk-free rate to period rate
            period_risk_free_rate = risk_free_rate / periods_per_year
            
            # Calculate excess return
            excess_return = mean_return - period_risk_free_rate
            
            # Calculate Sharpe ratio
            sharpe_ratio = excess_return / std_return
            
            # Annualize Sharpe ratio
            annualized_sharpe = sharpe_ratio * np.sqrt(periods_per_year)
            
            # Validate final result
            if not np.isfinite(annualized_sharpe):
                logger.warning(f"Invalid Sharpe ratio calculation: {annualized_sharpe}")
                return 0.0
            
            # Reasonable bounds check (Sharpe ratios above 5 or below -5 are suspicious)
            if abs(annualized_sharpe) > 5.0:
                logger.warning(f"Extreme Sharpe ratio calculated: {annualized_sharpe:.2f}")
                return np.clip(annualized_sharpe, -5.0, 5.0)
            
            return float(annualized_sharpe)
            
        except Exception as e:
            logger.error(f"Error calculating Sharpe ratio: {e}")
            return 0.0
    
    def should_kill_switch(self) -> bool:
        """Check if kill switch should be activated.
        
        Returns:
            True if kill switch should be activated
        """
        # Maximum drawdown exceeded
        if self.metrics.current_drawdown >= self.max_drawdown_pct:
            logger.critical(f"Kill switch: Max drawdown exceeded ({self.metrics.current_drawdown:.2%})")
            self.kill_switch_active = True
            return True
        
        # Daily loss limit exceeded
        daily_pnl = self.get_daily_pnl()
        daily_loss_limit = self.max_daily_loss_pct * self.initial_capital
        if daily_pnl <= -daily_loss_limit:
            logger.critical(f"Kill switch: Daily loss limit exceeded (${daily_pnl:.2f})")
            self.kill_switch_active = True
            return True
        
        return False
    
    def get_daily_pnl(self) -> float:
        """Get today's PnL.
        
        Returns:
            Today's realized PnL
        """
        today = datetime.now().date()
        daily_pnl = 0.0
        
        for trade in self.trade_history:
            if trade['exit_time'].date() == today:
                daily_pnl += trade['pnl']
        
        return daily_pnl
    
    def _update_performance_metrics(self) -> None:
        """Update performance metrics based on trade history with comprehensive error handling."""
        try:
            if not self.trade_history:
                logger.debug("No trade history available for performance metrics")
                return
            
            # Validate trade history data
            valid_trades = []
            invalid_count = 0
            
            for i, trade in enumerate(self.trade_history):
                try:
                    # Validate required fields
                    if 'pnl' not in trade or 'pnl_pct' not in trade:
                        logger.warning(f"Trade {i} missing PnL fields")
                        invalid_count += 1
                        continue
                    
                    # Validate PnL values
                    pnl = trade['pnl']
                    pnl_pct = trade['pnl_pct']
                    
                    if not isinstance(pnl, (int, float)) or not np.isfinite(pnl):
                        logger.warning(f"Trade {i} has invalid PnL: {pnl}")
                        invalid_count += 1
                        continue
                    
                    if not isinstance(pnl_pct, (int, float)) or not np.isfinite(pnl_pct):
                        logger.warning(f"Trade {i} has invalid PnL%: {pnl_pct}")
                        invalid_count += 1
                        continue
                    
                    valid_trades.append(trade)
                    
                except Exception as e:
                    logger.warning(f"Error validating trade {i}: {e}")
                    invalid_count += 1
                    continue
            
            if not valid_trades:
                logger.warning("No valid trades found for performance metrics")
                return
            
            if invalid_count > 0:
                logger.warning(f"Excluded {invalid_count} invalid trades from performance calculation")
            
            # Calculate win rate with safety checks
            try:
                winning_trades = [t for t in valid_trades if t['pnl'] > 0]
                losing_trades = [t for t in valid_trades if t['pnl'] < 0]
                breakeven_trades = [t for t in valid_trades if t['pnl'] == 0]
                
                total_trades = len(valid_trades)
                win_count = len(winning_trades)
                
                self.metrics.win_rate = win_count / total_trades if total_trades > 0 else 0.0
                
                # Validate win rate
                if not (0.0 <= self.metrics.win_rate <= 1.0):
                    logger.error(f"Invalid win rate calculated: {self.metrics.win_rate}")
                    self.metrics.win_rate = 0.0
                
                logger.debug(f"Performance: {win_count} wins, {len(losing_trades)} losses, "
                           f"{len(breakeven_trades)} breakeven out of {total_trades} trades")
                
            except Exception as e:
                logger.error(f"Error calculating win rate: {e}")
                self.metrics.win_rate = 0.0
            
            # Calculate profit factor with robust error handling
            try:
                # Calculate total gross profit and loss
                total_wins = sum(t['pnl'] for t in winning_trades) if winning_trades else 0.0
                total_losses = abs(sum(t['pnl'] for t in losing_trades)) if losing_trades else 0.0
                
                # Validate totals
                if not np.isfinite(total_wins) or not np.isfinite(total_losses):
                    logger.error(f"Invalid profit/loss totals: wins={total_wins}, losses={total_losses}")
                    self.metrics.profit_factor = 0.0
                elif total_losses > 0:
                    # Standard profit factor calculation
                    self.metrics.profit_factor = total_wins / total_losses
                elif total_wins > 0:
                    # All trades were winners - use large but finite number instead of infinity
                    self.metrics.profit_factor = 999.0  # Effectively infinite but finite
                    logger.debug("All trades profitable - using maximum profit factor")
                else:
                    # No wins and no losses (all breakeven)
                    self.metrics.profit_factor = 1.0
                
                # Validate profit factor result
                if not np.isfinite(self.metrics.profit_factor) or self.metrics.profit_factor < 0:
                    logger.warning(f"Invalid profit factor: {self.metrics.profit_factor}, resetting to 0")
                    self.metrics.profit_factor = 0.0
                
                # Cap extremely high profit factors for stability
                if self.metrics.profit_factor > 999.0:
                    logger.debug(f"Capping very high profit factor: {self.metrics.profit_factor}")
                    self.metrics.profit_factor = 999.0
                
                logger.debug(f"Profit factor: {self.metrics.profit_factor:.2f} "
                           f"(${total_wins:.2f} wins / ${total_losses:.2f} losses)")
                
            except Exception as e:
                logger.error(f"Error calculating profit factor: {e}")
                self.metrics.profit_factor = 0.0
            
            # Calculate Sharpe ratio with enhanced safety
            try:
                min_trades_for_sharpe = 10
                if len(valid_trades) >= min_trades_for_sharpe:
                    # Use recent trades for more current Sharpe ratio
                    recent_trades = valid_trades[-30:]  # Last 30 trades
                    
                    # Extract returns as decimals (not percentages)
                    returns = []
                    for trade in recent_trades:
                        try:
                            pnl_pct = trade['pnl_pct']
                            if isinstance(pnl_pct, (int, float)) and np.isfinite(pnl_pct):
                                # Convert percentage to decimal and cap extreme values
                                return_decimal = np.clip(pnl_pct / 100, -1.0, 5.0)  # Cap at -100% to +500%
                                returns.append(return_decimal)
                        except Exception as e:
                            logger.debug(f"Skipping invalid return in trade: {e}")
                            continue
                    
                    # Calculate Sharpe ratio using the safe method
                    self.metrics.sharpe_ratio = self.safe_calculate_sharpe_ratio(returns)
                    
                    logger.debug(f"Sharpe ratio: {self.metrics.sharpe_ratio:.2f} "
                               f"(based on {len(returns)} valid returns)")
                else:
                    logger.debug(f"Insufficient trades for Sharpe ratio: {len(valid_trades)} < {min_trades_for_sharpe}")
                    self.metrics.sharpe_ratio = 0.0
                    
            except Exception as e:
                logger.error(f"Error calculating Sharpe ratio: {e}")
                self.metrics.sharpe_ratio = 0.0
            
            # Log performance summary
            logger.debug(f"Performance metrics updated: "
                        f"Win rate: {self.metrics.win_rate:.1%}, "
                        f"Profit factor: {self.metrics.profit_factor:.2f}, "
                        f"Sharpe ratio: {self.metrics.sharpe_ratio:.2f}")
            
        except Exception as e:
            logger.error(f"Critical error updating performance metrics: {e}")
            # Reset metrics to safe defaults
            self.metrics.win_rate = 0.0
            self.metrics.profit_factor = 0.0
            self.metrics.sharpe_ratio = 0.0
    
    def _check_warnings(self) -> None:
        """Check and log risk warnings."""
        # Drawdown warning
        if self.metrics.current_drawdown >= self.alert_thresholds['drawdown_warning']:
            logger.warning(f"Drawdown warning: {self.metrics.current_drawdown:.2%} "
                          f"(limit: {self.max_drawdown_pct:.2%})")
        
        # Daily loss warning
        daily_pnl = self.get_daily_pnl()
        daily_warning_limit = self.alert_thresholds['daily_loss_warning'] * self.initial_capital
        if daily_pnl <= -daily_warning_limit:
            logger.warning(f"Daily loss warning: ${daily_pnl:.2f} "
                          f"(limit: ${self.max_daily_loss_pct * self.initial_capital:.2f})")
        
        # Exposure warning
        exposure_warning_limit = self.alert_thresholds['exposure_warning'] * self.initial_capital
        if self.metrics.total_exposure >= exposure_warning_limit:
            logger.warning(f"Exposure warning: ${self.metrics.total_exposure:.2f} "
                          f"(limit: ${self.max_exposure_pct * self.initial_capital:.2f})")
    
    def _check_daily_reset(self) -> None:
        """Check if we need to reset daily tracking."""
        today = datetime.now().date()
        if today != self.last_reset_date:
            self.last_reset_date = today
            logger.info("Daily risk metrics reset")
    
    def reset_kill_switch(self) -> None:
        """Reset kill switch (manual override)."""
        self.kill_switch_active = False
        logger.warning("Kill switch manually reset")
    
    def get_risk_report(self) -> Dict[str, Any]:
        """Get comprehensive risk report.
        
        Returns:
            Risk report dictionary
        """
        current_equity = self.initial_capital + self.metrics.realized_pnl + self.metrics.unrealized_pnl
        
        return {
            'current_equity': current_equity,
            'initial_capital': self.initial_capital,
            'total_return_pct': ((current_equity / self.initial_capital) - 1) * 100,
            'realized_pnl': self.metrics.realized_pnl,
            'unrealized_pnl': self.metrics.unrealized_pnl,
            'current_drawdown_pct': self.metrics.current_drawdown * 100,
            'max_drawdown_pct': self.metrics.max_drawdown * 100,
            'daily_pnl': self.get_daily_pnl(),
            'total_exposure': self.metrics.total_exposure,
            'exposure_pct': (self.metrics.total_exposure / self.initial_capital) * 100,
            'position_count': self.position_count,
            'max_positions': self.max_positions,
            'win_rate_pct': self.metrics.win_rate * 100,
            'profit_factor': self.metrics.profit_factor,
            'sharpe_ratio': self.metrics.sharpe_ratio,
            'total_trades': len(self.trade_history),
            'kill_switch_active': self.kill_switch_active,
            'can_trade': self.can_trade(),
            'last_updated': self.metrics.last_updated.isoformat() if self.metrics.last_updated else None
        }
    
    def print_risk_report(self) -> None:
        """Print formatted risk report."""
        report = self.get_risk_report()
        
        print("\n" + "="*50)
        print("RISK MANAGEMENT REPORT")
        print("="*50)
        
        print(f"Current Equity: ${report['current_equity']:.2f}")
        print(f"Total Return: {report['total_return_pct']:.2f}%")
        print(f"Realized PnL: ${report['realized_pnl']:.2f}")
        print(f"Unrealized PnL: ${report['unrealized_pnl']:.2f}")
        print(f"Daily PnL: ${report['daily_pnl']:.2f}")
        
        print(f"\nRisk Metrics:")
        print(f"Current Drawdown: {report['current_drawdown_pct']:.2f}%")
        print(f"Max Drawdown: {report['max_drawdown_pct']:.2f}%")
        print(f"Total Exposure: ${report['total_exposure']:.2f} ({report['exposure_pct']:.1f}%)")
        print(f"Positions: {report['position_count']}/{report['max_positions']}")
        
        print(f"\nPerformance:")
        print(f"Total Trades: {report['total_trades']}")
        print(f"Win Rate: {report['win_rate_pct']:.1f}%")
        print(f"Profit Factor: {report['profit_factor']:.2f}")
        print(f"Sharpe Ratio: {report['sharpe_ratio']:.2f}")
        
        print(f"\nStatus:")
        print(f"Can Trade: {'Yes' if report['can_trade'] else 'No'}")
        print(f"Kill Switch: {'ACTIVE' if report['kill_switch_active'] else 'Inactive'}")
    
    def connect_metrics_api(self, metrics_api):
        """Connect to metrics API for status reporting.
        
        Args:
            metrics_api: TradingMetricsAPI instance
        """
        self.metrics_api = metrics_api
        if hasattr(metrics_api, 'set_risk_manager'):
            metrics_api.set_risk_manager(self)
        logger.info("Connected to metrics API")


# Example usage
if __name__ == "__main__":
    import os
    
    # Skip examples in CI environments to avoid output
    if os.getenv('CI') or os.getenv('GITHUB_ACTIONS') or os.getenv('PYTEST_CURRENT_TEST'):
        print("Skipping risk manager example in CI environment")
        exit(0)
    
    # Initialize risk manager
    risk_manager = RiskManager(
        initial_capital=10000,
        max_drawdown_pct=0.10,
        max_daily_loss_pct=0.05,
        max_positions=3,
        risk_per_trade_pct=0.02
    )
    
    # Test position sizing
    position_size = risk_manager.calculate_position_size(
        price=50000,  # BTC price
        atr=1000,     # ATR
        available_capital=10000
    )
    print(f"Calculated position size: {position_size:.6f} BTC")
    
    # Test trading permission
    can_trade = risk_manager.can_trade()
    print(f"Can trade: {can_trade}")
    
    # Print risk report
    risk_manager.print_risk_report()