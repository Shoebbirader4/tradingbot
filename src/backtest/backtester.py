"""
Backtesting engine with realistic execution simulation.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Any
import logging
from dataclasses import dataclass
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


def infer_periods_per_year(data_index: pd.DatetimeIndex) -> float:
    """Infer the number of periods per year from data frequency.
    
    Args:
        data_index: DatetimeIndex of the data
        
    Returns:
        Number of periods per year for annualization
    """
    if len(data_index) < 2:
        logger.warning("Insufficient data to infer frequency, defaulting to daily (252 periods/year)")
        return 252.0
    
    try:
        # Calculate the most common time difference
        time_diffs = data_index[1:] - data_index[:-1]
        
        # Use median instead of mode for more robust frequency detection
        median_diff = time_diffs.median()
        
        # Convert to seconds
        seconds_per_period = median_diff.total_seconds()
        
        # Define periods per year based on common frequencies
        # Assuming 252 trading days per year, 24 hours per day, 60 minutes per hour, 60 seconds per minute
        seconds_per_trading_year = 252 * 24 * 60 * 60  # For 24/7 markets like crypto
        
        # For traditional markets (stock market hours: ~6.5 hours per day)
        # seconds_per_trading_year = 252 * 6.5 * 60 * 60
        
        # Safe division to prevent division by zero
        if seconds_per_period <= 0:
            logger.warning("Invalid time period detected, defaulting to daily frequency")
            return 252.0
        
        periods_per_year = seconds_per_trading_year / seconds_per_period
        
        # Common frequency mappings with reasonable bounds
        frequency_map = {
            # Seconds
            1: 252 * 24 * 60 * 60,      # 1 second
            60: 252 * 24 * 60,          # 1 minute  
            300: 252 * 24 * 12,         # 5 minutes
            900: 252 * 24 * 4,          # 15 minutes
            1800: 252 * 24 * 2,         # 30 minutes
            3600: 252 * 24,             # 1 hour
            14400: 252 * 6,             # 4 hours
            86400: 252,                 # 1 day
            604800: 52,                 # 1 week
            2592000: 12,                # 1 month (approximate)
        }
        
        # Find the closest match
        closest_seconds = min(frequency_map.keys(), key=lambda x: abs(x - seconds_per_period))
        
        # If very close to a standard frequency, use the mapped value
        # Safe division check
        if seconds_per_period > 0 and abs(closest_seconds - seconds_per_period) / seconds_per_period < 0.1:  # Within 10%
            periods_per_year = frequency_map[closest_seconds]
            logger.debug(f"Detected standard frequency: {closest_seconds}s -> {periods_per_year} periods/year")
        else:
            # Use calculated value but apply reasonable bounds
            periods_per_year = max(1, min(periods_per_year, 252 * 24 * 60 * 60))  # Between 1 and 1-second frequency
            logger.debug(f"Calculated frequency: {seconds_per_period}s -> {periods_per_year:.1f} periods/year")
        
        # Log the detected frequency for transparency
        if seconds_per_period < 60:
            freq_str = f"{seconds_per_period:.0f} seconds"
        elif seconds_per_period < 3600:
            freq_str = f"{seconds_per_period/60:.0f} minutes"
        elif seconds_per_period < 86400:
            freq_str = f"{seconds_per_period/3600:.1f} hours"
        else:
            freq_str = f"{seconds_per_period/86400:.1f} days"
        
        logger.info(f"Detected data frequency: {freq_str} -> {periods_per_year:.1f} periods per year")
        return periods_per_year
        
    except Exception as e:
        logger.warning(f"Failed to infer frequency: {e}. Defaulting to daily (252 periods/year)")
        return 252.0


@dataclass
class Trade:
    """Trade record."""
    entry_time: datetime
    exit_time: Optional[datetime]
    entry_price: float
    exit_price: Optional[float]
    size: float
    side: str  # 'long' or 'short'
    pnl: Optional[float] = None
    pnl_pct: Optional[float] = None
    fees: float = 0.0
    slippage: float = 0.0
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    exit_reason: Optional[str] = None


@dataclass
class BacktestConfig:
    """Backtesting configuration."""
    initial_capital: float = 10000.0
    transaction_cost: float = 0.001  # 0.1% per trade
    slippage: float = 0.0005  # 0.05% slippage
    max_positions: int = 1
    risk_per_trade: float = 0.02  # 2% risk per trade
    stop_loss_atr_multiplier: float = 2.0
    take_profit_atr_multiplier: float = 3.0
    min_trade_size: float = 10.0  # Minimum trade size in base currency


class Backtester:
    """Vectorized backtesting engine with realistic execution."""
    
    def __init__(self, config: BacktestConfig = None):
        """Initialize backtester.
        
        Args:
            config: Backtesting configuration
        """
        self.config = config or BacktestConfig()
        self.trades: List[Trade] = []
        self.equity_curve: List[float] = []
        self.positions: List[Dict] = []
        self.metrics: Dict[str, Any] = {}
        
    def run_backtest(self, 
                    data: pd.DataFrame, 
                    signals: pd.Series,
                    probabilities: Optional[pd.Series] = None) -> Dict[str, Any]:
        """Run backtest with given signals.
        
        Args:
            data: OHLCV data with features
            signals: Trading signals (1 for buy, -1 for sell, 0 for hold)
            probabilities: Model probabilities (optional)
            
        Returns:
            Backtest results dictionary
        """
        logger.info(f"Running backtest on {len(data)} periods")
        
        # Store data for use in metrics calculation
        self.data = data.copy()
        
        # Align data and signals
        signals = signals.reindex(self.data.index, fill_value=0)
        
        if probabilities is not None:
            probabilities = probabilities.reindex(self.data.index, fill_value=0.5)
        
        # Initialize tracking variables
        capital = self.config.initial_capital
        position = 0  # Current position size
        entry_price = 0
        entry_time = None
        stop_loss = None
        take_profit = None
        
        # Track equity with explicit timestamps for robust indexing
        equity_records = []  # List of (timestamp, equity_value) tuples
        trades = []
        
        for i, (timestamp, row) in enumerate(self.data.iterrows()):
            current_price = row['close']
            signal = signals.iloc[i] if i < len(signals) else 0
            # Get ATR with proper validation
            atr_raw = row.get('atr_14', None)
            if atr_raw is None or not np.isfinite(atr_raw) or atr_raw <= 0:
                atr = current_price * 0.02  # Default 2% if ATR not available or invalid
            else:
                atr = abs(atr_raw)  # Ensure ATR is positive
            
            # Check for exit conditions first
            if position != 0:
                exit_signal = False
                exit_reason = None
                exit_price = current_price
                
                # Stop loss check
                if position > 0 and stop_loss and current_price <= stop_loss:
                    exit_signal = True
                    exit_reason = 'stop_loss'
                    exit_price = stop_loss
                elif position < 0 and stop_loss and current_price >= stop_loss:
                    exit_signal = True
                    exit_reason = 'stop_loss'
                    exit_price = stop_loss
                
                # Take profit check
                if position > 0 and take_profit and current_price >= take_profit:
                    exit_signal = True
                    exit_reason = 'take_profit'
                    exit_price = take_profit
                elif position < 0 and take_profit and current_price <= take_profit:
                    exit_signal = True
                    exit_reason = 'take_profit'
                    exit_price = take_profit
                
                # Signal-based exit
                if signal == -np.sign(position):
                    exit_signal = True
                    exit_reason = 'signal'
                
                # Execute exit
                if exit_signal:
                    trade = self._close_position(
                        position, entry_price, exit_price, entry_time, timestamp,
                        exit_reason, capital
                    )
                    trades.append(trade)
                    capital += trade.pnl
                    position = 0
                    entry_price = 0
                    entry_time = None
                    stop_loss = None
                    take_profit = None
            
            # Check for entry conditions
            if position == 0 and signal != 0:
                # Calculate position size
                risk_amount = capital * self.config.risk_per_trade
                position_size = self._calculate_position_size(
                    current_price, atr, risk_amount
                )
                
                if position_size * current_price >= self.config.min_trade_size:
                    position = position_size * signal
                    entry_price = current_price
                    entry_time = timestamp
                    
                    # Set stop loss and take profit
                    if signal > 0:  # Long position
                        stop_loss = current_price - (atr * self.config.stop_loss_atr_multiplier)
                        take_profit = current_price + (atr * self.config.take_profit_atr_multiplier)
                    else:  # Short position
                        stop_loss = current_price + (atr * self.config.stop_loss_atr_multiplier)
                        take_profit = current_price - (atr * self.config.take_profit_atr_multiplier)
            
            # Calculate current equity
            if position != 0:
                unrealized_pnl = position * (current_price - entry_price)
                current_equity = capital + unrealized_pnl
            else:
                current_equity = capital
            
            # Record equity with timestamp for robust indexing
            equity_records.append((timestamp, current_equity))
        
        # Close any remaining position
        if position != 0:
            trade = self._close_position(
                position, entry_price, data.iloc[-1]['close'], 
                entry_time, data.index[-1], 'end_of_data', capital
            )
            trades.append(trade)
            capital += trade.pnl
        
        # Store results with proper indexing
        self.trades = trades
        
        # Create equity DataFrame with explicit timestamps
        if equity_records:
            equity_df = pd.DataFrame(equity_records, columns=['timestamp', 'equity'])
            equity_df.set_index('timestamp', inplace=True)
            
            # Store both the series and the raw values for backward compatibility
            self.equity_series = equity_df['equity']
            self.equity_curve = equity_df['equity'].values.tolist()
            self._equity_index = equity_df.index
        else:
            # Fallback for empty results
            self.equity_series = pd.Series(dtype=float)
            self.equity_curve = []
            self._equity_index = pd.DatetimeIndex([])
        
        # Calculate metrics using the properly indexed equity series
        self.metrics = self._calculate_metrics_with_equity_series(self.equity_series)
        
        logger.info(f"Backtest complete: {len(trades)} trades, "
                   f"Final capital: ${capital:.2f}")
        
        return {
            'trades': trades,
            'equity_curve': self.equity_curve,
            'equity_series': self.equity_series,
            'metrics': self.metrics,
            'final_capital': capital
        }
    
    def _calculate_position_size(self, price: float, atr: float, risk_amount: float) -> float:
        """Calculate position size based on risk management."""
        # Validate inputs
        if not all(np.isfinite([price, atr, risk_amount])) or any(x <= 0 for x in [price, atr, risk_amount]):
            return 0.0
        
        # Calculate stop distance with validation
        stop_distance = atr * self.config.stop_loss_atr_multiplier
        
        # Ensure minimum stop distance (0.1% of price)
        min_stop_distance = price * 0.001
        if stop_distance < min_stop_distance:
            stop_distance = min_stop_distance
        
        # Calculate position size
        position_size = risk_amount / stop_distance
        
        # Validate and cap position size
        max_position_value = risk_amount * 10  # Max 10x leverage equivalent
        max_position_size = max_position_value / price
        
        if position_size > max_position_size:
            position_size = max_position_size
        
        # Final validation
        if not np.isfinite(position_size) or position_size <= 0:
            return 0.0
        
        return position_size
    
    def _close_position(self, position: float, entry_price: float, exit_price: float,
                       entry_time: datetime, exit_time: datetime, exit_reason: str,
                       capital: float) -> Trade:
        """Close position and create trade record.
        
        Args:
            position: Position size in base currency units (positive for long, negative for short)
            entry_price: Entry price in quote currency
            exit_price: Exit price in quote currency
            entry_time: Position entry timestamp
            exit_time: Position exit timestamp
            exit_reason: Reason for closing position
            capital: Current capital
            
        Returns:
            Trade record with PnL and percentage calculations
            
        Note:
            pnl_pct represents the return on invested capital for this position:
            pnl_pct = (net_pnl / position_value) * 100
            where position_value = abs(position_size) * entry_price
        """
        # Apply slippage
        if position > 0:  # Long position
            exit_price_adj = exit_price * (1 - self.config.slippage)
        else:  # Short position
            exit_price_adj = exit_price * (1 + self.config.slippage)
        
        # Calculate PnL
        pnl_gross = position * (exit_price_adj - entry_price)
        
        # Calculate fees
        entry_value = abs(position) * entry_price
        exit_value = abs(position) * exit_price_adj
        fees = (entry_value + exit_value) * self.config.transaction_cost
        
        # Net PnL and percentage return on position value
        pnl_net = pnl_gross - fees
        position_value = abs(position) * entry_price  # Total invested capital
        
        # Safe percentage calculation
        if position_value > 0:
            pnl_pct = (pnl_net / position_value) * 100  # Return on invested capital (%)
        else:
            logger.warning("Zero position value detected, setting PnL% to 0")
            pnl_pct = 0.0
        
        # Clamp to reasonable range to prevent extreme values
        pnl_pct = np.clip(pnl_pct, -1000.0, 10000.0)  # -1000% to +10000%
        
        trade = Trade(
            entry_time=entry_time,
            exit_time=exit_time,
            entry_price=entry_price,
            exit_price=exit_price_adj,
            size=abs(position),
            side='long' if position > 0 else 'short',
            pnl=pnl_net,
            pnl_pct=pnl_pct,
            fees=fees,
            slippage=abs(exit_price - exit_price_adj) * abs(position),
            exit_reason=exit_reason
        )
        
        return trade
    
    def _calculate_metrics_with_equity_series(self, equity_series: pd.Series) -> Dict[str, Any]:
        """Calculate performance metrics using properly indexed equity series."""
        if not self.trades or equity_series.empty:
            return {}
        
        # Calculate returns from the equity series
        returns = equity_series.pct_change().dropna()
        
        # Trade statistics
        winning_trades = [t for t in self.trades if t.pnl > 0]
        losing_trades = [t for t in self.trades if t.pnl <= 0]
        
        total_trades = len(self.trades)
        
        # Safe win rate calculation
        if total_trades > 0:
            win_rate = len(winning_trades) / total_trades
        else:
            win_rate = 0.0
        
        # Safe average calculations
        if winning_trades:
            winning_pnls = [t.pnl for t in winning_trades if np.isfinite(t.pnl)]
            avg_win = np.mean(winning_pnls) if winning_pnls else 0.0
        else:
            avg_win = 0.0
        
        if losing_trades:
            losing_pnls = [t.pnl for t in losing_trades if np.isfinite(t.pnl)]
            avg_loss = np.mean(losing_pnls) if losing_pnls else 0.0
        else:
            avg_loss = 0.0
        
        # Safe profit factor calculation
        total_wins = sum(t.pnl for t in winning_trades if np.isfinite(t.pnl))
        total_losses = abs(sum(t.pnl for t in losing_trades if np.isfinite(t.pnl)))
        
        # Robust profit factor with numerical safety
        if total_losses > 1e-10:  # Use small epsilon instead of exact zero
            profit_factor = total_wins / total_losses
            # Cap at reasonable maximum to prevent display issues
            profit_factor = min(profit_factor, 999.0)
        elif total_wins > 1e-10:
            # All trades were winners - use large but finite number
            profit_factor = 999.0
        else:
            # No significant wins or losses
            profit_factor = 1.0
        
        # Ensure profit factor is never negative (safety check)
        if profit_factor < 0:
            logger.warning(f"Negative profit factor detected: {profit_factor}. This suggests a calculation error.")
            profit_factor = 0.0
        
        # Safe return statistics
        final_equity = equity_series.iloc[-1] if not equity_series.empty else self.config.initial_capital
        
        if self.config.initial_capital > 0:
            total_return = (final_equity / self.config.initial_capital - 1) * 100
        else:
            logger.warning("Initial capital is zero, cannot calculate total return")
            total_return = 0.0
        
        # Clamp total return to reasonable range
        total_return = np.clip(total_return, -100.0, 10000.0)
        
        # Safe risk metrics with dynamic annualization
        periods_per_year = infer_periods_per_year(self.data.index)
        
        # Safe volatility calculation
        returns_std = returns.std()
        if np.isfinite(returns_std) and returns_std > 0:
            volatility = returns_std * np.sqrt(periods_per_year) * 100  # Annualized
        else:
            volatility = 0.0
        
        # Safe Sharpe ratio calculation
        returns_mean = returns.mean()
        if np.isfinite(returns_std) and returns_std > 1e-10 and np.isfinite(returns_mean):
            sharpe_ratio = (returns_mean * periods_per_year) / (returns_std * np.sqrt(periods_per_year))
            # Clamp Sharpe ratio to reasonable range
            sharpe_ratio = np.clip(sharpe_ratio, -10.0, 10.0)
        else:
            sharpe_ratio = 0.0
        
        # Safe drawdown calculation (as positive percentages for consistency)
        peak = equity_series.expanding().max()
        
        # Prevent division by zero in drawdown calculation
        drawdown = np.where(peak > 0, (peak - equity_series) / peak * 100, 0.0)
        max_drawdown = np.nanmax(drawdown) if len(drawdown) > 0 else 0.0
        
        # Ensure drawdown is non-negative and finite
        max_drawdown = max(0.0, min(max_drawdown, 100.0)) if np.isfinite(max_drawdown) else 0.0
        
        # Safe Sortino ratio (downside deviation) with dynamic annualization
        downside_returns = returns[returns < 0]
        if len(downside_returns) > 1:
            downside_std = downside_returns.std() * np.sqrt(periods_per_year)
            if np.isfinite(downside_std) and downside_std > 1e-10:
                sortino_ratio = (returns_mean * periods_per_year) / downside_std
                sortino_ratio = np.clip(sortino_ratio, -10.0, 10.0)
            else:
                sortino_ratio = 0.0
        else:
            sortino_ratio = 0.0
        
        # Safe Calmar ratio with dynamic annualization
        if max_drawdown > 1e-6:  # Minimum 0.0001% drawdown to avoid division by zero
            calmar_ratio = (returns_mean * periods_per_year) / (max_drawdown / 100)
            calmar_ratio = np.clip(calmar_ratio, -100.0, 100.0)
        else:
            calmar_ratio = 0.0
        
        metrics = {
            # Trade statistics
            'total_trades': total_trades,
            'winning_trades': len(winning_trades),
            'losing_trades': len(losing_trades),
            'win_rate': win_rate * 100,
            
            # Profit/Loss metrics
            'profit_factor': profit_factor,
            'total_wins': total_wins,
            'total_losses': total_losses,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'largest_win': max([t.pnl for t in winning_trades]) if winning_trades else 0,
            'largest_loss': min([t.pnl for t in losing_trades]) if losing_trades else 0,
            
            # Return metrics
            'total_return': total_return,
            'final_equity': final_equity,
            
            # Risk metrics
            'volatility': volatility,
            'sharpe_ratio': sharpe_ratio,
            'sortino_ratio': sortino_ratio,
            'calmar_ratio': calmar_ratio,
            'max_drawdown': max_drawdown,
            
            # Cost metrics
            'total_fees': sum(t.fees for t in self.trades),
            'total_slippage': sum(t.slippage for t in self.trades)
        }
        
        return metrics
    
    def _calculate_metrics(self, data: pd.DataFrame, equity_curve: List[float]) -> Dict[str, Any]:
        """Legacy method for backward compatibility."""
        if not equity_curve:
            return {}
        
        # Create a simple equity series for legacy support
        if len(equity_curve) <= len(data):
            equity_series = pd.Series(equity_curve, index=data.index[:len(equity_curve)])
        else:
            # Truncate if equity curve is longer than data
            equity_series = pd.Series(equity_curve[:len(data)], index=data.index)
        
        return self._calculate_metrics_with_equity_series(equity_series)
    
    def plot_results(self, figsize: Tuple[int, int] = (15, 10)):
        """Plot backtest results."""
        if not self.trades:
            logger.warning("No trades to plot")
            return
        
        # Use the robust equity series if available, otherwise fall back to basic plotting
        if hasattr(self, 'equity_series') and not self.equity_series.empty:
            equity_series = self.equity_series
        elif hasattr(self, 'equity_curve') and self.equity_curve:
            # Fallback for backward compatibility
            equity_series = pd.Series(self.equity_curve)
        else:
            logger.warning("No equity data to plot")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        
        # Equity curve - robust plotting with proper datetime handling
        try:
            if hasattr(equity_series.index, 'to_pydatetime') or pd.api.types.is_datetime64_any_dtype(equity_series.index):
                axes[0, 0].plot(equity_series.index, equity_series.values)
                axes[0, 0].tick_params(axis='x', rotation=45)
            else:
                axes[0, 0].plot(equity_series.values)
        except Exception as e:
            logger.warning(f"Error plotting equity curve with datetime index: {e}")
            axes[0, 0].plot(equity_series.values)
        axes[0, 0].set_title('Equity Curve')
        axes[0, 0].set_ylabel('Portfolio Value ($)')
        axes[0, 0].grid(True)
        
        # Drawdown (plot as negative for visual clarity - drawdown goes down from zero)
        peak = equity_series.expanding().max()
        drawdown_for_plot = (equity_series - peak) / peak * 100  # Negative values for plotting
        
        try:
            if hasattr(equity_series.index, 'to_pydatetime') or pd.api.types.is_datetime64_any_dtype(equity_series.index):
                axes[0, 1].fill_between(equity_series.index, drawdown_for_plot, 0, alpha=0.3, color='red')
                axes[0, 1].tick_params(axis='x', rotation=45)
            else:
                axes[0, 1].fill_between(range(len(drawdown_for_plot)), drawdown_for_plot, 0, alpha=0.3, color='red')
        except Exception as e:
            logger.warning(f"Error plotting drawdown with datetime index: {e}")
            axes[0, 1].fill_between(range(len(drawdown_for_plot)), drawdown_for_plot, 0, alpha=0.3, color='red')
        axes[0, 1].set_title('Drawdown')
        axes[0, 1].set_ylabel('Drawdown (%)')
        axes[0, 1].grid(True)
        
        # Trade PnL distribution
        trade_pnls = [t.pnl for t in self.trades]
        axes[1, 0].hist(trade_pnls, bins=20, alpha=0.7, edgecolor='black')
        axes[1, 0].axvline(0, color='red', linestyle='--', alpha=0.7)
        axes[1, 0].set_title('Trade PnL Distribution')
        axes[1, 0].set_xlabel('PnL ($)')
        axes[1, 0].set_ylabel('Frequency')
        
        # Returns heatmap by periods
        if len(self.equity_curve) > 30:
            try:
                returns = pd.Series(self.equity_curve).pct_change().dropna()
                
                # Group returns into periods for visualization
                # Use numpy array indexing to avoid datetime index issues
                period_size = 30  # Group by 30-period chunks
                n_periods = len(returns) // period_size
                
                if n_periods > 0:
                    # Truncate to complete periods and reshape
                    truncated_returns = returns.iloc[:n_periods * period_size]
                    period_returns = truncated_returns.groupby(
                        np.arange(len(truncated_returns)) // period_size
                    ).sum()
                    
                    # Create heatmap data
                    if len(period_returns) > 1:
                        # Reshape for heatmap visualization
                        heatmap_data = period_returns.values.reshape(1, -1)
                        
                        im = axes[1, 1].imshow(heatmap_data, cmap='RdYlGn', aspect='auto')
                        axes[1, 1].set_title(f'Returns by {period_size}-Period Chunks')
                        axes[1, 1].set_xlabel('Period')
                        axes[1, 1].set_ylabel('Returns')
                        
                        # Add colorbar
                        plt.colorbar(im, ax=axes[1, 1])
                        
                        # Set x-axis labels
                        axes[1, 1].set_xticks(range(len(period_returns)))
                        axes[1, 1].set_xticklabels([f'P{i+1}' for i in range(len(period_returns))])
                    else:
                        # Fallback: simple returns plot
                        axes[1, 1].plot(returns.values)
                        axes[1, 1].set_title('Returns Over Time')
                        axes[1, 1].set_xlabel('Time')
                        axes[1, 1].set_ylabel('Returns')
                else:
                    # Not enough data for periods, show simple returns
                    axes[1, 1].plot(returns.values)
                    axes[1, 1].set_title('Returns Over Time')
                    axes[1, 1].set_xlabel('Time')
                    axes[1, 1].set_ylabel('Returns')
                    
            except Exception as e:
                logger.warning(f"Could not create returns heatmap: {e}")
                # Fallback: simple returns plot
                returns = pd.Series(self.equity_curve).pct_change().dropna()
                axes[1, 1].plot(returns.values)
                axes[1, 1].set_title('Returns Over Time')
                axes[1, 1].set_xlabel('Time')
                axes[1, 1].set_ylabel('Returns')
        
        plt.tight_layout()
        plt.show()
    
    def get_trade_summary(self) -> pd.DataFrame:
        """Get summary of all trades."""
        if not self.trades:
            return pd.DataFrame()
        
        trade_data = []
        for trade in self.trades:
            trade_data.append({
                'entry_time': trade.entry_time,
                'exit_time': trade.exit_time,
                'entry_price': trade.entry_price,
                'exit_price': trade.exit_price,
                'size': trade.size,
                'side': trade.side,
                'pnl': trade.pnl,
                'pnl_pct': trade.pnl_pct,
                'fees': trade.fees,
                'exit_reason': trade.exit_reason
            })
        
        return pd.DataFrame(trade_data)
    
    def get_equity_series(self) -> pd.Series:
        """Get the equity curve as a properly indexed pandas Series.
        
        Returns:
            pd.Series: Equity curve with datetime index, or empty series if no data
        """
        if hasattr(self, 'equity_series') and not self.equity_series.empty:
            return self.equity_series.copy()
        elif hasattr(self, 'equity_curve') and self.equity_curve:
            # Fallback: create series without proper datetime index
            logger.warning("Using fallback equity series without proper datetime index")
            return pd.Series(self.equity_curve)
        else:
            return pd.Series(dtype=float)
    
    def get_equity_at_time(self, timestamp) -> float:
        """Get equity value at a specific timestamp.
        
        Args:
            timestamp: The timestamp to query
            
        Returns:
            float: Equity value at the timestamp, or NaN if not found
        """
        if hasattr(self, 'equity_series') and not self.equity_series.empty:
            try:
                return self.equity_series.loc[timestamp]
            except KeyError:
                # Try to find the nearest timestamp
                try:
                    idx = self.equity_series.index.get_indexer([timestamp], method='nearest')[0]
                    if idx >= 0:
                        return self.equity_series.iloc[idx]
                except Exception:
                    pass
        return float('nan')
    
    def print_metrics(self):
        """Print performance metrics."""
        if not self.metrics:
            logger.warning("No metrics available")
            return
        
        print("\n" + "="*50)
        print("BACKTEST RESULTS")
        print("="*50)
        
        # Trade Statistics
        print(f"Total Trades: {self.metrics['total_trades']}")
        print(f"Winning Trades: {self.metrics['winning_trades']}")
        print(f"Losing Trades: {self.metrics['losing_trades']}")
        print(f"Win Rate: {self.metrics['win_rate']:.2f}%")
        
        # Profit/Loss Analysis
        print(f"\nProfit/Loss Analysis:")
        profit_factor_display = f"{self.metrics['profit_factor']:.2f}" if self.metrics['profit_factor'] != float('inf') else "∞"
        print(f"Profit Factor: {profit_factor_display}")
        print(f"Total Wins: ${self.metrics['total_wins']:.2f}")
        print(f"Total Losses: ${self.metrics['total_losses']:.2f}")
        print(f"Average Win: ${self.metrics['avg_win']:.2f}")
        print(f"Average Loss: ${self.metrics['avg_loss']:.2f}")
        print(f"Largest Win: ${self.metrics['largest_win']:.2f}")
        print(f"Largest Loss: ${self.metrics['largest_loss']:.2f}")
        
        # Return Metrics
        print(f"\nReturn Metrics:")
        print(f"Total Return: {self.metrics['total_return']:.2f}%")
        print(f"Final Equity: ${self.metrics['final_equity']:.2f}")
        
        # Risk Metrics
        print(f"\nRisk Metrics:")
        print(f"Volatility: {self.metrics['volatility']:.2f}%")
        print(f"Max Drawdown: {self.metrics['max_drawdown']:.2f}%")
        print(f"Sharpe Ratio: {self.metrics['sharpe_ratio']:.2f}")
        print(f"Sortino Ratio: {self.metrics['sortino_ratio']:.2f}")
        print(f"Calmar Ratio: {self.metrics['calmar_ratio']:.2f}")
        
        # Cost Analysis
        print(f"\nCost Analysis:")
        print(f"Total Fees: ${self.metrics['total_fees']:.2f}")
        print(f"Total Slippage: ${self.metrics['total_slippage']:.2f}")
        
        # Profit Factor Explanation
        if self.metrics['total_losses'] > 0:
            print(f"\nProfit Factor Calculation (Industry Standard):")
            print(f"  Total Gross Profit ÷ Total Gross Loss")
            print(f"  ${self.metrics['total_wins']:.2f} ÷ ${self.metrics['total_losses']:.2f} = {self.metrics['profit_factor']:.2f}")
            print(f"  Interpretation: For every $1 lost, ${self.metrics['profit_factor']:.2f} was gained")
        else:
            print(f"\nProfit Factor: ∞ (no losing trades - perfect strategy)")


# Example usage
if __name__ == "__main__":
    import os
    
    # Skip examples in CI environments to avoid output
    if os.getenv('CI') or os.getenv('GITHUB_ACTIONS') or os.getenv('PYTEST_CURRENT_TEST'):
        print("Skipping backtester example in CI environment")
        exit(0)
    
    # Generate sample data
    np.random.seed(42)
    dates = pd.date_range('2023-01-01', periods=1000, freq='5T')
    
    # Create sample OHLCV data
    prices = 100 + np.cumsum(np.random.randn(1000) * 0.1)
    data = pd.DataFrame({
        'open': prices + np.random.randn(1000) * 0.05,
        'high': prices + np.abs(np.random.randn(1000) * 0.1),
        'low': prices - np.abs(np.random.randn(1000) * 0.1),
        'close': prices,
        'volume': np.random.randint(1000, 10000, 1000),
        'atr_14': np.random.uniform(0.5, 2.0, 1000)
    }, index=dates)
    
    # Generate sample signals
    signals = pd.Series(np.random.choice([-1, 0, 1], 1000, p=[0.1, 0.8, 0.1]), index=dates)
    
    # Run backtest
    config = BacktestConfig(
        initial_capital=10000,
        transaction_cost=0.001,
        slippage=0.0005,
        risk_per_trade=0.02
    )
    
    backtester = Backtester(config)
    results = backtester.run_backtest(data, signals)
    
    # Print results
    backtester.print_metrics()
    
    # Plot results
    backtester.plot_results()
    
    # Get trade summary
    trade_summary = backtester.get_trade_summary()
    print(f"\nFirst 5 trades:")
    print(trade_summary.head())