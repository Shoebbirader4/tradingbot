"""
Feature engineering for trading models.
Computes technical indicators and microstructure features.

ORDERBOOK FEATURES SAFETY NOTICE:
=====================================
Orderbook features are DISABLED BY DEFAULT to prevent misleading results.

Feature Types:
- Technical Indicators: Always included (RSI, MACD, Bollinger Bands, etc.)
- Microstructure Features: Always included (VWAP, volume analysis, etc.)
- Orderbook Features: OPTIONAL and controlled via include_orderbook_features parameter

Orderbook Feature Options:
1. DISABLED (default): No orderbook features - safest for backtesting
2. REAL DATA: When orderbook_data is provided with actual bid/ask levels
3. SYNTHETIC: Approximations based on OHLCV patterns (use with caution)

WARNING: Synthetic orderbook features are approximations and may not reflect 
real market microstructure. Only enable if you understand the limitations.

Real Orderbook Data Format:
- bid_price_1, bid_volume_1, ..., bid_price_n, bid_volume_n
- ask_price_1, ask_volume_1, ..., ask_price_n, ask_volume_n
- timestamp (as index)

Usage:
- Safe default: fe.engineer_features(df)  # No orderbook features
- With real data: fe.engineer_features(df, orderbook_data=real_data, include_orderbook_features=True)
- With synthetic: fe.engineer_features(df, include_orderbook_features=True)  # Use with caution
"""

import pandas as pd
import numpy as np
try:
    import pandas_ta as ta
    TA_LIBRARY = 'pandas_ta'
except ImportError:
    # Fallback to ta library if pandas_ta is not available
    import ta
    TA_LIBRARY = 'ta'
from typing import Tuple, Optional, List, Dict, Any
import logging
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Feature engineering for trading data."""
    
    def __init__(self, lookback_window: int = 60, target_horizon: int = 5, nan_threshold: float = 0.1):
        """Initialize feature engineer with library compatibility."""
        self.ta_library = TA_LIBRARY
        self.lookback_window = lookback_window
        self.target_horizon = target_horizon
        self.nan_threshold = nan_threshold
        self.scaler = StandardScaler()
        logger.info(f"Using technical analysis library: {self.ta_library}")
    
    def _get_sma(self, series: pd.Series, length: int) -> pd.Series:
        """Get SMA using available library."""
        if self.ta_library == 'pandas_ta':
            return ta.sma(series, length=length)
        else:
            return ta.trend.sma_indicator(series, window=length)
    
    def _get_ema(self, series: pd.Series, length: int) -> pd.Series:
        """Get EMA using available library."""
        if self.ta_library == 'pandas_ta':
            return ta.ema(series, length=length)
        else:
            return ta.trend.ema_indicator(series, window=length)
    
    def _get_rsi(self, series: pd.Series, length: int = 14) -> pd.Series:
        """Get RSI using available library."""
        if self.ta_library == 'pandas_ta':
            return ta.rsi(series, length=length)
        else:
            return ta.momentum.rsi(series, window=length)
    
    def _get_macd(self, series: pd.Series) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Get MACD using available library."""
        if self.ta_library == 'pandas_ta':
            macd_df = ta.macd(series)
            return macd_df['MACD_12_26_9'], macd_df['MACDs_12_26_9'], macd_df['MACDh_12_26_9']
        else:
            macd_line = ta.trend.macd(series)
            macd_signal = ta.trend.macd_signal(series)
            macd_histogram = ta.trend.macd_diff(series)
            return macd_line, macd_signal, macd_histogram
    
    def _get_bollinger_bands(self, series: pd.Series, length: int = 20) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Get Bollinger Bands using available library."""
        if self.ta_library == 'pandas_ta':
            bb_df = ta.bbands(series, length=length)
            return bb_df[f'BBL_{length}_2.0'], bb_df[f'BBM_{length}_2.0'], bb_df[f'BBU_{length}_2.0']
        else:
            bb_high = ta.volatility.bollinger_hband(series, window=length)
            bb_mid = ta.volatility.bollinger_mavg(series, window=length)
            bb_low = ta.volatility.bollinger_lband(series, window=length)
            return bb_low, bb_mid, bb_high
    
    def _get_atr(self, high: pd.Series, low: pd.Series, close: pd.Series, length: int = 14) -> pd.Series:
        """Get ATR using available library."""
        if self.ta_library == 'pandas_ta':
            return ta.atr(high, low, close, length=length)
        else:
            return ta.volatility.average_true_range(high, low, close, window=length)
    
    def _get_obv(self, close: pd.Series, volume: pd.Series) -> pd.Series:
        """Get OBV using available library."""
        if self.ta_library == 'pandas_ta':
            return ta.obv(close, volume)
        else:
            return ta.volume.on_balance_volume(close, volume)
    
        self.scaler = StandardScaler()
        self.feature_columns = []
    
    def compute_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute technical indicators with comprehensive safety checks.
        
        Args:
            df: OHLCV DataFrame
            
        Returns:
            DataFrame with indicators added
        """
        if df.empty:
            logger.warning("Empty DataFrame provided to compute_indicators")
            return df
        
        # Validate required columns
        required_cols = ['open', 'high', 'low', 'close', 'volume']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns for indicator calculation: {missing_cols}")
        
        # Check for sufficient data
        min_periods = 200  # Minimum periods for longest indicator (SMA 200)
        if len(df) < min_periods:
            logger.warning(f"Insufficient data for all indicators: {len(df)} < {min_periods} periods. "
                          f"Some indicators may have excessive NaN values.")
        
        df = df.copy()
        
        # Validate OHLCV data integrity before computing indicators
        df = self._validate_ohlcv_data(df)
        
        try:
            # Price-based indicators with error handling
            df['sma_12'] = self._safe_indicator(self._get_sma, df['close'], length=12, name='SMA_12')
            df['sma_26'] = self._safe_indicator(self._get_sma, df['close'], length=26, name='SMA_26')
            df['sma_50'] = self._safe_indicator(self._get_sma, df['close'], length=50, name='SMA_50')
            df['sma_200'] = self._safe_indicator(self._get_sma, df['close'], length=200, name='SMA_200')
            
            df['ema_12'] = self._safe_indicator(self._get_ema, df['close'], length=12, name='EMA_12')
            df['ema_26'] = self._safe_indicator(self._get_ema, df['close'], length=26, name='EMA_26')
            df['ema_50'] = self._safe_indicator(self._get_ema, df['close'], length=50, name='EMA_50')
            
            # RSI with bounds checking
            rsi_raw = self._safe_indicator(self._get_rsi, df['close'], length=14, name='RSI_14')
            df['rsi_14'] = np.clip(rsi_raw, 0, 100) if rsi_raw is not None else np.nan
            
            # MACD with error handling
            try:
                macd_line, macd_signal, macd_histogram = self._get_macd(df['close'])
                df['macd'] = macd_line if macd_line is not None else np.nan
                df['macd_signal'] = macd_signal if macd_signal is not None else np.nan
                df['macd_histogram'] = macd_histogram if macd_histogram is not None else np.nan
            except Exception as e:
                logger.warning(f"MACD calculation failed: {e}")
                df['macd'] = df['macd_signal'] = df['macd_histogram'] = np.nan
            
            # ATR with validation
            df['atr_14'] = self._safe_indicator(self._get_atr, df['high'], df['low'], df['close'], length=14, name='ATR_14')
            
            # Bollinger Bands with comprehensive error handling
            try:
                bb_lower, bb_middle, bb_upper = self._get_bollinger_bands(df['close'], length=20)
                df['bb_upper'] = bb_upper if bb_upper is not None else np.nan
                df['bb_middle'] = bb_middle if bb_middle is not None else np.nan
                df['bb_lower'] = bb_lower if bb_lower is not None else np.nan
                
                # Safe Bollinger Bands calculations with comprehensive protection
                epsilon = 1e-8
                
                # BB width with additional validation
                bb_middle_safe = np.where(np.abs(df['bb_middle']) < epsilon, epsilon, df['bb_middle'])
                df['bb_width'] = np.where(
                    (df['bb_upper'].notna()) & (df['bb_lower'].notna()) & (df['bb_middle'].notna()),
                    (df['bb_upper'] - df['bb_lower']) / bb_middle_safe,
                    np.nan
                )
                
                # BB position with range validation
                bb_range = df['bb_upper'] - df['bb_lower']
                df['bb_position'] = np.where(
                    (bb_range > epsilon) & (df['bb_upper'].notna()) & (df['bb_lower'].notna()),
                    np.clip((df['close'] - df['bb_lower']) / bb_range, 0, 1),
                    0.5  # Default to middle position
                )
                
            except Exception as e:
                logger.warning(f"Bollinger Bands calculation failed: {e}")
                df['bb_upper'] = df['bb_middle'] = df['bb_lower'] = np.nan
                df['bb_width'] = df['bb_position'] = np.nan
                df['bb_upper'] = df['bb_middle'] = df['bb_lower'] = np.nan
                df['bb_width'] = df['bb_position'] = np.nan
            
            # Volume indicators with validation
            df['obv'] = self._safe_indicator(self._get_obv, df['close'], df['volume'], name='OBV')
            df['volume_sma'] = self._safe_indicator(self._get_sma, df['volume'], length=20, name='Volume_SMA')
            
            # Safe volume ratio with additional checks
            volume_sma_safe = np.where(
                (df['volume_sma'].notna()) & (df['volume_sma'] > 1e-8),
                df['volume_sma'],
                df['volume'].rolling(20).mean().fillna(df['volume'].mean())
            )
            df['volume_ratio'] = df['volume'] / (volume_sma_safe + 1e-8)
            
            # Price action features with outlier protection
            df['returns_1'] = df['close'].pct_change(1).clip(-0.5, 0.5)  # Clip extreme returns
            df['returns_3'] = df['close'].pct_change(3).clip(-0.8, 0.8)
            df['returns_5'] = df['close'].pct_change(5).clip(-1.0, 1.0)
            df['returns_10'] = df['close'].pct_change(10).clip(-1.5, 1.5)
            
            # Rolling volatility with minimum periods
            df['volatility_10'] = df['returns_1'].rolling(10, min_periods=5).std()
            df['volatility_20'] = df['returns_1'].rolling(20, min_periods=10).std()
            
            # Price relative to moving averages with enhanced protection
            for period in [12, 26, 50]:
                sma_col = f'sma_{period}'
                if sma_col in df.columns:
                    sma_safe = np.where(
                        (df[sma_col].notna()) & (df[sma_col] > 1e-8),
                        df[sma_col],
                        df['close']  # Fallback to close price
                    )
                    df[f'price_vs_sma_{period}'] = np.clip(
                        df['close'] / sma_safe - 1,
                        -2.0, 2.0  # Clip extreme ratios
                    )
            
            # High-low ratios with enhanced validation
            df['hl_ratio'] = np.where(
                (df['high'] >= df['low']) & (df['close'] > 1e-8),
                np.clip((df['high'] - df['low']) / df['close'], 0, 1.0),
                0  # Default for invalid data
            )
            
            df['oc_ratio'] = np.where(
                df['open'] > 1e-8,
                np.clip((df['close'] - df['open']) / df['open'], -1.0, 1.0),
                0  # Default for invalid data
            )
            
            # Time-based features (safe by design)
            df['hour'] = df.index.hour
            df['day_of_week'] = df.index.dayofweek
            df['minute'] = df.index.minute
            
            # Cyclical encoding for time features
            df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
            df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
            df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
            df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
            
            # Momentum indicators with enhanced safety
            for period in [5, 10, 20]:
                shifted_close = df['close'].shift(period)
                df[f'momentum_{period}'] = np.where(
                    (shifted_close.notna()) & (shifted_close > 1e-8),
                    np.clip(df['close'] / shifted_close - 1, -2.0, 2.0),
                    0  # Default for invalid data
                )
            
            # Support/Resistance levels with validation
            df['high_20'] = df['high'].rolling(20, min_periods=10).max()
            df['low_20'] = df['low'].rolling(20, min_periods=10).min()
            
            # Safe price vs high/low calculations
            df['price_vs_high'] = np.where(
                (df['high_20'].notna()) & (df['high_20'] > 1e-8),
                np.clip(df['close'] / df['high_20'] - 1, -1.0, 0.1),
                0
            )
            
            df['price_vs_low'] = np.where(
                (df['low_20'].notna()) & (df['low_20'] > 1e-8),
                np.clip(df['close'] / df['low_20'] - 1, -0.1, 2.0),
                0
            )
            
            # Final validation of computed indicators
            self._validate_computed_indicators(df)
            
            logger.info(f"Successfully computed indicators for {len(df)} candles")
            return df
            
        except Exception as e:
            logger.error(f"Critical error in indicator computation: {e}")
            logger.error(f"DataFrame shape: {df.shape}")
            logger.error(f"DataFrame columns: {df.columns.tolist()}")
            raise ValueError(f"Indicator computation failed: {e}")
    
    def _validate_ohlcv_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate and clean OHLCV data before indicator computation."""
        # Check for negative prices or volumes
        price_cols = ['open', 'high', 'low', 'close']
        for col in price_cols:
            if col in df.columns:
                negative_count = (df[col] <= 0).sum()
                if negative_count > 0:
                    logger.warning(f"Found {negative_count} non-positive values in {col}, replacing with forward fill")
                    df[col] = df[col].where(df[col] > 0).fillna(method='ffill')
        
        # Check volume
        if 'volume' in df.columns:
            negative_volume = (df['volume'] < 0).sum()
            if negative_volume > 0:
                logger.warning(f"Found {negative_volume} negative volume values, replacing with 0")
                df['volume'] = df['volume'].clip(lower=0)
        
        # Validate OHLC relationships
        invalid_ohlc = (
            (df['high'] < df['low']) |
            (df['high'] < df['open']) |
            (df['high'] < df['close']) |
            (df['low'] > df['open']) |
            (df['low'] > df['close'])
        ).sum()
        
        if invalid_ohlc > 0:
            logger.warning(f"Found {invalid_ohlc} rows with invalid OHLC relationships")
            # Fix invalid OHLC by ensuring high >= max(O,H,L,C) and low <= min(O,H,L,C)
            df['high'] = df[['open', 'high', 'low', 'close']].max(axis=1)
            df['low'] = df[['open', 'high', 'low', 'close']].min(axis=1)
        
        return df
    
    def _safe_indicator(self, func, *args, name: str = "Unknown", **kwargs):
        """Safely compute a technical indicator with error handling."""
        try:
            result = func(*args, **kwargs)
            if result is None:
                logger.warning(f"{name} indicator returned None")
                return np.nan
            
            # Handle pandas Series/DataFrame results
            if hasattr(result, 'isna'):
                nan_count = result.isna().sum()
                if isinstance(nan_count, (int, float)) and nan_count > 0:
                    logger.debug(f"{name} indicator has {nan_count} NaN values")
                elif hasattr(nan_count, 'sum') and nan_count.sum() > 0:
                    logger.debug(f"{name} indicator has {nan_count.sum()} NaN values")
            
            return result
            
        except Exception as e:
            logger.warning(f"{name} indicator calculation failed: {e}")
            return np.nan
    
    def _validate_computed_indicators(self, df: pd.DataFrame):
        """Validate computed indicators for common issues."""
        indicator_cols = [col for col in df.columns if col not in ['open', 'high', 'low', 'close', 'volume']]
        
        for col in indicator_cols:
            if col in df.columns:
                # Check for infinite values
                inf_count = np.isinf(df[col]).sum()
                if inf_count > 0:
                    logger.warning(f"Found {inf_count} infinite values in {col}, replacing with NaN")
                    df[col] = df[col].replace([np.inf, -np.inf], np.nan)
                
                # Check for extreme values (potential calculation errors)
                if df[col].dtype in ['float64', 'float32']:
                    extreme_threshold = 1e6
                    extreme_count = (np.abs(df[col]) > extreme_threshold).sum()
                    if extreme_count > 0:
                        logger.warning(f"Found {extreme_count} extreme values (>{extreme_threshold}) in {col}")
        
        return df
    
    def compute_microstructure_features(self, df: pd.DataFrame, orderbook_data: Optional[pd.DataFrame] = None, include_orderbook_features: bool = False) -> pd.DataFrame:
        """Compute microstructure features.
        
        Args:
            df: OHLCV DataFrame
            orderbook_data: Optional order book data with columns like:
                          ['bid_price_1', 'bid_volume_1', 'ask_price_1', 'ask_volume_1', ...]
            include_orderbook_features: Whether to include orderbook-based features.
                                      If True but no real orderbook_data provided, will use synthetic features.
                                      If False, orderbook features are skipped entirely.
            
        Returns:
            DataFrame with microstructure features
        """
        df = df.copy()
        
        # VWAP (Volume Weighted Average Price) with division-by-zero protection
        typical_price = (df['high'] + df['low'] + df['close']) / 3
        df['vwap'] = (typical_price * df['volume']).cumsum() / (df['volume'].cumsum() + 1e-8)
        df['price_vs_vwap'] = df['close'] / (df['vwap'] + 1e-8) - 1
        
        # Rolling VWAP for different periods (with division-by-zero protection)
        for period in [10, 20, 50]:
            rolling_vwap = (typical_price * df['volume']).rolling(period).sum() / (df['volume'].rolling(period).sum() + 1e-8)
            df[f'vwap_{period}'] = rolling_vwap
            df[f'price_vs_vwap_{period}'] = df['close'] / (rolling_vwap + 1e-8) - 1
        
        # Volume-weighted features
        df['vw_returns'] = df['returns_1'] * df['volume']
        df['vw_volatility'] = df['vw_returns'].rolling(20).std()
        
        # Volume profile features (with division-by-zero protection)
        df['volume_sma_ratio'] = df['volume'] / (df['volume'].rolling(20).mean() + 1e-8)
        df['volume_ema_ratio'] = df['volume'] / (df['volume'].ewm(span=20).mean() + 1e-8)
        
        # Tick-based features (approximated from OHLCV)
        df['tick_direction'] = np.where(df['close'] > df['close'].shift(1), 1, 
                                       np.where(df['close'] < df['close'].shift(1), -1, 0))
        df['tick_imbalance'] = df['tick_direction'].rolling(20).mean()
        df['tick_imbalance_ema'] = df['tick_direction'].ewm(span=20).mean()
        
        # Price efficiency measures
        df['price_efficiency'] = abs(df['close'] - df['open']) / (df['high'] - df['low'] + 1e-8)
        df['intrabar_momentum'] = (df['close'] - df['open']) / (df['high'] - df['low'] + 1e-8)
        
        # Volume-price relationship
        df['volume_price_trend'] = df['volume'].rolling(10).corr(df['close'].rolling(10).mean())
        
        # Order flow approximation
        # Estimate buying vs selling pressure from intrabar data
        df['buying_pressure'] = np.where(df['close'] > df['open'], 
                                        df['volume'] * ((df['close'] - df['low']) / (df['high'] - df['low'] + 1e-8)),
                                        df['volume'] * 0.3)  # Assume 30% buying when price down
        
        df['selling_pressure'] = df['volume'] - df['buying_pressure']
        df['order_flow_imbalance'] = (df['buying_pressure'] - df['selling_pressure']) / (df['volume'] + 1e-8)
        
        # Add orderbook features only if explicitly requested
        if include_orderbook_features:
            if orderbook_data is not None and not orderbook_data.empty:
                logger.info("Adding real orderbook features from provided data")
                df = self._add_orderbook_features(df, orderbook_data)
            else:
                logger.warning("Orderbook features requested but no real data provided - using synthetic approximations")
                logger.warning("Synthetic orderbook features are approximations and may not reflect real market microstructure")
                df = self._add_orderbook_features(df, None)
        else:
            logger.debug("Orderbook features disabled - skipping orderbook feature generation")
        
        return df
    
    def _add_orderbook_features(self, df: pd.DataFrame, orderbook_data: pd.DataFrame) -> pd.DataFrame:
        """Add order book features.
        
        Args:
            df: OHLCV DataFrame
            orderbook_data: Order book data with columns ['timestamp', 'bids', 'asks', 'bid_price', 'ask_price', 'bid_volume', 'ask_volume']
        
        Returns:
            DataFrame with orderbook features added
        """
        if orderbook_data is not None and not orderbook_data.empty:
            # Real orderbook features implementation
            df = self._compute_real_orderbook_features(df, orderbook_data)
        else:
            # Synthetic features based on price action (more realistic than random)
            df = self._compute_synthetic_orderbook_features(df)
        
        return df
    
    def _compute_real_orderbook_features(self, df: pd.DataFrame, orderbook_data: pd.DataFrame) -> pd.DataFrame:
        """Compute real orderbook features from actual orderbook data with comprehensive safety checks.
        
        Expected orderbook_data format:
        - timestamp: datetime index
        - bid_price_1, bid_volume_1, ..., bid_price_n, bid_volume_n: top n bid levels
        - ask_price_1, ask_volume_1, ..., ask_price_n, ask_volume_n: top n ask levels
        """
        if orderbook_data.empty:
            logger.warning("Empty orderbook data provided")
            return self._compute_synthetic_orderbook_features(df)
        
        # Validate required orderbook columns
        required_cols = ['bid_price_1', 'bid_volume_1', 'ask_price_1', 'ask_volume_1']
        missing_cols = [col for col in required_cols if col not in orderbook_data.columns]
        if missing_cols:
            logger.error(f"Missing required orderbook columns: {missing_cols}")
            logger.warning("Falling back to synthetic orderbook features")
            return self._compute_synthetic_orderbook_features(df)
        
        try:
            # Align orderbook data with OHLCV data
            orderbook_aligned = orderbook_data.reindex(df.index, method='ffill')
            
            # Validate aligned data
            if orderbook_aligned.empty:
                logger.warning("No orderbook data after alignment, using synthetic features")
                return self._compute_synthetic_orderbook_features(df)
            
            # Safe bid-ask spread calculation
            bid_price = orderbook_aligned['bid_price_1']
            ask_price = orderbook_aligned['ask_price_1']
            
            # Validate bid/ask prices
            invalid_prices = (
                (bid_price <= 0) | (ask_price <= 0) | 
                (bid_price >= ask_price) | 
                (bid_price.isna()) | (ask_price.isna())
            )
            
            if invalid_prices.sum() > 0:
                logger.warning(f"Found {invalid_prices.sum()} invalid bid/ask price pairs")
                # Use forward fill for invalid prices
                bid_price = bid_price.where(~invalid_prices).fillna(method='ffill')
                ask_price = ask_price.where(~invalid_prices).fillna(method='ffill')
            
            # Safe spread calculations with bounds checking
            spread_abs = np.clip(ask_price - bid_price, 0, df['close'] * 0.1)  # Max 10% spread
            df['bid_ask_spread_abs'] = spread_abs
            
            close_safe = np.where(df['close'] > 1e-8, df['close'], df['close'].fillna(method='ffill'))
            df['bid_ask_spread'] = np.clip(spread_abs / close_safe, 0, 0.1)  # Max 10% relative spread
            
            # Safe order imbalance calculation
            bid_volume_cols = [col for col in orderbook_aligned.columns if 'bid_volume' in col]
            ask_volume_cols = [col for col in orderbook_aligned.columns if 'ask_volume' in col]
            
            if bid_volume_cols and ask_volume_cols:
                total_bid_volume = orderbook_aligned[bid_volume_cols].fillna(0).sum(axis=1)
                total_ask_volume = orderbook_aligned[ask_volume_cols].fillna(0).sum(axis=1)
                
                # Prevent division by zero and clip extreme imbalances
                total_volume = total_bid_volume + total_ask_volume
                df['order_imbalance'] = np.where(
                    total_volume > 1e-8,
                    np.clip((total_bid_volume - total_ask_volume) / total_volume, -0.95, 0.95),
                    0  # Neutral when no volume
                )
            else:
                logger.warning("No bid/ask volume columns found, setting order_imbalance to 0")
                df['order_imbalance'] = 0
            
            # Safe mid price calculation
            mid_price = (bid_price + ask_price) / 2
            
            # Validate mid price
            invalid_mid = (mid_price <= 0) | (mid_price.isna())
            if invalid_mid.sum() > 0:
                logger.warning(f"Found {invalid_mid.sum()} invalid mid prices")
                mid_price = mid_price.where(~invalid_mid, df['close'])
            
            # Safe mid-close deviation
            df['mid_close_deviation'] = np.clip(
                (mid_price - df['close']) / close_safe,
                -0.1, 0.1  # Max 10% deviation
            )
            
            # Safe depth imbalance calculation
            bid_volume_1 = orderbook_aligned['bid_volume_1'].fillna(0)
            ask_volume_1 = orderbook_aligned['ask_volume_1'].fillna(0)
            
            bid_depth = bid_volume_1 * np.clip(bid_price, 0, df['close'] * 10)  # Reasonable price bounds
            ask_depth = ask_volume_1 * np.clip(ask_price, 0, df['close'] * 10)
            
            total_depth = bid_depth + ask_depth
            df['depth_imbalance'] = np.where(
                total_depth > 1e-8,
                np.clip((bid_depth - ask_depth) / total_depth, -0.95, 0.95),
                0
            )
            
            # Safe price impact estimation
            mid_price_safe = np.where(mid_price > 1e-8, mid_price, df['close'])
            
            df['price_impact_buy'] = np.clip(
                (ask_price - mid_price) / mid_price_safe,
                0, 0.05  # Max 5% price impact
            )
            
            df['price_impact_sell'] = np.clip(
                (mid_price - bid_price) / mid_price_safe,
                0, 0.05  # Max 5% price impact
            )
            
            # Safe orderbook slope calculation
            if 'bid_price_2' in orderbook_aligned.columns and 'ask_price_2' in orderbook_aligned.columns:
                bid_price_2 = orderbook_aligned['bid_price_2'].fillna(bid_price * 0.999)  # Reasonable fallback
                ask_price_2 = orderbook_aligned['ask_price_2'].fillna(ask_price * 1.001)
                
                # Validate level 2 prices
                bid_price_1_safe = np.where(bid_price > 1e-8, bid_price, df['close'])
                ask_price_1_safe = np.where(ask_price > 1e-8, ask_price, df['close'])
                
                df['bid_slope'] = np.clip(
                    (bid_price - bid_price_2) / bid_price_1_safe,
                    0, 0.01  # Max 1% slope
                )
                
                df['ask_slope'] = np.clip(
                    (ask_price_2 - ask_price) / ask_price_1_safe,
                    0, 0.01  # Max 1% slope
                )
            else:
                # Estimate slopes from spread
                df['bid_slope'] = df['bid_ask_spread'] / 4  # Rough approximation
                df['ask_slope'] = df['bid_ask_spread'] / 4
            
            # Final validation of orderbook features
            orderbook_features = ['bid_ask_spread', 'bid_ask_spread_abs', 'order_imbalance', 
                                'mid_close_deviation', 'depth_imbalance', 'price_impact_buy', 
                                'price_impact_sell', 'bid_slope', 'ask_slope']
            
            for feature in orderbook_features:
                if feature in df.columns:
                    # Replace any remaining infinite or extreme values
                    df[feature] = df[feature].replace([np.inf, -np.inf], np.nan)
                    
                    # Check for extreme values
                    extreme_mask = np.abs(df[feature]) > 10
                    if extreme_mask.sum() > 0:
                        logger.warning(f"Clipping {extreme_mask.sum()} extreme values in {feature}")
                        df[feature] = df[feature].clip(-10, 10)
            
            logger.info("Successfully computed real orderbook features")
            return df
            
        except Exception as e:
            logger.error(f"Error computing real orderbook features: {e}")
            logger.warning("Falling back to synthetic orderbook features")
            return self._compute_synthetic_orderbook_features(df)
    
    def _compute_synthetic_orderbook_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute synthetic orderbook features based on price action with enhanced safety.
        
        These features approximate orderbook behavior using OHLCV data patterns.
        More realistic than pure random numbers, with comprehensive safety checks.
        
        WARNING: These are approximations and may not reflect real market microstructure.
        """
        logger.warning("Computing SYNTHETIC orderbook features - these are approximations only!")
        
        if df.empty:
            logger.error("Cannot compute synthetic orderbook features on empty DataFrame")
            return df
        
        try:
            # Safe volatility calculation with minimum periods
            returns = df['close'].pct_change().clip(-0.5, 0.5)  # Clip extreme returns
            volatility = returns.rolling(20, min_periods=5).std().fillna(0.01)  # Default volatility
            
            # Synthetic bid-ask spread based on volatility with realistic bounds
            base_spread = 0.0005  # 0.05% base spread
            volatility_component = np.clip(volatility * 2, 0, 0.008)  # Max 0.8% vol component
            df['bid_ask_spread'] = np.clip(
                base_spread + volatility_component,
                0.0001,  # Min 0.01% spread
                0.02     # Max 2% spread (very wide)
            )
            
            # Absolute spread
            df['bid_ask_spread_abs'] = df['bid_ask_spread'] * df['close']
            
            # Synthetic order imbalance based on price momentum with safety
            price_momentum = df['close'].pct_change(5).fillna(0).clip(-0.2, 0.2)  # 5-period momentum
            
            # Safe volume momentum calculation
            volume_mean = df['volume'].rolling(20, min_periods=5).mean()
            volume_ratio = np.where(
                volume_mean > 0,
                df['volume'] / volume_mean,
                1.0  # Neutral ratio when no historical volume
            )
            volume_momentum = np.clip(volume_ratio - 1, -2, 2)  # Clip extreme volume changes
            
            # Combine momentum signals with realistic scaling
            momentum_signal = np.tanh(price_momentum * 10) * 0.3  # Scale to [-0.3, 0.3]
            volume_signal = np.tanh(volume_momentum * 0.5) * 0.2   # Scale to [-0.2, 0.2]
            
            df['order_imbalance'] = np.clip(
                momentum_signal + volume_signal,
                -0.8, 0.8  # Realistic imbalance bounds
            )
            
            # Synthetic mid-close deviation based on intrabar price action
            # Use OHLC to estimate where close is relative to intrabar range
            close_safe = np.where(df['close'] > 1e-8, df['close'], df['close'].fillna(method='ffill'))
            high_low_mid = (df['high'] + df['low']) / 2
            
            df['mid_close_deviation'] = np.clip(
                (df['close'] - high_low_mid) / close_safe,
                -0.05, 0.05  # Max 5% deviation from mid
            )
            
            # Synthetic depth imbalance based on volume and price action
            price_change = df['close'].pct_change().fillna(0).clip(-0.1, 0.1)
            volume_factor = np.clip(volume_ratio, 0.1, 5.0)  # Reasonable volume bounds
            
            depth_signal = price_change * np.log(volume_factor) * 0.3  # Log to reduce extreme values
            df['depth_imbalance'] = np.clip(depth_signal, -0.5, 0.5)
            
            # Synthetic price impact based on volatility and liquidity proxy
            # Higher volatility and lower volume suggest higher impact
            liquidity_proxy = np.clip(volume_ratio, 0.1, 10.0)  # Volume as liquidity proxy
            base_impact = df['bid_ask_spread'] / 2
            volatility_impact = np.clip(volatility * 0.5, 0, 0.01)  # Max 1% vol impact
            liquidity_impact = np.clip(0.001 / liquidity_proxy, 0, 0.005)  # Inverse liquidity
            
            df['price_impact_buy'] = np.clip(
                base_impact + volatility_impact + liquidity_impact,
                0.00005,  # Min impact
                0.02      # Max 2% impact
            )
            df['price_impact_sell'] = df['price_impact_buy']  # Symmetric for synthetic
            
            # Synthetic orderbook slopes based on volatility and spread
            slope_base = np.clip(volatility * 0.05, 0.0001, 0.005)  # 0.01% to 0.5%
            spread_component = df['bid_ask_spread'] * 0.2  # Slope related to spread
            
            df['bid_slope'] = np.clip(slope_base + spread_component, 0.0001, 0.01)
            df['ask_slope'] = df['bid_slope']  # Symmetric for synthetic
            
            # Apply intelligent smoothing to reduce noise while preserving signal
            smoothing_window = 3
            synthetic_features = [
                'order_imbalance', 'depth_imbalance', 'mid_close_deviation',
                'price_impact_buy', 'price_impact_sell'
            ]
            
            for col in synthetic_features:
                if col in df.columns:
                    # Use exponential smoothing instead of simple rolling mean
                    df[col] = df[col].ewm(span=smoothing_window, adjust=False).mean()
            
            # Final validation and cleanup
            synthetic_cols = [
                'bid_ask_spread', 'bid_ask_spread_abs', 'order_imbalance',
                'mid_close_deviation', 'depth_imbalance', 'price_impact_buy',
                'price_impact_sell', 'bid_slope', 'ask_slope'
            ]
            
            for col in synthetic_cols:
                if col in df.columns:
                    # Replace any NaN values with reasonable defaults
                    if col == 'bid_ask_spread':
                        df[col] = df[col].fillna(0.001)  # 0.1% default spread
                    elif col == 'bid_ask_spread_abs':
                        df[col] = df[col].fillna(df['close'] * 0.001)
                    elif 'imbalance' in col or 'deviation' in col:
                        df[col] = df[col].fillna(0)  # Neutral default
                    elif 'impact' in col or 'slope' in col:
                        df[col] = df[col].fillna(0.001)  # Small positive default
                    
                    # Final safety check for infinite values
                    df[col] = df[col].replace([np.inf, -np.inf], df[col].median())
            
            logger.info("Successfully computed synthetic orderbook features (approximations)")
            logger.warning("Remember: Synthetic orderbook features are approximations and may not reflect real market behavior")
            
            return df
            
        except Exception as e:
            logger.error(f"Error computing synthetic orderbook features: {e}")
            # Return DataFrame with default synthetic features
            default_features = {
                'bid_ask_spread': 0.001,
                'bid_ask_spread_abs': df['close'] * 0.001 if 'close' in df.columns else 1.0,
                'order_imbalance': 0,
                'mid_close_deviation': 0,
                'depth_imbalance': 0,
                'price_impact_buy': 0.001,
                'price_impact_sell': 0.001,
                'bid_slope': 0.001,
                'ask_slope': 0.001
            }
            
            for feature, default_value in default_features.items():
                df[feature] = default_value
            
            logger.warning("Used default values for synthetic orderbook features due to computation error")
            return df
    
    def create_targets(self, df: pd.DataFrame, return_threshold: float = 0.002) -> pd.DataFrame:
        """Create prediction targets.
        
        Args:
            df: DataFrame with features
            return_threshold: Threshold for classification target
            
        Returns:
            DataFrame with targets added
        """
        df = df.copy()
        
        # Forward returns (with division-by-zero protection)
        df['target_return'] = df['close'].shift(-self.target_horizon) / (df['close'] + 1e-8) - 1
        
        # Classification target
        df['target_class'] = (df['target_return'] > return_threshold).astype(int)
        
        # Multi-class target (up/down/sideways)
        df['target_multiclass'] = np.where(df['target_return'] > return_threshold, 2,
                                          np.where(df['target_return'] < -return_threshold, 0, 1))
        
        logger.info(f"Created targets with {df['target_class'].sum()} positive samples out of {len(df)}")
        return df
    
    def build_sequences(self, df: pd.DataFrame, feature_cols: List[str], 
                       max_sequences: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Build sequences for LSTM/RNN models with memory optimization.
        
        Args:
            df: DataFrame with features and targets
            feature_cols: List of feature column names
            max_sequences: Maximum number of sequences to build (for memory efficiency)
            
        Returns:
            Tuple of (X_sequences, y)
        """
        # Remove rows with NaN targets
        df_clean = df.dropna(subset=['target_class'])
        
        # Calculate number of possible sequences
        n_possible_sequences = len(df_clean) - self.lookback_window
        
        # Limit sequences if needed for memory
        if max_sequences and n_possible_sequences > max_sequences:
            logger.warning(f"Limiting sequences to {max_sequences} (from {n_possible_sequences}) for memory efficiency")
            # Use most recent data
            df_clean = df_clean.tail(max_sequences + self.lookback_window)
            n_possible_sequences = max_sequences
        
        # Pre-allocate arrays for memory efficiency
        try:
            n_features = len(feature_cols)
            X_sequences = np.zeros((n_possible_sequences, self.lookback_window, n_features), dtype=np.float32)
            y = np.zeros(n_possible_sequences, dtype=np.float32)
            
            valid_count = 0
            for i in range(self.lookback_window, len(df_clean)):
                # Get sequence of features
                sequence = df_clean[feature_cols].iloc[i-self.lookback_window:i].values
                target = df_clean['target_class'].iloc[i]
                
                if not np.isnan(sequence).any() and not np.isnan(target):
                    X_sequences[valid_count] = sequence
                    y[valid_count] = target
                    valid_count += 1
            
            # Trim to actual valid sequences
            X_sequences = X_sequences[:valid_count]
            y = y[:valid_count]
            
            logger.info(f"Built {len(X_sequences)} sequences of length {self.lookback_window}")
            return X_sequences, y
            
        except MemoryError as e:
            logger.error(f"Memory error building sequences: {e}")
            logger.info("Attempting with reduced dataset...")
            
            # Fallback: Use only last 2000 samples
            df_reduced = df_clean.tail(2000 + self.lookback_window)
            return self.build_sequences(df_reduced, feature_cols, max_sequences=2000)
    
    def prepare_features(self, df: pd.DataFrame, fit_scaler: bool = True) -> Tuple[pd.DataFrame, List[str]]:
        """Prepare features for ML models.
        
        Args:
            df: DataFrame with raw features
            fit_scaler: Whether to fit the scaler
            
        Returns:
            Tuple of (processed_df, feature_columns)
        """
        df = df.copy()
        
        # Select feature columns (exclude OHLCV and targets)
        exclude_cols = ['open', 'high', 'low', 'close', 'volume', 
                       'target_return', 'target_class', 'target_multiclass']
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        
        # Remove columns with too many NaNs (with detailed tracking)
        nan_threshold = self.nan_threshold
        original_feature_count = len(feature_cols)
        removed_features = []
        
        logger.info(f"Starting NaN filtering with threshold {nan_threshold*100:.1f}% on {original_feature_count} features")
        
        for col in feature_cols.copy():
            nan_count = df[col].isna().sum()
            nan_pct = nan_count / len(df) if len(df) > 0 else 0
            
            if nan_pct > nan_threshold:
                feature_cols.remove(col)
                removed_features.append({
                    'feature': col,
                    'nan_count': nan_count,
                    'nan_percentage': nan_pct * 100,
                    'total_rows': len(df)
                })
                logger.warning(f"Removed {col}: {nan_count}/{len(df)} NaN values ({nan_pct*100:.1f}%)")
        
        # Enhanced check for empty features with detailed diagnostics
        if not feature_cols:
            logger.error("CRITICAL: All features removed due to excessive NaN values!")
            logger.error(f"Original features: {original_feature_count}")
            logger.error(f"NaN threshold: {nan_threshold*100:.1f}%")
            logger.error(f"Data rows: {len(df)}")
            
            # Log details of removed features
            logger.error("Removed features breakdown:")
            for removed in removed_features:
                logger.error(f"  - {removed['feature']}: {removed['nan_count']}/{removed['total_rows']} "
                           f"NaN values ({removed['nan_percentage']:.1f}%)")
            
            # Provide actionable suggestions
            suggestions = [
                f"1) Increase NaN threshold above {max(r['nan_percentage'] for r in removed_features):.1f}%",
                "2) Use data with fewer missing values",
                "3) Improve data quality and feature engineering",
                "4) Check if data loading/processing is correct",
                f"5) Consider using configure_nan_threshold() to adjust from {nan_threshold*100:.1f}%"
            ]
            
            error_msg = (f"No features remaining after NaN filtering. "
                        f"All {original_feature_count} features were removed due to excessive NaN values "
                        f"(threshold: {nan_threshold*100:.1f}%). "
                        f"Suggestions: {'; '.join(suggestions)}")
            
            logger.error(error_msg)
            raise ValueError(error_msg)
        
        # Log successful filtering results
        removed_count = len(removed_features)
        retention_rate = (len(feature_cols) / original_feature_count) * 100
        
        logger.info(f"NaN filtering complete: retained {len(feature_cols)}/{original_feature_count} features "
                   f"({retention_rate:.1f}% retention rate)")
        
        if removed_count > 0:
            logger.info(f"Removed {removed_count} features due to >{nan_threshold*100:.1f}% NaN values")
        
        # Warn if retention rate is low
        if retention_rate < 50:
            logger.warning(f"Low feature retention rate ({retention_rate:.1f}%). "
                          f"Consider adjusting NaN threshold or improving data quality.")
        
        # Forward fill remaining NaNs
        logger.debug(f"Forward filling NaN values in {len(feature_cols)} features")
        df[feature_cols] = df[feature_cols].fillna(method='ffill')
        
        # Check remaining NaN values before dropping rows
        remaining_nans = df[feature_cols].isna().sum().sum()
        if remaining_nans > 0:
            logger.debug(f"Found {remaining_nans} NaN values after forward fill, dropping affected rows")
        
        # Drop remaining NaN rows
        original_row_count = len(df)
        df = df.dropna(subset=feature_cols)
        dropped_rows = original_row_count - len(df)
        
        # Enhanced check for empty data with detailed diagnostics
        if df.empty:
            logger.error("CRITICAL: No data remaining after dropping NaN rows!")
            logger.error(f"Original rows: {original_row_count}")
            logger.error(f"Dropped rows: {dropped_rows}")
            logger.error(f"Features checked: {len(feature_cols)}")
            logger.error(f"Features: {feature_cols[:10]}{'...' if len(feature_cols) > 10 else ''}")
            
            error_msg = (f"No data remaining after dropping NaN rows. "
                        f"All {original_row_count} rows contained NaN values in the selected features. "
                        f"This suggests severe data quality issues. "
                        f"Consider: 1) Checking data loading process, "
                        f"2) Using different imputation strategies, "
                        f"3) Adjusting feature engineering parameters, "
                        f"4) Using a higher NaN threshold ({self.nan_threshold*100:.1f}% -> higher).")
            
            logger.error(error_msg)
            raise ValueError(error_msg)
        
        # Log data retention statistics
        if dropped_rows > 0:
            retention_rate = (len(df) / original_row_count) * 100
            logger.info(f"Dropped {dropped_rows}/{original_row_count} rows with NaN values "
                       f"({retention_rate:.1f}% data retention)")
            
            # Warn if data retention is low
            if retention_rate < 70:
                logger.warning(f"Low data retention rate ({retention_rate:.1f}%). "
                              f"Consider improving data quality or feature engineering.")
        
        # Final safety checks before scaling
        if not feature_cols:
            raise ValueError("No features available for scaling - this should not happen after previous checks")
        
        if df.empty:
            raise ValueError("No data available for scaling - this should not happen after previous checks")
        
        # Check for any remaining data quality issues
        feature_data = df[feature_cols]
        if feature_data.isna().any().any():
            remaining_nans = feature_data.isna().sum().sum()
            logger.warning(f"Found {remaining_nans} remaining NaN values before scaling - this may cause issues")
        
        # Scale features (now safe since we know feature_cols is not empty and df is not empty)
        logger.debug(f"Scaling {len(feature_cols)} features for {len(df)} samples")
        
        try:
            if fit_scaler:
                df[feature_cols] = self.scaler.fit_transform(df[feature_cols])
                logger.debug("Fitted and transformed features with scaler")
            else:
                df[feature_cols] = self.scaler.transform(df[feature_cols])
                logger.debug("Transformed features with existing scaler")
        except Exception as e:
            logger.error(f"Scaling failed: {e}")
            logger.error(f"Feature columns: {feature_cols}")
            logger.error(f"Data shape: {df[feature_cols].shape}")
            logger.error(f"Data types: {df[feature_cols].dtypes.to_dict()}")
            raise ValueError(f"Feature scaling failed: {e}. Check data quality and feature types.")
        
        self.feature_columns = feature_cols
        logger.info(f"Successfully prepared {len(feature_cols)} features for {len(df)} samples")
        
        return df, feature_cols
    
    def get_feature_statistics(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Get statistics about features and data quality.
        
        Args:
            df: DataFrame with features
            
        Returns:
            Dictionary with feature statistics
        """
        exclude_cols = ['open', 'high', 'low', 'close', 'volume', 
                       'target_return', 'target_class', 'target_multiclass']
        potential_features = [col for col in df.columns if col not in exclude_cols]
        
        stats = {
            'total_rows': len(df),
            'potential_features': len(potential_features),
            'nan_threshold': self.nan_threshold,
            'feature_quality': {}
        }
        
        for col in potential_features:
            nan_count = df[col].isna().sum()
            nan_pct = nan_count / len(df) if len(df) > 0 else 0
            
            stats['feature_quality'][col] = {
                'nan_count': nan_count,
                'nan_percentage': nan_pct * 100,
                'would_be_removed': nan_pct > self.nan_threshold,
                'data_type': str(df[col].dtype)
            }
        
        # Summary statistics
        removable_features = sum(1 for info in stats['feature_quality'].values() if info['would_be_removed'])
        stats['summary'] = {
            'features_would_be_removed': removable_features,
            'features_would_remain': len(potential_features) - removable_features,
            'removal_percentage': (removable_features / len(potential_features) * 100) if potential_features else 0
        }
        
        return stats
    
    def configure_nan_threshold(self, threshold: float):
        """Configure the NaN threshold for feature filtering.
        
        Args:
            threshold: Maximum fraction of NaN values allowed per feature (0.0 to 1.0)
        """
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"NaN threshold must be between 0.0 and 1.0, got {threshold}")
        
        old_threshold = self.nan_threshold
        self.nan_threshold = threshold
        logger.info(f"Updated NaN threshold from {old_threshold*100:.1f}% to {threshold*100:.1f}%")
    
    def validate_feature_quality(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Comprehensive validation of feature quality and safety.
        
        Args:
            df: DataFrame with computed features
            
        Returns:
            Dictionary with validation results and recommendations
        """
        validation_results = {
            'total_rows': len(df),
            'total_features': 0,
            'issues': [],
            'warnings': [],
            'recommendations': [],
            'feature_stats': {},
            'overall_quality': 'unknown'
        }
        
        if df.empty:
            validation_results['issues'].append("DataFrame is empty")
            validation_results['overall_quality'] = 'critical'
            return validation_results
        
        # Identify feature columns (exclude OHLCV and targets)
        exclude_cols = ['open', 'high', 'low', 'close', 'volume', 
                       'target_return', 'target_class', 'target_multiclass']
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        validation_results['total_features'] = len(feature_cols)
        
        if not feature_cols:
            validation_results['issues'].append("No feature columns found")
            validation_results['overall_quality'] = 'critical'
            return validation_results
        
        # Analyze each feature
        problematic_features = 0
        warning_features = 0
        
        for col in feature_cols:
            feature_stats = {
                'dtype': str(df[col].dtype),
                'nan_count': 0,
                'nan_percentage': 0,
                'inf_count': 0,
                'zero_count': 0,
                'unique_values': 0,
                'extreme_values': 0,
                'issues': [],
                'quality_score': 100
            }
            
            try:
                # Basic statistics
                feature_stats['nan_count'] = df[col].isna().sum()
                feature_stats['nan_percentage'] = (feature_stats['nan_count'] / len(df)) * 100
                feature_stats['unique_values'] = df[col].nunique()
                feature_stats['zero_count'] = (df[col] == 0).sum()
                
                # Check for infinite values
                if df[col].dtype in ['float64', 'float32']:
                    feature_stats['inf_count'] = np.isinf(df[col]).sum()
                    
                    # Check for extreme values
                    if not df[col].isna().all():
                        q99 = df[col].quantile(0.99)
                        q01 = df[col].quantile(0.01)
                        extreme_threshold = max(abs(q99), abs(q01)) * 100  # 100x the 99th percentile
                        if extreme_threshold > 0:
                            feature_stats['extreme_values'] = (np.abs(df[col]) > extreme_threshold).sum()
                
                # Quality assessment
                if feature_stats['nan_percentage'] > self.nan_threshold * 100:
                    feature_stats['issues'].append(f"High NaN rate: {feature_stats['nan_percentage']:.1f}%")
                    feature_stats['quality_score'] -= 30
                    problematic_features += 1
                
                if feature_stats['inf_count'] > 0:
                    feature_stats['issues'].append(f"Contains {feature_stats['inf_count']} infinite values")
                    feature_stats['quality_score'] -= 20
                    problematic_features += 1
                
                if feature_stats['extreme_values'] > len(df) * 0.01:  # More than 1% extreme values
                    feature_stats['issues'].append(f"Contains {feature_stats['extreme_values']} extreme values")
                    feature_stats['quality_score'] -= 15
                    warning_features += 1
                
                if feature_stats['unique_values'] <= 1:
                    feature_stats['issues'].append("Constant or near-constant values")
                    feature_stats['quality_score'] -= 25
                    problematic_features += 1
                
                if feature_stats['zero_count'] > len(df) * 0.9:  # More than 90% zeros
                    feature_stats['issues'].append(f"Mostly zeros: {feature_stats['zero_count']}/{len(df)}")
                    feature_stats['quality_score'] -= 10
                    warning_features += 1
                
                # Determine feature quality level
                if feature_stats['quality_score'] >= 80:
                    feature_stats['quality_level'] = 'good'
                elif feature_stats['quality_score'] >= 60:
                    feature_stats['quality_level'] = 'acceptable'
                elif feature_stats['quality_score'] >= 40:
                    feature_stats['quality_level'] = 'poor'
                else:
                    feature_stats['quality_level'] = 'critical'
                
            except Exception as e:
                feature_stats['issues'].append(f"Analysis failed: {e}")
                feature_stats['quality_score'] = 0
                feature_stats['quality_level'] = 'critical'
                problematic_features += 1
            
            validation_results['feature_stats'][col] = feature_stats
        
        # Overall assessment
        total_features = len(feature_cols)
        if problematic_features > total_features * 0.5:
            validation_results['overall_quality'] = 'critical'
            validation_results['issues'].append(f"More than 50% of features have critical issues ({problematic_features}/{total_features})")
        elif problematic_features > total_features * 0.2:
            validation_results['overall_quality'] = 'poor'
            validation_results['warnings'].append(f"Significant number of problematic features ({problematic_features}/{total_features})")
        elif warning_features > total_features * 0.3:
            validation_results['overall_quality'] = 'acceptable'
            validation_results['warnings'].append(f"Some features have quality issues ({warning_features}/{total_features})")
        else:
            validation_results['overall_quality'] = 'good'
        
        # Generate recommendations
        if problematic_features > 0:
            validation_results['recommendations'].append(f"Consider increasing NaN threshold from {self.nan_threshold*100:.1f}%")
            validation_results['recommendations'].append("Review feature engineering parameters")
            validation_results['recommendations'].append("Check data quality and preprocessing steps")
        
        if warning_features > 0:
            validation_results['recommendations'].append("Consider additional data cleaning")
            validation_results['recommendations'].append("Review outlier detection and handling")
        
        # Add summary statistics
        validation_results['summary'] = {
            'good_features': sum(1 for stats in validation_results['feature_stats'].values() 
                               if stats['quality_level'] == 'good'),
            'acceptable_features': sum(1 for stats in validation_results['feature_stats'].values() 
                                     if stats['quality_level'] == 'acceptable'),
            'poor_features': sum(1 for stats in validation_results['feature_stats'].values() 
                               if stats['quality_level'] == 'poor'),
            'critical_features': sum(1 for stats in validation_results['feature_stats'].values() 
                                   if stats['quality_level'] == 'critical'),
            'avg_nan_percentage': np.mean([stats['nan_percentage'] for stats in validation_results['feature_stats'].values()]),
            'total_inf_values': sum(stats['inf_count'] for stats in validation_results['feature_stats'].values()),
            'total_extreme_values': sum(stats['extreme_values'] for stats in validation_results['feature_stats'].values())
        }
        
        return validation_results
    
    def print_feature_quality_report(self, df: pd.DataFrame):
        """Print a comprehensive feature quality report.
        
        Args:
            df: DataFrame with computed features
        """
        validation = self.validate_feature_quality(df)
        
        print("\n" + "="*60)
        print("FEATURE QUALITY REPORT")
        print("="*60)
        
        print(f"Total Rows: {validation['total_rows']:,}")
        print(f"Total Features: {validation['total_features']}")
        print(f"Overall Quality: {validation['overall_quality'].upper()}")
        
        if validation['summary']:
            summary = validation['summary']
            print(f"\nFeature Quality Distribution:")
            print(f"  Good:       {summary['good_features']:3d} ({summary['good_features']/validation['total_features']*100:.1f}%)")
            print(f"  Acceptable: {summary['acceptable_features']:3d} ({summary['acceptable_features']/validation['total_features']*100:.1f}%)")
            print(f"  Poor:       {summary['poor_features']:3d} ({summary['poor_features']/validation['total_features']*100:.1f}%)")
            print(f"  Critical:   {summary['critical_features']:3d} ({summary['critical_features']/validation['total_features']*100:.1f}%)")
            
            print(f"\nData Quality Metrics:")
            print(f"  Avg NaN Rate:     {summary['avg_nan_percentage']:.2f}%")
            print(f"  Total Inf Values: {summary['total_inf_values']:,}")
            print(f"  Extreme Values:   {summary['total_extreme_values']:,}")
        
        if validation['issues']:
            print(f"\n🚨 CRITICAL ISSUES ({len(validation['issues'])}):")
            for issue in validation['issues']:
                print(f"  • {issue}")
        
        if validation['warnings']:
            print(f"\n⚠️  WARNINGS ({len(validation['warnings'])}):")
            for warning in validation['warnings']:
                print(f"  • {warning}")
        
        if validation['recommendations']:
            print(f"\n💡 RECOMMENDATIONS:")
            for rec in validation['recommendations']:
                print(f"  • {rec}")
        
        # Show worst features
        if validation['feature_stats']:
            worst_features = sorted(
                validation['feature_stats'].items(),
                key=lambda x: x[1]['quality_score']
            )[:5]
            
            print(f"\n📊 FEATURES NEEDING ATTENTION (Top 5):")
            for feature, stats in worst_features:
                print(f"  {feature:25s} | Score: {stats['quality_score']:3d} | {', '.join(stats['issues'][:2])}")
        
        print("="*60)
    
    def engineer_features(self, 
                         df: pd.DataFrame, 
                         return_threshold: float = 0.002,
                         orderbook_data: Optional[pd.DataFrame] = None,
                         include_orderbook_features: bool = False,
                         validate_quality: bool = True) -> pd.DataFrame:
        """Complete feature engineering pipeline with comprehensive safety checks.
        
        Args:
            df: Raw OHLCV DataFrame
            return_threshold: Threshold for classification target
            orderbook_data: Optional orderbook data for microstructure features
            include_orderbook_features: Whether to include orderbook-based features.
                                      Set to True only if you have real orderbook data or 
                                      explicitly want synthetic approximations.
            validate_quality: Whether to perform feature quality validation
            
        Returns:
            DataFrame with all features and targets
        """
        logger.info("Starting comprehensive feature engineering pipeline")
        
        # Input validation
        if df.empty:
            raise ValueError("Cannot engineer features on empty DataFrame")
        
        required_cols = ['open', 'high', 'low', 'close', 'volume']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required OHLCV columns: {missing_cols}")
        
        original_rows = len(df)
        logger.info(f"Processing {original_rows:,} rows of OHLCV data")
        
        # Stage 1: Compute technical indicators
        logger.info("Stage 1/4: Computing technical indicators...")
        try:
            df = self.compute_indicators(df)
            logger.info("✓ Technical indicators computed successfully")
        except Exception as e:
            logger.error(f"Failed to compute technical indicators: {e}")
            raise ValueError(f"Technical indicator computation failed: {e}")
        
        # Stage 2: Compute microstructure features
        logger.info("Stage 2/4: Computing microstructure features...")
        try:
            df = self.compute_microstructure_features(df, orderbook_data, include_orderbook_features)
            logger.info("✓ Microstructure features computed successfully")
        except Exception as e:
            logger.error(f"Failed to compute microstructure features: {e}")
            raise ValueError(f"Microstructure feature computation failed: {e}")
        
        # Stage 3: Create prediction targets
        logger.info("Stage 3/4: Creating prediction targets...")
        try:
            df = self.create_targets(df, return_threshold)
            logger.info("✓ Prediction targets created successfully")
        except Exception as e:
            logger.error(f"Failed to create targets: {e}")
            raise ValueError(f"Target creation failed: {e}")
        
        # Stage 4: Prepare and validate features
        logger.info("Stage 4/4: Preparing and validating features...")
        try:
            df, feature_cols = self.prepare_features(df)
            final_rows = len(df)
            retention_rate = (final_rows / original_rows) * 100
            
            logger.info(f"✓ Features prepared successfully")
            logger.info(f"✓ Data retention: {final_rows:,}/{original_rows:,} rows ({retention_rate:.1f}%)")
            
        except Exception as e:
            logger.error(f"Failed to prepare features: {e}")
            raise ValueError(f"Feature preparation failed: {e}")
        
        # Optional quality validation
        if validate_quality:
            logger.info("Performing feature quality validation...")
            try:
                validation = self.validate_feature_quality(df)
                
                if validation['overall_quality'] == 'critical':
                    logger.error("CRITICAL: Feature quality validation failed!")
                    logger.error("Issues found:")
                    for issue in validation['issues']:
                        logger.error(f"  • {issue}")
                    
                    # Still return the data but warn user
                    logger.warning("Returning data despite quality issues - use with caution!")
                
                elif validation['overall_quality'] in ['poor', 'acceptable']:
                    logger.warning(f"Feature quality is {validation['overall_quality']}")
                    if validation['warnings']:
                        for warning in validation['warnings']:
                            logger.warning(f"  • {warning}")
                
                else:
                    logger.info(f"✓ Feature quality validation passed ({validation['overall_quality']})")
                
                # Log summary statistics
                if 'summary' in validation:
                    summary = validation['summary']
                    logger.info(f"Feature quality distribution: "
                              f"Good: {summary['good_features']}, "
                              f"Acceptable: {summary['acceptable_features']}, "
                              f"Poor: {summary['poor_features']}, "
                              f"Critical: {summary['critical_features']}")
                
            except Exception as e:
                logger.warning(f"Feature quality validation failed: {e}")
                logger.warning("Continuing without validation...")
        
        # Final safety check
        if not feature_cols:
            raise ValueError("No features remaining after processing - check data quality and parameters")
        
        if df.empty:
            raise ValueError("No data remaining after processing - check data quality and parameters")
        
        # Log final statistics
        logger.info("="*50)
        logger.info("FEATURE ENGINEERING COMPLETE")
        logger.info("="*50)
        logger.info(f"Final dataset: {len(df):,} samples × {len(feature_cols)} features")
        logger.info(f"Data retention: {retention_rate:.1f}%")
        logger.info(f"NaN threshold used: {self.nan_threshold*100:.1f}%")
        
        if include_orderbook_features:
            orderbook_type = "real" if orderbook_data is not None and not orderbook_data.empty else "synthetic"
            logger.info(f"Orderbook features: {orderbook_type}")
        else:
            logger.info("Orderbook features: disabled")
        
        logger.info("="*50)
        
        return df
    
    def safe_feature_computation(self, df: pd.DataFrame, computation_func, *args, **kwargs):
        """Safely execute feature computation with error handling and NaN management.
        
        Args:
            df: Input DataFrame
            computation_func: Function to compute features
            *args, **kwargs: Arguments for the computation function
            
        Returns:
            DataFrame with computed features, handling any errors gracefully
        """
        try:
            # Store original state
            original_cols = set(df.columns)
            original_rows = len(df)
            
            # Execute computation
            result_df = computation_func(df, *args, **kwargs)
            
            # Validate result
            if result_df is None or result_df.empty:
                logger.warning(f"Feature computation returned empty result, returning original DataFrame")
                return df
            
            # Check for new columns (features)
            new_cols = set(result_df.columns) - original_cols
            if new_cols:
                logger.debug(f"Added {len(new_cols)} new features: {list(new_cols)[:5]}{'...' if len(new_cols) > 5 else ''}")
                
                # Validate new features for common issues
                for col in new_cols:
                    if col in result_df.columns:
                        # Check for all NaN
                        if result_df[col].isna().all():
                            logger.warning(f"Feature {col} is all NaN, removing")
                            result_df = result_df.drop(columns=[col])
                            continue
                        
                        # Check for infinite values
                        inf_count = np.isinf(result_df[col]).sum()
                        if inf_count > 0:
                            logger.warning(f"Feature {col} has {inf_count} infinite values, replacing with NaN")
                            result_df[col] = result_df[col].replace([np.inf, -np.inf], np.nan)
            
            # Check for row count changes
            if len(result_df) != original_rows:
                logger.warning(f"Feature computation changed row count: {original_rows} -> {len(result_df)}")
            
            return result_df
            
        except Exception as e:
            logger.error(f"Feature computation failed: {e}")
            logger.warning("Returning original DataFrame due to computation error")
            return df
    
    def fetch_and_integrate_orderbook_data(self, 
                                          symbol: str, 
                                          timeframe: str,
                                          ccxt_client) -> Optional[pd.DataFrame]:
        """Fetch orderbook data and prepare it for feature engineering.
        
        Args:
            symbol: Trading symbol
            timeframe: Timeframe to match OHLCV data
            ccxt_client: CCXT client instance
            
        Returns:
            Processed orderbook DataFrame or None if not available
        """
        try:
            # Try to fetch historical orderbook data
            orderbook_df = ccxt_client.fetch_historical_orderbooks(symbol, timeframe)
            
            if orderbook_df.empty:
                logger.info("No historical orderbook data available, will use synthetic features")
                return None
            
            logger.info(f"Fetched {len(orderbook_df)} orderbook snapshots")
            return orderbook_df
            
        except Exception as e:
            logger.warning(f"Failed to fetch orderbook data: {e}")
            return None
    
    def create_orderbook_features_from_snapshots(self, 
                                               ohlcv_df: pd.DataFrame,
                                               symbol: str,
                                               ccxt_client) -> pd.DataFrame:
        """Create features using live orderbook snapshots.
        
        This method can be used for live trading to get real-time orderbook features.
        
        Args:
            ohlcv_df: OHLCV DataFrame
            symbol: Trading symbol
            ccxt_client: CCXT client instance
            
        Returns:
            DataFrame with orderbook features added
        """
        try:
            # Fetch current orderbook
            orderbook = ccxt_client.fetch_order_book(symbol, limit=10)
            processed_ob = ccxt_client.process_orderbook_snapshot(orderbook)
            
            # Create a single-row DataFrame for the latest timestamp
            latest_timestamp = ohlcv_df.index[-1]
            
            orderbook_features = {
                'bid_ask_spread': processed_ob.get('spread_pct', 0.001),
                'order_imbalance': processed_ob.get('order_imbalance', 0),
                'mid_close_deviation': 0,  # Would need close price to calculate
                'depth_imbalance': processed_ob.get('order_imbalance', 0),
                'price_impact_buy': processed_ob.get('spread_pct', 0.001) / 2,
                'price_impact_sell': processed_ob.get('spread_pct', 0.001) / 2,
            }
            
            # Add features to the latest row
            for feature, value in orderbook_features.items():
                ohlcv_df.loc[latest_timestamp, feature] = value
            
            # Forward fill for missing values
            for feature in orderbook_features.keys():
                if feature in ohlcv_df.columns:
                    ohlcv_df[feature] = ohlcv_df[feature].fillna(method='ffill')
            
            logger.info("Added real-time orderbook features")
            return ohlcv_df
            
        except Exception as e:
            logger.error(f"Failed to add real-time orderbook features: {e}")
            return ohlcv_df


# Example usage (SAFE - uses synthetic data if real data not available)
if __name__ == "__main__":
    import os
    
    # Skip examples in CI environments to avoid output
    if os.getenv('CI') or os.getenv('GITHUB_ACTIONS') or os.getenv('PYTEST_CURRENT_TEST'):
        print("Skipping feature engineering example in CI environment")
        exit(0)
    
    print("Feature Engineering Example")
    print("="*40)
    
    try:
        # Try to load real data first
        data_file = "data/BTC_USDT_5m.csv"
        try:
            df = pd.read_csv(data_file, index_col=0, parse_dates=True)
            print(f"✓ Loaded real data from {data_file}")
        except FileNotFoundError:
            print(f"⚠️  Real data file not found: {data_file}")
            print("Creating synthetic OHLCV data for demonstration...")
            
            # Create synthetic data
            np.random.seed(42)
            n_samples = 1000
            dates = pd.date_range('2023-01-01', periods=n_samples, freq='5T')
            
            # Generate realistic price data
            returns = np.random.normal(0.0001, 0.015, n_samples)
            log_prices = np.cumsum(returns)
            prices = 45000 * np.exp(log_prices)
            
            df = pd.DataFrame({
                'open': prices + np.random.normal(0, 10, n_samples),
                'high': prices + np.abs(np.random.normal(20, 15, n_samples)),
                'low': prices - np.abs(np.random.normal(20, 15, n_samples)),
                'close': prices,
                'volume': np.random.randint(100, 5000, n_samples)
            }, index=dates)
            
            # Ensure OHLC relationships are valid
            df['high'] = np.maximum.reduce([df['open'], df['high'], df['close']])
            df['low'] = np.minimum.reduce([df['open'], df['low'], df['close']])
            
            print(f"✓ Created {len(df)} synthetic candles")
        
        # Initialize feature engineer
        print("\nInitializing feature engineer...")
        fe = FeatureEngineer(lookback_window=60, target_horizon=5)
        print(f"✓ Lookback window: {fe.lookback_window}, Target horizon: {fe.target_horizon}")
        
        # Engineer features (without orderbook features for safety)
        print("\nEngineering features...")
        print("⚠️  Orderbook features disabled by default (use include_orderbook_features=True to enable)")
        df_features = fe.engineer_features(df, return_threshold=0.002, include_orderbook_features=False)
        
        print(f"\nResults:")
        print(f"  Original data: {len(df)} rows")
        print(f"  Features data: {len(df_features)} rows")
        print(f"  Feature count: {len(fe.feature_columns)}")
        print(f"  Target distribution: {df_features['target_class'].value_counts().to_dict()}")
        
        # Show some feature examples
        print(f"\nSample features (first 10):")
        for i, feature in enumerate(fe.feature_columns[:10]):
            print(f"  {i+1:2d}. {feature}")
        if len(fe.feature_columns) > 10:
            print(f"  ... and {len(fe.feature_columns) - 10} more")
        
        # Build sequences for LSTM (if enough data)
        if len(df_features) > fe.lookback_window:
            print(f"\nBuilding sequences for LSTM...")
            X_seq, y_seq = fe.build_sequences(df_features, fe.feature_columns)
            print(f"  Sequences shape: {X_seq.shape}")
            print(f"  Targets shape: {y_seq.shape}")
            print(f"  ✓ Ready for sequence model training")
        else:
            print(f"\n⚠️  Not enough data for sequences (need > {fe.lookback_window} samples)")
        
        print(f"\n✅ Feature engineering example completed successfully!")
        
    except Exception as e:
        print(f"❌ Error in feature engineering example: {e}")
        import traceback
        traceback.print_exc()
    
    print("="*40)