"""
Mock utilities for safe testing without live API calls or real trading.
"""

import pandas as pd
import numpy as np
from unittest.mock import Mock, MagicMock, patch
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
import json


class MockCCXTClient:
    """Mock CCXT client for safe testing."""
    
    def __init__(self, exchange_name: str = 'binance'):
        self.exchange_name = exchange_name
        self.exchange = Mock()
        self.is_mock = True
        
    def fetch_ohlcv(self, symbol: str, timeframe: str = '5m', 
                    since: Optional[int] = None, limit: int = 1000) -> pd.DataFrame:
        """Mock OHLCV data generation."""
        # Generate realistic synthetic data
        np.random.seed(42)  # Consistent for testing
        
        # Create time index
        if since:
            start_time = pd.to_datetime(since, unit='ms')
        else:
            start_time = datetime.now() - timedelta(days=30)
        
        dates = pd.date_range(start_time, periods=limit, freq='5T')
        
        # Generate price data with trend and volatility
        returns = np.random.normal(0.0001, 0.015, limit)
        log_prices = np.cumsum(returns)
        base_price = 45000
        prices = base_price * np.exp(log_prices)
        
        df = pd.DataFrame({
            'open': prices + np.random.normal(0, 10, limit),
            'high': prices + np.abs(np.random.normal(20, 15, limit)),
            'low': prices - np.abs(np.random.normal(20, 15, limit)),
            'close': prices,
            'volume': np.random.randint(100, 5000, limit)
        }, index=dates)
        
        # Ensure OHLC relationships
        df['high'] = np.maximum.reduce([df['open'], df['high'], df['close']])
        df['low'] = np.minimum.reduce([df['open'], df['low'], df['close']])
        
        return df
    
    def fetch_historical_data(self, symbol: str, timeframe: str = '5m', days: int = 365) -> pd.DataFrame:
        """Mock historical data."""
        total_periods = days * 24 * 12  # 5-minute periods
        return self.fetch_ohlcv(symbol, timeframe, limit=min(total_periods, 10000))
    
    def fetch_order_book(self, symbol: str, limit: int = 100) -> Dict:
        """Mock order book data."""
        base_price = 50000
        spread = base_price * 0.0001  # 0.01% spread
        
        bids = [[base_price - spread/2 - i*0.1, np.random.uniform(0.1, 5.0)] 
                for i in range(limit)]
        asks = [[base_price + spread/2 + i*0.1, np.random.uniform(0.1, 5.0)] 
                for i in range(limit)]
        
        return {
            'bids': bids,
            'asks': asks,
            'timestamp': int(datetime.now().timestamp() * 1000),
            'datetime': datetime.now().isoformat(),
            'nonce': None
        }
    
    def fetch_ticker(self, symbol: str) -> Dict:
        """Mock ticker data."""
        price = 50000 + np.random.normal(0, 100)
        return {
            'symbol': symbol,
            'last': price,
            'bid': price - 0.5,
            'ask': price + 0.5,
            'high': price + 50,
            'low': price - 50,
            'volume': np.random.uniform(1000, 10000),
            'timestamp': int(datetime.now().timestamp() * 1000)
        }
    
    def place_order(self, symbol: str, order_type: str, side: str, 
                   amount: float, price: Optional[float] = None) -> Dict:
        """Mock order placement (SAFE - no real orders)."""
        return {
            'id': f'mock_order_{datetime.now().timestamp()}',
            'symbol': symbol,
            'type': order_type,
            'side': side,
            'amount': amount,
            'price': price or self.fetch_ticker(symbol)['last'],
            'status': 'closed',
            'filled': amount,
            'timestamp': int(datetime.now().timestamp() * 1000)
        }
    
    def get_balance(self) -> Dict:
        """Mock balance data."""
        return {
            'USDT': {'free': 10000.0, 'used': 0.0, 'total': 10000.0},
            'BTC': {'free': 0.0, 'used': 0.0, 'total': 0.0}
        }
    
    def get_open_orders(self, symbol: Optional[str] = None) -> List[Dict]:
        """Mock open orders (empty for safety)."""
        return []
    
    def cancel_order(self, order_id: str, symbol: str) -> Dict:
        """Mock order cancellation."""
        return {
            'id': order_id,
            'symbol': symbol,
            'status': 'canceled',
            'timestamp': int(datetime.now().timestamp() * 1000)
        }


class MockRiskManager:
    """Mock risk manager for testing."""
    
    def __init__(self, initial_capital: float = 10000):
        self.initial_capital = initial_capital
        self.kill_switch_active = False
        self.position_count = 0
        self.total_exposure = 0.0
        self.realized_pnl = 0.0
        self.unrealized_pnl = 0.0
        
    def can_trade(self) -> bool:
        """Mock trading permission."""
        return not self.kill_switch_active
    
    def calculate_position_size(self, price: float, atr: float, available_capital: float) -> float:
        """Mock position size calculation."""
        risk_amount = available_capital * 0.02  # 2% risk
        stop_distance = atr * 2.0
        return risk_amount / stop_distance if stop_distance > 0 else 0
    
    def should_kill_switch(self) -> bool:
        """Mock kill switch check."""
        return self.kill_switch_active
    
    def on_position_opened(self, position):
        """Mock position opened event."""
        self.position_count += 1
        self.total_exposure += position.size * position.entry_price
    
    def on_position_closed(self, position, realized_pnl: float):
        """Mock position closed event."""
        self.position_count = max(0, self.position_count - 1)
        self.total_exposure = max(0, self.total_exposure - position.size * position.entry_price)
        self.realized_pnl += realized_pnl
    
    def update_metrics(self, **kwargs):
        """Mock metrics update."""
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
    
    def get_risk_report(self) -> Dict[str, Any]:
        """Mock risk report."""
        return {
            'current_equity': self.initial_capital + self.realized_pnl + self.unrealized_pnl,
            'realized_pnl': self.realized_pnl,
            'unrealized_pnl': self.unrealized_pnl,
            'position_count': self.position_count,
            'total_exposure': self.total_exposure,
            'kill_switch_active': self.kill_switch_active,
            'can_trade': self.can_trade()
        }
    
    def reset_kill_switch(self):
        """Mock kill switch reset."""
        self.kill_switch_active = False


def create_mock_ohlcv_data(n_samples: int = 1000, symbol: str = 'BTC/USDT') -> pd.DataFrame:
    """Create realistic mock OHLCV data for testing."""
    np.random.seed(42)  # Consistent for testing
    
    # Generate time series
    dates = pd.date_range('2023-01-01', periods=n_samples, freq='5T')
    
    # Generate price data with realistic patterns
    returns = np.random.normal(0.0001, 0.015, n_samples)
    log_prices = np.cumsum(returns)
    base_price = 45000
    prices = base_price * np.exp(log_prices)
    
    # Add some trend and cycles
    trend = np.linspace(0, 0.1, n_samples)
    cycle = 0.05 * np.sin(np.linspace(0, 4*np.pi, n_samples))
    prices = prices * (1 + trend + cycle)
    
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
    
    return df


def create_mock_features_data(ohlcv_df: pd.DataFrame) -> pd.DataFrame:
    """Create mock features data from OHLCV."""
    df = ohlcv_df.copy()
    
    # Add some basic technical indicators (simplified)
    df['sma_20'] = df['close'].rolling(20).mean()
    df['rsi_14'] = 50 + np.random.normal(0, 15, len(df))  # Mock RSI
    df['volume_ratio'] = df['volume'] / df['volume'].rolling(20).mean()
    
    # Add target
    df['target_return'] = df['close'].shift(-5) / df['close'] - 1
    df['target_class'] = (df['target_return'] > 0.002).astype(int)
    
    return df.dropna()


def mock_model_predictions(n_samples: int, positive_rate: float = 0.3) -> np.ndarray:
    """Generate mock model predictions."""
    np.random.seed(42)
    
    # Create realistic prediction distribution
    predictions = np.random.beta(2, 5, n_samples)  # Skewed towards lower values
    
    # Adjust to achieve desired positive rate
    threshold = np.percentile(predictions, (1 - positive_rate) * 100)
    predictions = np.where(predictions > threshold, 
                          np.random.uniform(0.6, 0.9, n_samples),
                          np.random.uniform(0.1, 0.4, n_samples))
    
    return predictions


class SafeTestEnvironment:
    """Context manager for safe testing environment."""
    
    def __init__(self):
        self.patches = []
        self.mock_client = MockCCXTClient()
        self.mock_risk_manager = MockRiskManager()
    
    def __enter__(self):
        """Enter safe test environment."""
        # Patch dangerous functions
        self.patches.extend([
            patch('src.connectors.ccxt_client.CCXTClient', return_value=self.mock_client),
            patch('src.execution.risk.RiskManager', return_value=self.mock_risk_manager),
        ])
        
        for p in self.patches:
            p.start()
        
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit safe test environment."""
        for p in self.patches:
            p.stop()


# Example usage and testing
if __name__ == "__main__":
    import os
    
    # Skip examples in CI environments to avoid output
    if os.getenv('CI') or os.getenv('GITHUB_ACTIONS') or os.getenv('PYTEST_CURRENT_TEST'):
        print("Skipping test mocks example in CI environment")
        exit(0)
    
    print("Test Mocks Example - Safe Testing Utilities")
    print("="*50)
    
    # Test mock CCXT client
    print("Testing Mock CCXT Client:")
    mock_client = MockCCXTClient()
    
    # Safe OHLCV data generation
    df = mock_client.fetch_ohlcv('BTC/USDT', '5m', limit=100)
    print(f"✓ Generated {len(df)} mock OHLCV candles")
    print(f"  Price range: ${df['close'].min():.0f} - ${df['close'].max():.0f}")
    
    # Safe order book
    orderbook = mock_client.fetch_order_book('BTC/USDT')
    print(f"✓ Generated mock orderbook with {len(orderbook['bids'])} levels")
    
    # Safe order placement (no real orders)
    order = mock_client.place_order('BTC/USDT', 'market', 'buy', 0.001)
    print(f"✓ Mock order placed: {order['id']} (SAFE - no real order)")
    
    # Test mock risk manager
    print(f"\nTesting Mock Risk Manager:")
    risk_mgr = MockRiskManager()
    print(f"✓ Can trade: {risk_mgr.can_trade()}")
    print(f"✓ Position size for $50k, ATR $1k: {risk_mgr.calculate_position_size(50000, 1000, 10000):.6f}")
    
    # Test safe environment
    print(f"\nTesting Safe Environment:")
    with SafeTestEnvironment() as env:
        print("✓ Safe test environment active")
        print("✓ All dangerous functions are mocked")
    
    print(f"\n✅ All test mocks working safely!")
    print("="*50)