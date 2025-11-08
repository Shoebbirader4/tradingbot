"""
Tests for data fetching functionality.

SAFETY NOTE: These tests use mock data and safe mock clients.
No live API calls or real trading operations are performed.
"""

import pytest
import pandas as pd
from unittest.mock import Mock, patch
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from connectors.ccxt_client import CCXTClient
from data.loader import DataLoader

# Import safe test mocks
from test_mocks import MockCCXTClient, create_mock_ohlcv_data


class TestCCXTClient:
    """Test CCXT client functionality."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.mock_exchange = Mock()
        
    def test_client_initialization(self):
        """Test client initialization with mock."""
        # Use safe mock client
        client = MockCCXTClient()
        assert client.exchange_name == 'binance'
        assert client.is_mock == True
    
    def test_fetch_ohlcv_success(self):
        """Test successful OHLCV fetch with safe mock."""
        client = MockCCXTClient()
        df = client.fetch_ohlcv('BTC/USDT', '5m', limit=3)
        
        assert len(df) == 3
        assert list(df.columns) == ['open', 'high', 'low', 'close', 'volume']
        assert df.iloc[0]['close'] > 0  # Realistic price
        assert df.iloc[-1]['close'] > 0  # Realistic price
        
        # Verify OHLC relationships
        for _, row in df.iterrows():
            assert row['high'] >= max(row['open'], row['close'])
            assert row['low'] <= min(row['open'], row['close'])
    
    @patch('connectors.ccxt_client.ccxt')
    def test_fetch_ohlcv_empty_response(self, mock_ccxt):
        """Test handling of empty OHLCV response."""
        mock_ccxt.binance.return_value = self.mock_exchange
        self.mock_exchange.load_markets.return_value = {}
        self.mock_exchange.fetch_ohlcv.return_value = []
        
        client = CCXTClient()
        df = client.fetch_ohlcv('BTC/USDT', '5m', limit=100)
        
        assert df.empty
    
    @patch('connectors.ccxt_client.ccxt')
    def test_fetch_historical_data(self, mock_ccxt):
        """Test historical data fetching."""
        mock_ccxt.binance.return_value = self.mock_exchange
        self.mock_exchange.load_markets.return_value = {}
        
        # Mock multiple chunks of data
        mock_ohlcv_chunk1 = [
            [1640995200000, 47000, 47500, 46500, 47200, 1000],
            [1640995500000, 47200, 47600, 46800, 47400, 1200]
        ]
        mock_ohlcv_chunk2 = [
            [1640995800000, 47400, 47800, 47000, 47300, 900]
        ]
        
        self.mock_exchange.fetch_ohlcv.side_effect = [mock_ohlcv_chunk1, mock_ohlcv_chunk2, []]
        
        client = CCXTClient()
        df = client.fetch_historical_data('BTC/USDT', '5m', days=1)
        
        assert len(df) == 3
        assert df.iloc[0]['close'] == 47200
        assert df.iloc[-1]['close'] == 47300


class TestDataLoader:
    """Test data loader functionality."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.loader = DataLoader('test_data/')
        
        # Create sample data
        self.sample_data = pd.DataFrame({
            'open': [100, 101, 102, 103, 104],
            'high': [105, 106, 107, 108, 109],
            'low': [95, 96, 97, 98, 99],
            'close': [102, 103, 104, 105, 106],
            'volume': [1000, 1100, 1200, 1300, 1400]
        }, index=pd.date_range('2023-01-01', periods=5, freq='5T'))
    
    def test_clean_ohlcv_data(self):
        """Test OHLCV data cleaning."""
        # Add some invalid data
        dirty_data = self.sample_data.copy()
        dirty_data.loc[dirty_data.index[1], 'high'] = 90  # High < Low
        dirty_data.loc[dirty_data.index[2], 'volume'] = -100  # Negative volume
        
        cleaned_data = self.loader._clean_ohlcv_data(dirty_data)
        
        # Should remove invalid rows
        assert len(cleaned_data) == 3
        assert all(cleaned_data['high'] >= cleaned_data['low'])
        assert all(cleaned_data['volume'] >= 0)
    
    def test_split_data(self):
        """Test data splitting."""
        train_df, val_df, test_df = self.loader.split_data(self.sample_data, 0.6, 0.2)
        
        assert len(train_df) == 3  # 60% of 5
        assert len(val_df) == 1   # 20% of 5
        assert len(test_df) == 1  # 20% of 5
        
        # Check chronological order
        assert train_df.index[-1] < val_df.index[0]
        assert val_df.index[-1] < test_df.index[0]
    
    def test_create_walk_forward_splits(self):
        """Test walk-forward splits creation."""
        # Create larger dataset
        large_data = pd.DataFrame({
            'close': range(1000)
        }, index=pd.date_range('2023-01-01', periods=1000, freq='5T'))
        
        splits = self.loader.create_walk_forward_splits(
            large_data, n_splits=3, train_size=100, test_size=50
        )
        
        assert len(splits) == 3
        
        for i, (train_df, test_df) in enumerate(splits):
            assert len(train_df) == 100
            assert len(test_df) == 50
            # Check that test follows train
            assert train_df.index[-1] < test_df.index[0]


class TestDataIntegration:
    """Integration tests for data pipeline."""
    
    @pytest.mark.integration
    def test_full_data_pipeline(self):
        """Test complete data pipeline from fetch to features."""
        # This would require actual exchange connection
        # For now, test with mock data
        
        # Create mock OHLCV data
        dates = pd.date_range('2023-01-01', periods=1000, freq='5T')
        mock_data = pd.DataFrame({
            'open': 50000 + pd.Series(range(1000)).cumsum() * 0.1,
            'high': 50000 + pd.Series(range(1000)).cumsum() * 0.1 + 100,
            'low': 50000 + pd.Series(range(1000)).cumsum() * 0.1 - 100,
            'close': 50000 + pd.Series(range(1000)).cumsum() * 0.1 + 50,
            'volume': pd.Series(range(1000, 2000))
        }, index=dates)
        
        # Test data loading
        loader = DataLoader()
        cleaned_data = loader._clean_ohlcv_data(mock_data)
        
        assert len(cleaned_data) == len(mock_data)
        assert not cleaned_data.isna().any().any()
        
        # Test data splitting
        train_df, val_df, test_df = loader.split_data(cleaned_data)
        
        total_samples = len(train_df) + len(val_df) + len(test_df)
        assert total_samples == len(cleaned_data)


if __name__ == "__main__":
    pytest.main([__file__])