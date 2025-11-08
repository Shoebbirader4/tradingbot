"""
Tests for feature engineering functionality.

SAFETY NOTE: These tests use synthetic data generated with fixed random seeds.
No live market data or real trading operations are performed.
"""

import pytest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from data.features import FeatureEngineer


class TestFeatureEngineer:
    """Test feature engineering functionality."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.fe = FeatureEngineer(lookback_window=20, target_horizon=5)
        
        # Create sample OHLCV data
        np.random.seed(42)
        n_samples = 200
        dates = pd.date_range('2023-01-01', periods=n_samples, freq='5T')
        
        # Generate realistic price data
        returns = np.random.normal(0, 0.01, n_samples)
        prices = 50000 * np.exp(np.cumsum(returns))
        
        self.sample_data = pd.DataFrame({
            'open': prices + np.random.normal(0, 10, n_samples),
            'high': prices + np.abs(np.random.normal(0, 20, n_samples)),
            'low': prices - np.abs(np.random.normal(0, 20, n_samples)),
            'close': prices,
            'volume': np.random.randint(1000, 10000, n_samples)
        }, index=dates)
        
        # Ensure OHLC relationships are valid
        self.sample_data['high'] = np.maximum.reduce([
            self.sample_data['open'], 
            self.sample_data['high'], 
            self.sample_data['low'], 
            self.sample_data['close']
        ])
        self.sample_data['low'] = np.minimum.reduce([
            self.sample_data['open'], 
            self.sample_data['high'], 
            self.sample_data['low'], 
            self.sample_data['close']
        ])
    
    def test_compute_indicators(self):
        """Test technical indicator computation."""
        df_with_indicators = self.fe.compute_indicators(self.sample_data)
        
        # Check that indicators are added
        expected_indicators = [
            'sma_12', 'sma_26', 'sma_50', 'ema_12', 'ema_26', 'rsi_14',
            'macd', 'atr_14', 'bb_upper', 'bb_lower', 'obv'
        ]
        
        for indicator in expected_indicators:
            assert indicator in df_with_indicators.columns
        
        # Check that indicators have reasonable values
        assert not df_with_indicators['sma_12'].iloc[-50:].isna().all()
        assert 0 <= df_with_indicators['rsi_14'].iloc[-50:].max() <= 100
        assert df_with_indicators['atr_14'].iloc[-50:].min() >= 0
    
    def test_create_targets(self):
        """Test target creation."""
        df_with_targets = self.fe.create_targets(self.sample_data, return_threshold=0.01)
        
        # Check target columns exist
        assert 'target_return' in df_with_targets.columns
        assert 'target_class' in df_with_targets.columns
        assert 'target_multiclass' in df_with_targets.columns
        
        # Check target values are reasonable
        assert df_with_targets['target_class'].isin([0, 1]).all()
        assert df_with_targets['target_multiclass'].isin([0, 1, 2]).all()
        
        # Check that we have some positive and negative examples
        assert df_with_targets['target_class'].sum() > 0
        assert (df_with_targets['target_class'] == 0).sum() > 0
    
    def test_build_sequences(self):
        """Test sequence building for LSTM."""
        # First add indicators and targets
        df_features = self.fe.compute_indicators(self.sample_data)
        df_features = self.fe.create_targets(df_features)
        df_features, feature_cols = self.fe.prepare_features(df_features)
        
        X_seq, y_seq = self.fe.build_sequences(df_features, feature_cols)
        
        # Check sequence shapes
        expected_samples = len(df_features) - self.fe.lookback_window
        assert X_seq.shape[0] <= expected_samples  # May be less due to NaN removal
        assert X_seq.shape[1] == self.fe.lookback_window
        assert X_seq.shape[2] == len(feature_cols)
        assert len(y_seq) == X_seq.shape[0]
        
        # Check that sequences don't contain NaN
        assert not np.isnan(X_seq).any()
        assert not np.isnan(y_seq).any()
    
    def test_prepare_features(self):
        """Test feature preparation."""
        df_with_indicators = self.fe.compute_indicators(self.sample_data)
        df_prepared, feature_cols = self.fe.prepare_features(df_with_indicators)
        
        # Check that OHLCV columns are excluded
        ohlcv_cols = ['open', 'high', 'low', 'close', 'volume']
        for col in ohlcv_cols:
            assert col not in feature_cols
        
        # Check that features are scaled (mean should be close to 0)
        feature_means = df_prepared[feature_cols].mean()
        assert abs(feature_means.mean()) < 0.1  # Should be close to 0 after scaling
        
        # Check no NaN values in final features
        assert not df_prepared[feature_cols].isna().any().any()
    
    def test_engineer_features_pipeline(self):
        """Test complete feature engineering pipeline."""
        df_engineered = self.fe.engineer_features(self.sample_data, return_threshold=0.01)
        
        # Check that all components are present
        assert 'target_class' in df_engineered.columns
        assert 'target_return' in df_engineered.columns
        assert len(self.fe.feature_columns) > 0
        
        # Check data quality
        assert not df_engineered[self.fe.feature_columns].isna().any().any()
        assert len(df_engineered) > 0
        
        # Check target distribution
        target_dist = df_engineered['target_class'].value_counts()
        assert len(target_dist) == 2  # Should have both 0 and 1
        assert target_dist.min() > 0   # Should have at least some of each class
    
    def test_time_features(self):
        """Test time-based feature creation."""
        df_with_indicators = self.fe.compute_indicators(self.sample_data)
        
        # Check time features
        time_features = ['hour', 'day_of_week', 'minute', 'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos']
        for feature in time_features:
            assert feature in df_with_indicators.columns
        
        # Check cyclical encoding
        assert -1 <= df_with_indicators['hour_sin'].min() <= 1
        assert -1 <= df_with_indicators['hour_cos'].min() <= 1
        assert -1 <= df_with_indicators['dow_sin'].min() <= 1
        assert -1 <= df_with_indicators['dow_cos'].min() <= 1
    
    def test_momentum_features(self):
        """Test momentum feature creation."""
        df_with_indicators = self.fe.compute_indicators(self.sample_data)
        
        momentum_features = ['momentum_5', 'momentum_10', 'momentum_20']
        for feature in momentum_features:
            assert feature in df_with_indicators.columns
        
        # Check that momentum features are reasonable
        for feature in momentum_features:
            values = df_with_indicators[feature].dropna()
            assert len(values) > 0
            # Momentum should be bounded for reasonable data
            assert values.abs().max() < 1.0  # Less than 100% change
    
    def test_volatility_features(self):
        """Test volatility feature creation."""
        df_with_indicators = self.fe.compute_indicators(self.sample_data)
        
        volatility_features = ['volatility_10', 'volatility_20']
        for feature in volatility_features:
            assert feature in df_with_indicators.columns
            # Volatility should be non-negative
            values = df_with_indicators[feature].dropna()
            assert (values >= 0).all()
    
    def test_feature_alignment(self):
        """Test that features are properly aligned with no lookahead bias."""
        df_engineered = self.fe.engineer_features(self.sample_data)
        
        # Check that target is properly shifted
        # Target at time t should use future returns, not current
        for i in range(len(df_engineered) - self.fe.target_horizon):
            if not pd.isna(df_engineered['target_return'].iloc[i]):
                current_price = df_engineered['close'].iloc[i]
                future_price = df_engineered['close'].iloc[i + self.fe.target_horizon]
                expected_return = (future_price / current_price) - 1
                actual_return = df_engineered['target_return'].iloc[i]
                
                # Should be approximately equal (allowing for floating point errors)
                assert abs(expected_return - actual_return) < 1e-10


class TestFeatureQuality:
    """Test feature quality and edge cases."""
    
    def test_insufficient_data(self):
        """Test handling of insufficient data."""
        # Create very small dataset
        small_data = pd.DataFrame({
            'open': [100, 101],
            'high': [105, 106],
            'low': [95, 96],
            'close': [102, 103],
            'volume': [1000, 1100]
        }, index=pd.date_range('2023-01-01', periods=2, freq='5T'))
        
        fe = FeatureEngineer()
        df_engineered = fe.engineer_features(small_data)
        
        # Should handle gracefully, possibly returning empty or minimal features
        assert isinstance(df_engineered, pd.DataFrame)
    
    def test_missing_data_handling(self):
        """Test handling of missing data."""
        # Create data with missing values
        data_with_nans = pd.DataFrame({
            'open': [100, np.nan, 102, 103, 104],
            'high': [105, 106, np.nan, 108, 109],
            'low': [95, 96, 97, np.nan, 99],
            'close': [102, 103, 104, 105, np.nan],
            'volume': [1000, 1100, 1200, 1300, 1400]
        }, index=pd.date_range('2023-01-01', periods=5, freq='5T'))
        
        fe = FeatureEngineer()
        df_engineered = fe.engineer_features(data_with_nans)
        
        # Should handle missing data appropriately
        assert isinstance(df_engineered, pd.DataFrame)
        # Final features should not have NaN values
        if len(df_engineered) > 0 and len(fe.feature_columns) > 0:
            assert not df_engineered[fe.feature_columns].isna().any().any()


if __name__ == "__main__":
    pytest.main([__file__])