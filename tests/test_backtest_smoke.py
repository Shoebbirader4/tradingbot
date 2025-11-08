"""
Smoke tests for backtesting functionality.

SAFETY NOTE: These tests use synthetic market data and simulated trading.
No real money or live trading operations are involved.
"""

import pytest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from backtest.backtester import Backtester, BacktestConfig
from models.baseline_xgb import XGBoostTrader


class TestBacktestSmoke:
    """Smoke tests for backtesting engine."""
    
    def setup_method(self):
        """Setup test fixtures."""
        # Create synthetic market data
        np.random.seed(42)
        n_samples = 1000
        dates = pd.date_range('2023-01-01', periods=n_samples, freq='5T')
        
        # Generate realistic price data with trend and volatility
        returns = np.random.normal(0.0001, 0.01, n_samples)  # Slight upward bias
        log_prices = np.cumsum(returns)
        prices = 50000 * np.exp(log_prices)
        
        # Create OHLCV data
        self.market_data = pd.DataFrame({
            'open': prices + np.random.normal(0, 5, n_samples),
            'high': prices + np.abs(np.random.normal(10, 10, n_samples)),
            'low': prices - np.abs(np.random.normal(10, 10, n_samples)),
            'close': prices,
            'volume': np.random.randint(1000, 10000, n_samples),
            'atr_14': np.random.uniform(100, 500, n_samples)  # ATR for position sizing
        }, index=dates)
        
        # Ensure OHLC relationships are valid
        self.market_data['high'] = np.maximum.reduce([
            self.market_data['open'], 
            self.market_data['high'], 
            self.market_data['close']
        ])
        self.market_data['low'] = np.minimum.reduce([
            self.market_data['open'], 
            self.market_data['low'], 
            self.market_data['close']
        ])
        
        # Create trading signals (random but with some structure)
        signal_prob = np.random.random(n_samples)
        self.trading_signals = pd.Series(0, index=dates)
        self.trading_signals[signal_prob > 0.7] = 1   # 30% buy signals
        self.trading_signals[signal_prob < 0.3] = -1  # 30% sell signals
        # 40% hold signals (0)
    
    def test_basic_backtest_execution(self):
        """Test that backtest runs without errors."""
        config = BacktestConfig(
            initial_capital=10000,
            transaction_cost=0.001,
            slippage=0.0005,
            risk_per_trade=0.02
        )
        
        backtester = Backtester(config)
        results = backtester.run_backtest(self.market_data, self.trading_signals)
        
        # Check that backtest completed
        assert 'trades' in results
        assert 'equity_curve' in results
        assert 'metrics' in results
        assert 'final_capital' in results
        
        # Check basic result structure
        assert isinstance(results['trades'], list)
        assert isinstance(results['equity_curve'], list)
        assert isinstance(results['metrics'], dict)
        assert isinstance(results['final_capital'], (int, float))
    
    def test_backtest_with_no_signals(self):
        """Test backtest with no trading signals."""
        no_signals = pd.Series(0, index=self.market_data.index)
        
        config = BacktestConfig(initial_capital=10000)
        backtester = Backtester(config)
        results = backtester.run_backtest(self.market_data, no_signals)
        
        # Should have no trades
        assert len(results['trades']) == 0
        assert results['final_capital'] == config.initial_capital
    
    def test_backtest_with_all_buy_signals(self):
        """Test backtest with continuous buy signals."""
        all_buy_signals = pd.Series(1, index=self.market_data.index)
        
        config = BacktestConfig(
            initial_capital=10000,
            max_positions=1  # Only one position at a time
        )
        backtester = Backtester(config)
        results = backtester.run_backtest(self.market_data, all_buy_signals)
        
        # Should have at least one trade
        assert len(results['trades']) >= 1
        
        # All trades should be long
        for trade in results['trades']:
            assert trade.side == 'long'
    
    def test_backtest_metrics_calculation(self):
        """Test that backtest metrics are calculated correctly."""
        config = BacktestConfig(initial_capital=10000)
        backtester = Backtester(config)
        results = backtester.run_backtest(self.market_data, self.trading_signals)
        
        metrics = results['metrics']
        
        # Check that key metrics exist
        expected_metrics = [
            'total_trades', 'win_rate', 'total_return', 'max_drawdown',
            'sharpe_ratio', 'final_equity'
        ]
        
        for metric in expected_metrics:
            assert metric in metrics
        
        # Check metric ranges
        if metrics['total_trades'] > 0:
            assert 0 <= metrics['win_rate'] <= 100
            assert metrics['max_drawdown'] <= 0  # Drawdown should be negative
            assert metrics['final_equity'] > 0
    
    def test_backtest_with_stop_loss_take_profit(self):
        """Test backtest with stop loss and take profit."""
        config = BacktestConfig(
            initial_capital=10000,
            stop_loss_atr_multiplier=2.0,
            take_profit_atr_multiplier=3.0
        )
        
        backtester = Backtester(config)
        results = backtester.run_backtest(self.market_data, self.trading_signals)
        
        # Check that some trades have exit reasons
        exit_reasons = [trade.exit_reason for trade in results['trades']]
        
        # Should have various exit reasons
        possible_reasons = ['stop_loss', 'take_profit', 'signal', 'end_of_data']
        assert any(reason in possible_reasons for reason in exit_reasons)
    
    def test_backtest_transaction_costs(self):
        """Test that transaction costs are applied."""
        # Run backtest with and without transaction costs
        config_no_costs = BacktestConfig(
            initial_capital=10000,
            transaction_cost=0.0,
            slippage=0.0
        )
        
        config_with_costs = BacktestConfig(
            initial_capital=10000,
            transaction_cost=0.001,
            slippage=0.0005
        )
        
        backtester_no_costs = Backtester(config_no_costs)
        backtester_with_costs = Backtester(config_with_costs)
        
        results_no_costs = backtester_no_costs.run_backtest(self.market_data, self.trading_signals)
        results_with_costs = backtester_with_costs.run_backtest(self.market_data, self.trading_signals)
        
        # With costs should generally perform worse (unless very few trades)
        if len(results_with_costs['trades']) > 0:
            total_fees = sum(trade.fees for trade in results_with_costs['trades'])
            assert total_fees > 0
    
    def test_backtest_position_sizing(self):
        """Test position sizing logic."""
        config = BacktestConfig(
            initial_capital=10000,
            risk_per_trade=0.02,  # 2% risk per trade
            stop_loss_atr_multiplier=2.0
        )
        
        backtester = Backtester(config)
        results = backtester.run_backtest(self.market_data, self.trading_signals)
        
        # Check that position sizes are reasonable
        for trade in results['trades']:
            position_value = trade.size * trade.entry_price
            # Position value should be reasonable relative to capital
            assert position_value > 0
            assert position_value < config.initial_capital  # Shouldn't exceed capital
    
    def test_backtest_equity_curve(self):
        """Test equity curve generation."""
        config = BacktestConfig(initial_capital=10000)
        backtester = Backtester(config)
        results = backtester.run_backtest(self.market_data, self.trading_signals)
        
        equity_curve = results['equity_curve']
        
        # Equity curve should have same length as data
        assert len(equity_curve) == len(self.market_data)
        
        # Should start near initial capital
        assert abs(equity_curve[0] - config.initial_capital) < config.initial_capital * 0.1
        
        # Should be all positive (no negative equity)
        assert all(equity >= 0 for equity in equity_curve)
    
    def test_trade_summary_generation(self):
        """Test trade summary DataFrame generation."""
        config = BacktestConfig(initial_capital=10000)
        backtester = Backtester(config)
        results = backtester.run_backtest(self.market_data, self.trading_signals)
        
        trade_summary = backtester.get_trade_summary()
        
        if len(results['trades']) > 0:
            # Should have same number of rows as trades
            assert len(trade_summary) == len(results['trades'])
            
            # Should have expected columns
            expected_columns = [
                'entry_time', 'exit_time', 'entry_price', 'exit_price',
                'size', 'side', 'pnl', 'pnl_pct', 'exit_reason'
            ]
            
            for col in expected_columns:
                assert col in trade_summary.columns
        else:
            # Should be empty DataFrame if no trades
            assert trade_summary.empty


class TestBacktestIntegration:
    """Integration tests for backtesting with ML models."""
    
    @pytest.mark.integration
    def test_backtest_with_ml_model(self):
        """Test backtesting with actual ML model predictions."""
        # Create synthetic feature data
        np.random.seed(42)
        n_samples = 500
        n_features = 20
        
        dates = pd.date_range('2023-01-01', periods=n_samples, freq='5T')
        
        # Generate features
        features = pd.DataFrame(
            np.random.randn(n_samples, n_features),
            columns=[f'feature_{i}' for i in range(n_features)],
            index=dates
        )
        
        # Generate target (with some signal)
        target = (features.sum(axis=1) > 0).astype(int)
        
        # Create market data
        returns = np.random.normal(0, 0.01, n_samples)
        prices = 50000 * np.exp(np.cumsum(returns))
        
        market_data = pd.DataFrame({
            'open': prices,
            'high': prices * 1.01,
            'low': prices * 0.99,
            'close': prices,
            'volume': np.random.randint(1000, 10000, n_samples),
            'atr_14': np.random.uniform(100, 500, n_samples)
        }, index=dates)
        
        # Train a simple model
        from sklearn.ensemble import RandomForestClassifier
        
        # Split data
        split_idx = int(n_samples * 0.7)
        X_train = features.iloc[:split_idx]
        y_train = target.iloc[:split_idx]
        X_test = features.iloc[split_idx:]
        
        # Train model
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X_train, y_train)
        
        # Generate predictions
        probabilities = model.predict_proba(X_test)[:, 1]
        
        # Convert to signals
        signals = pd.Series(0, index=X_test.index)
        signals[probabilities > 0.6] = 1
        signals[probabilities < 0.4] = -1
        
        # Run backtest
        config = BacktestConfig(initial_capital=10000)
        backtester = Backtester(config)
        
        test_market_data = market_data.iloc[split_idx:]
        results = backtester.run_backtest(test_market_data, signals)
        
        # Should complete without errors
        assert 'trades' in results
        assert 'metrics' in results
        
        # Should have some trades if signals are generated
        if signals.abs().sum() > 0:
            assert len(results['trades']) > 0


if __name__ == "__main__":
    pytest.main([__file__])