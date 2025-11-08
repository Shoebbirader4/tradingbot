#!/usr/bin/env python3
"""
Example workflow demonstrating end-to-end Strumind Trader usage.
This script shows how to fetch data, engineer features, train a model, and run a backtest.
"""

import sys
import os
import pandas as pd
import numpy as np
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

from connectors.ccxt_client import CCXTClient
from data.loader import DataLoader
from data.features import FeatureEngineer
from models.baseline_xgb import XGBoostTrader
from backtest.backtester import Backtester, BacktestConfig
from config import config

def setup_directories():
    """Create necessary directories."""
    directories = ['data', 'models', 'outputs']
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)

def fetch_sample_data():
    """Fetch sample data for demonstration."""
    print("Step 1: Fetching sample data...")
    
    try:
        client = CCXTClient()
        
        # Fetch 30 days of 5-minute data for BTC/USDT
        df = client.fetch_historical_data('BTC/USDT', '5m', days=30)
        
        if df.empty:
            print("Warning: No data fetched. Using synthetic data for demo.")
            return create_synthetic_data()
        
        # Save data
        filepath = Path('data') / 'BTC_USDT_5m_sample.csv'
        df.to_csv(filepath)
        
        print(f"✓ Fetched {len(df)} candles and saved to {filepath}")
        return str(filepath)
        
    except Exception as e:
        print(f"Error fetching data: {e}")
        print("Using synthetic data for demo...")
        return create_synthetic_data()

def create_synthetic_data():
    """Create synthetic market data for demonstration."""
    print("Creating synthetic market data...")
    
    # Generate 30 days of 5-minute data
    n_samples = 30 * 24 * 12  # 30 days * 24 hours * 12 (5-min intervals per hour)
    dates = pd.date_range('2023-01-01', periods=n_samples, freq='5T')
    
    # Generate realistic price data
    np.random.seed(42)
    returns = np.random.normal(0.0001, 0.015, n_samples)  # Slight upward bias with volatility
    log_prices = np.cumsum(returns)
    prices = 45000 * np.exp(log_prices)  # Start around $45,000
    
    # Create OHLCV data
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
    
    # Save synthetic data
    filepath = Path('data') / 'BTC_USDT_5m_synthetic.csv'
    df.to_csv(filepath)
    
    print(f"✓ Created {len(df)} synthetic candles and saved to {filepath}")
    return str(filepath)

def engineer_features(data_filepath, use_orderbook=False):
    """Engineer features from OHLCV data."""
    print("\nStep 2: Engineering features...")
    
    # Load data
    loader = DataLoader()
    df = loader.load_ohlcv(data_filepath)
    
    # Initialize feature engineer
    fe = FeatureEngineer(
        lookback_window=config.LOOKBACK_WINDOW,
        target_horizon=config.TARGET_HORIZON
    )
    
    # Optionally fetch orderbook data
    orderbook_data = None
    if use_orderbook:
        try:
            from connectors.ccxt_client import CCXTClient
            client = CCXTClient()
            print("  - Attempting to fetch real orderbook data...")
            orderbook_data = fe.fetch_and_integrate_orderbook_data('BTC/USDT', '5m', client)
            if orderbook_data is not None:
                print(f"  ✓ Using real orderbook data ({len(orderbook_data)} snapshots)")
            else:
                print("  - Real orderbook data not available, using synthetic features")
        except Exception as e:
            print(f"  - Orderbook fetch failed: {e}")
            print("  - Using synthetic orderbook features")
    
    # Engineer features
    df_features = fe.engineer_features(df, config.TARGET_RETURN_THRESHOLD, orderbook_data)
    
    # Save features
    features_filepath = data_filepath.replace('.csv', '_features.csv')
    df_features.to_csv(features_filepath)
    
    print(f"✓ Engineered {len(fe.feature_columns)} features for {len(df_features)} samples")
    print(f"✓ Target distribution: {df_features['target_class'].value_counts().to_dict()}")
    
    # Show orderbook feature info
    orderbook_features = [col for col in fe.feature_columns if any(keyword in col.lower() 
                         for keyword in ['spread', 'imbalance', 'depth', 'impact', 'slope'])]
    if orderbook_features:
        print(f"✓ Orderbook features ({len(orderbook_features)}): {', '.join(orderbook_features[:5])}{'...' if len(orderbook_features) > 5 else ''}")
    
    print(f"✓ Saved features to {features_filepath}")
    
    return features_filepath, fe.feature_columns

def train_model(features_filepath, feature_columns, model_type='xgb'):
    """Train ML model."""
    print(f"\nStep 3: Training {model_type.upper()} model...")
    
    # Load features
    df = pd.read_csv(features_filepath, index_col=0, parse_dates=True)
    
    # Prepare data
    X = df[feature_columns].fillna(method='ffill').dropna()
    y = df['target_class'].reindex(X.index)
    
    # Remove any remaining NaN rows
    mask = ~(X.isna().any(axis=1) | y.isna())
    X = X[mask]
    y = y[mask]
    
    print(f"✓ Training data: {len(X)} samples, {len(feature_columns)} features")
    
    # Split data chronologically (80% train, 20% test) with safety checks
    if len(X) == 0:
        raise ValueError("No data available for training after preprocessing")
    
    if len(X) < 10:
        print(f"⚠️  Warning: Very small dataset ({len(X)} samples). Results may not be reliable.")
    
    split_idx = int(len(X) * 0.8)
    if split_idx == 0:
        raise ValueError("Dataset too small for train/test split. Need at least 2 samples.")
    
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    # Verify split results
    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError(f"Invalid data split: train={len(X_train)}, test={len(X_test)} samples")
    
    if model_type == 'xgb':
        # Initialize and train XGBoost model
        model = XGBoostTrader(n_estimators=100, max_depth=6, learning_rate=0.1)
        
        # Train with validation
        train_metrics = model.train(X_train, y_train, X_test, y_test)
        
        # Evaluate
        eval_metrics = model.evaluate(X_test, y_test)
        
        # Save model
        model_filepath = Path('models') / 'xgb_demo_model.joblib'
        model.save_model(str(model_filepath))
        
    elif model_type == 'lstm':
        from models.lstm_model import LSTMTrainerWrapper
        
        # Load the full featured dataset for sequence building
        df_full = pd.read_csv(features_filepath, index_col=0, parse_dates=True)
        
        # Prepare sequences for LSTM
        fe = FeatureEngineer(lookback_window=config.LOOKBACK_WINDOW)
        X_seq, y_seq = fe.build_sequences(df_full, feature_columns)
        
        if len(X_seq) == 0:
            print("❌ No sequences generated for LSTM")
            return None
        
        # Split sequences
        split_idx = int(len(X_seq) * 0.8)
        X_train_seq = X_seq[:split_idx]
        X_test_seq = X_seq[split_idx:]
        y_train_seq = y_seq[:split_idx]
        y_test_seq = y_seq[split_idx:]
        
        # Initialize and train LSTM
        model = LSTMTrainerWrapper(input_size=len(feature_columns), hidden_size=32)
        train_metrics = model.train(X_train_seq, y_train_seq, X_test_seq, y_test_seq, epochs=50)
        
        # Evaluate
        eval_metrics = model.evaluate(X_test_seq, y_test_seq)
        
        # Save model
        model_filepath = Path('models') / 'lstm_demo_model.pth'
        model.save_model(str(model_filepath))
    
    else:
        print(f"❌ Unsupported model type: {model_type}")
        return None
    
    print(f"✓ Training complete:")
    print(f"  - Train AUC: {train_metrics.get('train_auc', 'N/A'):.4f}")
    print(f"  - Test AUC: {eval_metrics['auc']:.4f}")
    print(f"  - Test Accuracy: {eval_metrics['accuracy']:.4f}")
    print(f"✓ Model saved to {model_filepath}")
    
    return str(model_filepath)

def run_backtest(features_filepath, model_filepath):
    """Run backtest with trained model."""
    print("\nStep 4: Running backtest...")
    
    # Load data
    df = pd.read_csv(features_filepath, index_col=0, parse_dates=True)
    
    # Load model based on file extension
    if model_filepath.endswith('.joblib'):
        model = XGBoostTrader()
        model.load_model(model_filepath)
        model_type = 'xgb'
    elif model_filepath.endswith('.pth'):
        from models.lstm_model import LSTMTrainerWrapper
        model = LSTMTrainerWrapper(input_size=1)  # Will be updated when loading
        model.load_model(model_filepath)
        model_type = 'lstm'
    else:
        print(f"❌ Unsupported model format: {model_filepath}")
        return None
    
    # Generate predictions on test set (last 20% of data) with safety checks
    if len(df) == 0:
        print("❌ No data available for predictions")
        return None
    
    if len(df) < 10:
        print(f"⚠️  Warning: Very small dataset ({len(df)} samples) for predictions")
    
    split_idx = int(len(df) * 0.8)
    if split_idx >= len(df):
        print("❌ Invalid split index for predictions")
        return None
    
    test_data = df.iloc[split_idx:].copy()
    
    if len(test_data) == 0:
        print("❌ No test data available after split")
        return None
    
    # Generate predictions based on model type
    if model_type == 'xgb':
        # Prepare features for XGBoost
        X_test = test_data[model.feature_names].fillna(method='ffill').dropna()
        
        # Generate predictions
        probabilities = model.predict_proba(X_test)
        predictions = pd.Series(probabilities, index=X_test.index)
        
    elif model_type == 'lstm':
        # Prepare sequences for LSTM
        feature_cols = [col for col in test_data.columns if col not in 
                       ['open', 'high', 'low', 'close', 'volume', 'target_return', 'target_class', 'target_multiclass']]
        
        fe = FeatureEngineer(lookback_window=config.LOOKBACK_WINDOW)
        X_seq, y_seq = fe.build_sequences(test_data, feature_cols)
        
        if len(X_seq) == 0:
            print("❌ No sequences generated for LSTM backtesting")
            return None
        
        # Generate predictions
        probabilities = model.predict_proba(X_seq)
        
        # Create index for predictions
        seq_start_idx = config.LOOKBACK_WINDOW
        pred_index = test_data.index[seq_start_idx:seq_start_idx + len(probabilities)]
        predictions = pd.Series(probabilities, index=pred_index)
    
    # Convert to trading signals
    signals = pd.Series(0, index=predictions.index)
    signals[predictions > config.PREDICTION_THRESHOLD] = 1
    signals[predictions < (1 - config.PREDICTION_THRESHOLD)] = -1
    
    print(f"✓ Generated {len(signals)} signals:")
    print(f"  - Buy signals: {(signals == 1).sum()}")
    print(f"  - Sell signals: {(signals == -1).sum()}")
    print(f"  - Hold signals: {(signals == 0).sum()}")
    
    # Setup backtest configuration
    backtest_config = BacktestConfig(
        initial_capital=10000,
        transaction_cost=config.TRANSACTION_COST,
        slippage=config.SLIPPAGE,
        risk_per_trade=config.RISK_PER_TRADE,
        stop_loss_atr_multiplier=config.STOP_LOSS_ATR_MULTIPLIER,
        take_profit_atr_multiplier=config.TAKE_PROFIT_ATR_MULTIPLIER
    )
    
    # Run backtest
    backtester = Backtester(backtest_config)
    results = backtester.run_backtest(test_data.reindex(signals.index), signals, predictions)
    
    # Print results
    print(f"\n✓ Backtest Results:")
    backtester.print_metrics()
    
    # Save results
    output_dir = Path('outputs')
    
    # Save trade summary
    trade_summary = backtester.get_trade_summary()
    if not trade_summary.empty:
        trade_summary.to_csv(output_dir / 'demo_backtest_trades.csv')
        print(f"✓ Trade summary saved to {output_dir / 'demo_backtest_trades.csv'}")
    
    # Save equity curve
    equity_df = pd.DataFrame({
        'equity': backtester.equity_curve
    }, index=test_data.index[:len(backtester.equity_curve)])
    equity_df.to_csv(output_dir / 'demo_backtest_equity.csv')
    print(f"✓ Equity curve saved to {output_dir / 'demo_backtest_equity.csv'}")
    
    return results

def print_summary(results):
    """Print workflow summary."""
    print("\n" + "="*60)
    print("WORKFLOW SUMMARY")
    print("="*60)
    
    print(f"✓ Data fetching: Complete")
    print(f"✓ Feature engineering: Complete")
    print(f"✓ Model training: Complete")
    print(f"✓ Backtesting: Complete")
    
    if results['metrics']:
        metrics = results['metrics']
        print(f"\nKey Results:")
        print(f"  - Total Trades: {metrics.get('total_trades', 0)}")
        print(f"  - Win Rate: {metrics.get('win_rate', 0):.1f}%")
        print(f"  - Total Return: {metrics.get('total_return', 0):.2f}%")
        print(f"  - Max Drawdown: {metrics.get('max_drawdown', 0):.2f}%")
        print(f"  - Sharpe Ratio: {metrics.get('sharpe_ratio', 0):.2f}")
        print(f"  - Final Capital: ${metrics.get('final_equity', 0):.2f}")
    
    print(f"\nNext Steps:")
    print(f"  1. Review backtest results in outputs/ directory")
    print(f"  2. Adjust model parameters if needed")
    print(f"  3. Test with paper trading: python src/cli.py papertrade --model models/xgb_demo_model.joblib")
    print(f"  4. Try with real orderbook data: set use_orderbook=True in engineer_features()")
    print(f"  5. Review safety checklist before live trading")
    
    print(f"\nOrderbook Features Info:")
    print(f"  - Synthetic features: Based on price action patterns (more realistic than random)")
    print(f"  - Real features: Available when exchange provides orderbook history")
    print(f"  - Live features: Real-time orderbook integration for live trading")
    
    print("\n" + "="*60)

def main():
    """Main workflow function."""
    print("Strumind Trader - Example Workflow")
    print("="*50)
    
    try:
        # Setup
        setup_directories()
        
        # Step 1: Fetch data
        data_filepath = fetch_sample_data()
        
        # Step 2: Engineer features (set use_orderbook=True to attempt real orderbook data)
        features_filepath, feature_columns = engineer_features(data_filepath, use_orderbook=False)
        
        # Step 3: Train model (you can change 'xgb' to 'lstm' to test LSTM)
        model_filepath = train_model(features_filepath, feature_columns, model_type='xgb')
        
        # Step 4: Run backtest
        results = run_backtest(features_filepath, model_filepath)
        
        # Summary
        print_summary(results)
        
        print("\n✅ Workflow completed successfully!")
        
    except Exception as e:
        print(f"\n❌ Workflow failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)