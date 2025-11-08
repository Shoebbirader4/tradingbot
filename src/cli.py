"""
Command-line interface for Strumind Trader.
"""

import argparse
import asyncio
import logging
import sys
import os
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score

# Add src to path
sys.path.append(str(Path(__file__).parent))

try:
    from config import config
    from connectors.ccxt_client import CCXTClient
    from data.loader import DataLoader
    from data.features import FeatureEngineer
    from models.baseline_xgb import XGBoostTrader
    from models.lstm_model import LSTMTrainerWrapper
    from backtest.backtester import Backtester, BacktestConfig
    from execution.executor import TradingExecutor
    from execution.risk import RiskManager
    from utils.metrics import start_metrics_api
    from utils.safe_indexing import (safe_get_last, safe_split_data, safe_sequence_slice, 
                                   validate_dataframe_not_empty, safe_iloc_slice)
except ImportError as e:
    print(f"Import error: {e}")
    print("Make sure you're running from the project root directory")
    sys.exit(1)


# Setup logging
logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def setup_directories():
    """Create necessary directories."""
    directories = ['data', 'models', 'outputs', 'logs']
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)


def fetch_data(args):
    """Fetch OHLCV data from exchange."""
    # Validate config for live data fetching (may need API keys)
    config.validate_for_context("paper")  # Fetching data is usually safe with testnet
    
    logger.info(f"Fetching {args.days} days of {args.timeframe} data for {args.symbol}")
    
    try:
        # Initialize client
        client = CCXTClient()
        
        # Fetch data
        df = client.fetch_historical_data(args.symbol, args.timeframe, args.days)
        
        if df.empty:
            logger.error("No data fetched")
            return False
        
        # Save data
        symbol_clean = args.symbol.replace('/', '_')
        filename = f"{symbol_clean}_{args.timeframe}.csv"
        filepath = Path(args.output) / filename
        
        df.to_csv(filepath)
        logger.info(f"Saved {len(df)} candles to {filepath}")
        
        # Print summary
        print(f"\nData Summary:")
        print(f"Symbol: {args.symbol}")
        print(f"Timeframe: {args.timeframe}")
        print(f"Period: {df.index[0]} to {df.index[-1]}")
        print(f"Candles: {len(df)}")
        print(f"File: {filepath}")
        
        return True
        
    except Exception as e:
        logger.error(f"Failed to fetch data: {e}")
        return False


def build_features(args):
    """Build features from OHLCV data."""
    # Feature building doesn't need API keys
    config.validate_for_context("backtest")
    
    logger.info(f"Building features from {args.input}")
    
    try:
        # Load data
        loader = DataLoader()
        df = loader.load_ohlcv(args.input)
        
        # Initialize feature engineer
        fe = FeatureEngineer(
            lookback_window=config.LOOKBACK_WINDOW,
            target_horizon=config.TARGET_HORIZON
        )
        
        # Fetch orderbook data if requested
        orderbook_data = None
        if args.with_orderbook:
            try:
                from connectors.ccxt_client import CCXTClient
                client = CCXTClient()
                orderbook_data = fe.fetch_and_integrate_orderbook_data(
                    args.symbol, '5m', client  # Assuming 5m timeframe
                )
                if orderbook_data is not None:
                    logger.info(f"Using real orderbook data with {len(orderbook_data)} snapshots")
                else:
                    logger.info("Real orderbook data not available, using synthetic features")
            except Exception as e:
                logger.warning(f"Failed to fetch orderbook data: {e}")
                orderbook_data = None
        
        # Engineer features (only include orderbook features if explicitly requested)
        df_features = fe.engineer_features(
            df, 
            config.TARGET_RETURN_THRESHOLD, 
            orderbook_data, 
            include_orderbook_features=args.with_orderbook
        )
        
        # Save features
        output_path = args.output or args.input.replace('.csv', '_features.csv')
        df_features.to_csv(output_path)
        
        logger.info(f"Saved {len(df_features)} samples with {len(fe.feature_columns)} features to {output_path}")
        
        # Print summary
        print(f"\nFeature Engineering Summary:")
        print(f"Input samples: {len(df)}")
        print(f"Output samples: {len(df_features)}")
        print(f"Features: {len(fe.feature_columns)}")
        print(f"Target distribution: {df_features['target_class'].value_counts().to_dict()}")
        print(f"Output file: {output_path}")
        
        return True
        
    except Exception as e:
        logger.error(f"Failed to build features: {e}")
        return False


def train_model(args):
    """Train ML model."""
    # Model training doesn't need API keys
    config.validate_for_context("backtest")
    
    logger.info(f"Training {args.model_type} model with {args.features}")
    
    try:
        # Load features
        df = pd.read_csv(args.features, index_col=0, parse_dates=True)
        
        # Prepare data
        feature_cols = [col for col in df.columns if col not in 
                       ['open', 'high', 'low', 'close', 'volume', 'target_return', 'target_class', 'target_multiclass']]
        
        X = df[feature_cols].fillna(method='ffill').dropna()
        y = df['target_class'].reindex(X.index)
        
        # Remove any remaining NaN rows
        mask = ~(X.isna().any(axis=1) | y.isna())
        X = X[mask]
        y = y[mask]
        
        logger.info(f"Training data: {len(X)} samples, {len(feature_cols)} features")
        
        # Split data chronologically using safe utilities
        X_train, X_test = safe_split_data(X, split_ratio=0.8, min_train_size=5, min_test_size=2)
        if X_train is None or X_test is None:
            logger.error("Failed to split data for training")
            return
        
        y_train, y_test = safe_split_data(y, split_ratio=0.8, min_train_size=5, min_test_size=2)
        if y_train is None or y_test is None:
            logger.error("Failed to split target data for training")
            return
        
        # Train model based on type
        if args.model_type == 'xgb':
            model = XGBoostTrader()
            
            # Train
            metrics = model.train(X_train, y_train, X_test, y_test)
            
            # Evaluate
            eval_metrics = model.evaluate(X_test, y_test)
            
            # Save model
            model_path = Path('models') / 'xgb_model.joblib'
            model.save_model(str(model_path))
            
        elif args.model_type == 'lstm':
            # Prepare sequences for LSTM with memory management
            fe = FeatureEngineer(lookback_window=config.LOOKBACK_WINDOW)
            
            # Limit sequences for memory-constrained systems
            max_sequences = 3000 if len(df) > 5000 else None
            if max_sequences:
                logger.info(f"Using memory-efficient mode: limiting to {max_sequences} sequences")
            
            X_seq, y_seq = fe.build_sequences(df, feature_cols, max_sequences=max_sequences)
            
            if len(X_seq) == 0:
                logger.error("No sequences generated for LSTM")
                return False
            
            # Split sequences
            split_idx = int(len(X_seq) * 0.8)
            X_train_seq = X_seq[:split_idx]
            X_test_seq = X_seq[split_idx:]
            y_train_seq = y_seq[:split_idx]
            y_test_seq = y_seq[split_idx:]
            
            # Initialize and train LSTM
            model = LSTMTrainerWrapper(input_size=len(feature_cols))
            metrics = model.train(X_train_seq, y_train_seq, X_test_seq, y_test_seq, epochs=50)
            
            # Evaluate
            eval_metrics = model.evaluate(X_test_seq, y_test_seq)
            
            # Save model
            model_path = Path('models') / 'lstm_model.pth'
            model.save_model(str(model_path))
            
        elif args.model_type == 'tft':
            # TFT model
            from models.tft_candidate import TFTTrainerWrapper
            
            # Prepare sequences for TFT with memory management
            fe = FeatureEngineer(lookback_window=config.LOOKBACK_WINDOW)
            
            # Limit sequences for memory-constrained systems (TFT needs even more memory)
            max_sequences = 2000 if len(df) > 5000 else None
            if max_sequences:
                logger.info(f"Using memory-efficient mode: limiting to {max_sequences} sequences")
            
            X_seq, y_seq = fe.build_sequences(df, feature_cols, max_sequences=max_sequences)
            
            if len(X_seq) == 0:
                logger.error("No sequences generated for TFT")
                return False
            
            # Split sequences
            split_idx = int(len(X_seq) * 0.8)
            X_train_seq = X_seq[:split_idx]
            X_test_seq = X_seq[split_idx:]
            y_train_seq = y_seq[:split_idx]
            y_test_seq = y_seq[split_idx:]
            
            # Initialize and train TFT
            model = TFTTrainerWrapper(input_size=len(feature_cols))
            metrics = model.train(X_train_seq, y_train_seq, X_test_seq, y_test_seq, epochs=50)
            
            # Evaluate
            eval_metrics = {
                'accuracy': accuracy_score(y_test_seq, model.predict(X_test_seq)),
                'auc': roc_auc_score(y_test_seq, model.predict_proba(X_test_seq))
            }
            
            # Save model
            model_path = Path('models') / 'tft_model.pth'
            model.save_model(str(model_path))
        
        else:
            logger.error(f"Unknown model type: {args.model_type}")
            return False
        
        # Print results
        print(f"\nTraining Results:")
        print(f"Model: {args.model_type}")
        print(f"Training samples: {len(X_train)}")
        print(f"Test samples: {len(X_test)}")
        print(f"Test Accuracy: {eval_metrics['accuracy']:.4f}")
        print(f"Test AUC: {eval_metrics['auc']:.4f}")
        print(f"Model saved to: {model_path}")
        
        return True
        
    except Exception as e:
        logger.error(f"Failed to train model: {e}")
        return False


def run_backtest(args):
    """Run backtest."""
    # Backtesting doesn't need API keys
    config.validate_for_context("backtest")
    
    logger.info(f"Running backtest with {args.model} on {args.data}")
    
    try:
        # Load data
        df = pd.read_csv(args.data, index_col=0, parse_dates=True)
        
        # Load model and generate predictions
        if args.model.endswith('.joblib'):
            # XGBoost model
            model = XGBoostTrader()
            model.load_model(args.model)
            
            feature_cols = model.feature_names
            X = df[feature_cols].fillna(method='ffill').dropna()
            
            probabilities = model.predict_proba(X)
            predictions = pd.Series(probabilities, index=X.index)
            
        elif args.model.endswith('.pth') and 'tft' in args.model.lower():
            # TFT model (check this BEFORE generic .pth check)
            from models.tft_candidate import TFTTrainerWrapper
            
            # Load model with correct architecture
            model = TFTTrainerWrapper.from_checkpoint(args.model)
            
            # Prepare sequences for TFT
            fe = FeatureEngineer(lookback_window=config.LOOKBACK_WINDOW)
            df_with_features = fe.engineer_features(df)
            
            if df_with_features.empty:
                logger.error("No features generated for TFT")
                return False
            
            # Get feature columns
            feature_cols = [col for col in df_with_features.columns if col not in 
                           ['open', 'high', 'low', 'close', 'volume', 'target_return', 'target_class', 'target_multiclass']]
            
            # Build sequences
            X_seq, y_seq = fe.build_sequences(df_with_features, feature_cols)
            
            if len(X_seq) == 0:
                logger.error("No sequences generated for TFT backtesting")
                return False
            
            # Generate predictions
            probabilities = model.predict_proba(X_seq)
            
            # Create index for predictions
            seq_start_idx = config.LOOKBACK_WINDOW
            pred_index = df_with_features.index[seq_start_idx:seq_start_idx + len(probabilities)]
            predictions = pd.Series(probabilities, index=pred_index)
            
            logger.info(f"Generated {len(predictions)} TFT predictions")
            
        elif args.model.endswith('.pth'):
            # LSTM model (generic .pth files)
            from models.lstm_model import LSTMTrainerWrapper
            
            # Load model
            model = LSTMTrainerWrapper(input_size=1)  # Will be updated when loading
            model.load_model(args.model)
            
            # Prepare sequences for LSTM
            fe = FeatureEngineer(lookback_window=config.LOOKBACK_WINDOW)
            df_with_features = fe.engineer_features(df)
            
            if df_with_features.empty:
                logger.error("No features generated for LSTM")
                return False
            
            # Get feature columns (exclude OHLCV and targets)
            feature_cols = [col for col in df_with_features.columns if col not in 
                           ['open', 'high', 'low', 'close', 'volume', 'target_return', 'target_class', 'target_multiclass']]
            
            # Build sequences
            X_seq, y_seq = fe.build_sequences(df_with_features, feature_cols)
            
            if len(X_seq) == 0:
                logger.error("No sequences generated for LSTM backtesting")
                return False
            
            # Generate predictions
            probabilities = model.predict_proba(X_seq)
            
            # Create index for predictions (aligned with sequences)
            seq_start_idx = config.LOOKBACK_WINDOW
            pred_index = df_with_features.index[seq_start_idx:seq_start_idx + len(probabilities)]
            predictions = pd.Series(probabilities, index=pred_index)
            
            logger.info(f"Generated {len(predictions)} LSTM predictions")
        
        else:
            logger.error(f"Unknown model format: {args.model}")
            return False
        
        # Generate signals
        signals = pd.Series(0, index=predictions.index)
        signals[predictions > config.PREDICTION_THRESHOLD] = 1
        signals[predictions < (1 - config.PREDICTION_THRESHOLD)] = -1
        
        # Setup backtest configuration
        backtest_config = BacktestConfig(
            initial_capital=args.capital,
            transaction_cost=config.TRANSACTION_COST,
            slippage=config.SLIPPAGE,
            risk_per_trade=config.RISK_PER_TRADE,
            stop_loss_atr_multiplier=config.STOP_LOSS_ATR_MULTIPLIER,
            take_profit_atr_multiplier=config.TAKE_PROFIT_ATR_MULTIPLIER
        )
        
        # Run backtest
        backtester = Backtester(backtest_config)
        results = backtester.run_backtest(df.reindex(signals.index), signals, predictions)
        
        # Print results
        backtester.print_metrics()
        
        # Save results
        output_dir = Path('outputs')
        output_dir.mkdir(exist_ok=True)
        
        # Save trade summary
        trade_summary = backtester.get_trade_summary()
        trade_summary.to_csv(output_dir / 'backtest_trades.csv')
        
        # Save equity curve
        equity_df = pd.DataFrame({
            'equity': backtester.equity_curve
        }, index=df.index[:len(backtester.equity_curve)])
        equity_df.to_csv(output_dir / 'backtest_equity.csv')
        
        # Plot results if requested
        if args.plot:
            backtester.plot_results()
        
        print(f"\nResults saved to {output_dir}/")
        
        return True
        
    except Exception as e:
        logger.error(f"Failed to run backtest: {e}")
        return False


async def paper_trade(args):
    """Run paper trading."""
    logger.info(f"Starting paper trading with {args.model}")
    
    try:
        # Initialize components
        client = CCXTClient()
        risk_manager = RiskManager(initial_capital=args.capital)
        executor = TradingExecutor(client, risk_manager, args.symbol, dry_run=True)
        
        # Load model
        if args.model.endswith('.joblib'):
            model = XGBoostTrader()
            model.load_model(args.model)
            model_type = 'xgb'
        elif args.model.endswith('.pth'):
            if 'tft' in args.model.lower():
                from models.tft_candidate import TFTTrainerWrapper
                model = TFTTrainerWrapper.from_checkpoint(args.model)
                model_type = 'tft'
            else:
                from models.lstm_model import LSTMTrainerWrapper
                model = LSTMTrainerWrapper(input_size=1)  # Will be updated when loading
                model.load_model(args.model)
                model_type = 'lstm'
        else:
            logger.error("Unsupported model format. Use .joblib for XGBoost or .pth for LSTM/TFT")
            return False
        
        # Start metrics API if requested
        if args.metrics:
            start_metrics_api(risk_manager=risk_manager, executor=executor)
        
        # Start the executor (now non-blocking with background monitoring)
        logger.info("Starting trading executor...")
        await executor.start()
        logger.info("✓ Executor started with background monitoring")
        
        logger.info("Starting paper trading (Ctrl+C to stop)")
        
        # Main trading loop
        while True:
            try:
                # Fetch current data (fetch more to ensure all indicators can be calculated)
                df = client.fetch_ohlcv(args.symbol, '5m', limit=300)
                
                if len(df) < config.LOOKBACK_WINDOW:
                    logger.warning("Insufficient data for prediction")
                    await asyncio.sleep(60)
                    continue
                
                # Engineer features
                fe = FeatureEngineer()
                df_features = fe.engineer_features(df)
                
                if df_features.empty:
                    logger.warning("No features generated")
                    await asyncio.sleep(60)
                    continue
                
                # Make prediction based on model type with safe indexing
                if not validate_dataframe_not_empty(df_features, "Feature data"):
                    logger.warning("No feature data available for prediction, skipping iteration")
                    continue
                
                if model_type == 'xgb':
                    latest_features = safe_iloc_slice(df_features[model.feature_names], -1, None)
                    if latest_features is None or len(latest_features) == 0:
                        logger.warning("No latest features available, skipping prediction")
                        continue
                    
                    latest_features = latest_features.fillna(method='ffill')
                    if len(latest_features) == 0:
                        logger.warning("No valid features after forward fill, skipping prediction")
                        continue
                    
                    try:
                        probability = model.predict_proba(latest_features)[0]
                    except (IndexError, ValueError) as e:
                        logger.error(f"Error making XGBoost prediction: {e}")
                        continue
                elif model_type in ['lstm', 'tft']:
                    # Get feature columns for sequence models
                    feature_cols = [col for col in df_features.columns if col not in 
                                   ['open', 'high', 'low', 'close', 'volume', 'target_return', 'target_class', 'target_multiclass']]
                    
                    # Check if we have enough data for sequence
                    if len(df_features) < config.LOOKBACK_WINDOW:
                        logger.warning(f"Insufficient data for {model_type.upper()} prediction")
                        await asyncio.sleep(60)
                        continue
                    
                    # Build sequence for latest prediction using safe utilities
                    # First, forward-fill any NaN values in features
                    df_features_filled = df_features[feature_cols].fillna(method='ffill').fillna(0)
                    
                    latest_sequence = safe_sequence_slice(df_features_filled, config.LOOKBACK_WINDOW, feature_cols)
                    if latest_sequence is None:
                        logger.warning("Failed to build sequence for prediction, skipping iteration")
                        continue
                    latest_sequence = latest_sequence.reshape(1, config.LOOKBACK_WINDOW, len(feature_cols))
                    
                    # Check for any remaining NaN values after filling
                    if np.isnan(latest_sequence).any():
                        nan_count = np.isnan(latest_sequence).sum()
                        logger.warning(f"NaN values in {model_type.upper()} sequence ({nan_count} values), "
                                     f"waiting for more data...")
                        await asyncio.sleep(60)
                        continue
                    
                    probability = model.predict_proba(latest_sequence)[0]
                
                # Generate signal
                signal = 0
                if probability > config.PREDICTION_THRESHOLD:
                    signal = 1
                elif probability < (1 - config.PREDICTION_THRESHOLD):
                    signal = -1
                
                # Execute signal using safe indexing
                if not validate_dataframe_not_empty(df, "Price data") or not validate_dataframe_not_empty(df_features, "Feature data"):
                    logger.warning("Insufficient data for signal execution, skipping iteration")
                    continue
                
                # Get current price safely
                latest_price_row = safe_get_last(df)
                if latest_price_row is None:
                    logger.warning("No latest price data available, skipping signal execution")
                    continue
                
                current_price = latest_price_row.get('close')
                if current_price is None or pd.isna(current_price):
                    logger.warning("Invalid current price, skipping signal execution")
                    continue
                
                # Get ATR safely
                latest_features_row = safe_get_last(df_features)
                if latest_features_row is None:
                    atr = current_price * 0.02  # Fallback ATR
                    logger.debug("Using fallback ATR calculation")
                else:
                    atr = latest_features_row.get('atr_14', current_price * 0.02)
                
                signal_result = await executor.execute_signal(signal, probability, current_price, atr)
                
                # Log signal execution result
                if signal != 0:
                    signal_name = "BUY" if signal > 0 else "SELL"
                    result_text = "SUCCESS" if signal_result else "FAILED"
                    logger.debug(f"Signal execution: {signal_name} -> {result_text}")
                
                # Print status
                status = executor.get_status()
                print(f"\n{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - "
                      f"Price: ${current_price:.2f}, "
                      f"Probability: {probability:.3f}, "
                      f"Signal: {signal}, "
                      f"Positions: {len(status['positions'])}, "
                      f"PnL: ${status['total_pnl']:.2f}")
                
                # Wait before next iteration
                await asyncio.sleep(args.interval)
                
            except KeyboardInterrupt:
                logger.info("Stopping paper trading...")
                break
            except Exception as e:
                logger.error(f"Error in trading loop: {e}")
                await asyncio.sleep(60)
        
        # Stop executor
        await executor.stop()
        
        # Print final status
        final_status = executor.get_status()
        print(f"\nFinal Status:")
        print(f"Total PnL: ${final_status['total_pnl']:.2f}")
        print(f"Total Trades: {final_status['trade_count']}")
        
        return True
        
    except Exception as e:
        logger.error(f"Failed to run paper trading: {e}")
        
        # Ensure executor is stopped even on error
        try:
            if 'executor' in locals() and executor.is_running:
                await executor.stop()
                logger.info("Executor stopped after error")
        except Exception as stop_error:
            logger.error(f"Error stopping executor: {stop_error}")
        
        return False


def main():
    """Main CLI function."""
    parser = argparse.ArgumentParser(description='Strumind Trader CLI')
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Fetch command
    fetch_parser = subparsers.add_parser('fetch', help='Fetch OHLCV data')
    fetch_parser.add_argument('--symbol', default='BTC/USDT', help='Trading symbol')
    fetch_parser.add_argument('--timeframe', '--tf', default='5m', help='Timeframe')
    fetch_parser.add_argument('--days', type=int, default=365, help='Number of days')
    fetch_parser.add_argument('--output', default='data/', help='Output directory')
    
    # Features command
    features_parser = subparsers.add_parser('features', help='Build features')
    features_parser.add_argument('--input', required=True, help='Input CSV file')
    features_parser.add_argument('--output', help='Output CSV file')
    features_parser.add_argument('--with-orderbook', action='store_true', 
                                help='Include orderbook features (WARNING: uses synthetic approximations if real data unavailable)')
    features_parser.add_argument('--symbol', default='BTC/USDT', help='Symbol for orderbook data (if --with-orderbook)')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train model')
    train_parser.add_argument('--features', required=True, help='Features CSV file')
    train_parser.add_argument('--model-type', choices=['xgb', 'lstm', 'tft'], default='xgb', help='Model type')
    
    # Backtest command
    backtest_parser = subparsers.add_parser('backtest', help='Run backtest')
    backtest_parser.add_argument('--model', required=True, help='Model file')
    backtest_parser.add_argument('--data', required=True, help='Features CSV file')
    backtest_parser.add_argument('--capital', type=float, default=10000, help='Initial capital')
    backtest_parser.add_argument('--plot', action='store_true', help='Plot results')
    
    # Paper trade command
    papertrade_parser = subparsers.add_parser('papertrade', help='Run paper trading')
    papertrade_parser.add_argument('--model', required=True, help='Model file')
    papertrade_parser.add_argument('--symbol', default='BTC/USDT', help='Trading symbol')
    papertrade_parser.add_argument('--capital', type=float, default=10000, help='Initial capital')
    papertrade_parser.add_argument('--interval', type=int, default=300, help='Update interval (seconds)')
    papertrade_parser.add_argument('--metrics', action='store_true', help='Start metrics API')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    # Setup directories
    setup_directories()
    
    # Execute command
    success = False
    
    if args.command == 'fetch':
        success = fetch_data(args)
    elif args.command == 'features':
        success = build_features(args)
    elif args.command == 'train':
        success = train_model(args)
    elif args.command == 'backtest':
        success = run_backtest(args)
    elif args.command == 'papertrade':
        success = asyncio.run(paper_trade(args))
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()