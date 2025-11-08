"""
Script to fetch and save OHLCV data from exchanges.
"""

import os
import sys
import argparse
import pandas as pd
from datetime import datetime
import logging

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.connectors.ccxt_client import CCXTClient
from src.config import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def fetch_and_save_ohlcv(symbol: str, 
                        timeframe: str = '5m', 
                        days: int = 365,
                        output_dir: str = 'data/') -> str:
    """Fetch OHLCV data and save to CSV.
    
    Args:
        symbol: Trading pair symbol (e.g., 'BTC/USDT')
        timeframe: Timeframe (e.g., '5m', '1h', '1d')
        days: Number of days of historical data
        output_dir: Directory to save the data
        
    Returns:
        Path to saved file
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize client
    client = CCXTClient()
    
    # Fetch data
    logger.info(f"Fetching {days} days of {timeframe} data for {symbol}")
    df = client.fetch_historical_data(symbol, timeframe, days)
    
    if df.empty:
        logger.error("No data fetched")
        return ""
    
    # Generate filename
    symbol_clean = symbol.replace('/', '_')
    filename = f"{symbol_clean}_{timeframe}.csv"
    filepath = os.path.join(output_dir, filename)
    
    # Save to CSV
    df.to_csv(filepath)
    logger.info(f"Saved {len(df)} candles to {filepath}")
    
    # Print summary
    print(f"\nData Summary:")
    print(f"Symbol: {symbol}")
    print(f"Timeframe: {timeframe}")
    print(f"Period: {df.index[0]} to {df.index[-1]}")
    print(f"Candles: {len(df)}")
    print(f"File: {filepath}")
    
    return filepath


def main():
    """Main function for CLI usage."""
    parser = argparse.ArgumentParser(description='Fetch OHLCV data from exchange')
    parser.add_argument('--symbol', default='BTC/USDT', help='Trading pair symbol')
    parser.add_argument('--timeframe', '--tf', default='5m', help='Timeframe')
    parser.add_argument('--days', type=int, default=365, help='Number of days')
    parser.add_argument('--output', default='data/', help='Output directory')
    
    args = parser.parse_args()
    
    try:
        filepath = fetch_and_save_ohlcv(
            symbol=args.symbol,
            timeframe=args.timeframe,
            days=args.days,
            output_dir=args.output
        )
        
        if filepath:
            print(f"\nSuccess! Data saved to: {filepath}")
        else:
            print("Failed to fetch data")
            sys.exit(1)
            
    except Exception as e:
        logger.error(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    import os
    
    # Skip in CI environments to avoid network calls
    if os.getenv('CI') or os.getenv('GITHUB_ACTIONS') or os.getenv('PYTEST_CURRENT_TEST'):
        print("Skipping OHLCV fetch in CI environment")
        exit(0)
    
    main()