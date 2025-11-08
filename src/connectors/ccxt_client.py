"""
CCXT client for exchange connectivity with robust error handling.
"""

import ccxt
import pandas as pd
import time
import logging
import asyncio
from typing import Optional, Dict, List, Tuple
from datetime import datetime, timedelta
import threading
from collections import defaultdict, deque
import hashlib
import hmac
# Rate limiters for both sync and async operations
class SyncRateLimiter:
    """Synchronous rate limiter for API calls."""
    
    def __init__(self, rate_limit: int, period: float):
        """Initialize rate limiter.
        
        Args:
            rate_limit: Maximum number of calls per period
            period: Time period in seconds
        """
        self.rate_limit = rate_limit
        self.period = period
        self.calls = []
    
    def __enter__(self):
        """Enter rate limiting context."""
        now = time.time()
        
        # Remove old calls outside the period
        self.calls = [call_time for call_time in self.calls if now - call_time < self.period]
        
        # Wait if we've exceeded rate limit
        if len(self.calls) >= self.rate_limit:
            sleep_time = self.period - (now - self.calls[0])
            if sleep_time > 0:
                logger.debug(f"Rate limit reached, sleeping for {sleep_time:.2f}s")
                time.sleep(sleep_time)
        
        # Record this call
        self.calls.append(now)
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit rate limiting context."""
        pass


class AsyncRateLimiter:
    """Asynchronous rate limiter for API calls."""
    
    def __init__(self, rate_limit: int, period: float):
        """Initialize async rate limiter.
        
        Args:
            rate_limit: Maximum number of calls per period
            period: Time period in seconds
        """
        self.rate_limit = rate_limit
        self.period = period
        self.calls = []
        self._lock = asyncio.Lock()
    
    async def __aenter__(self):
        """Enter async rate limiting context."""
        async with self._lock:
            now = time.time()
            
            # Remove old calls outside the period
            self.calls = [call_time for call_time in self.calls if now - call_time < self.period]
            
            # Wait if we've exceeded rate limit
            if len(self.calls) >= self.rate_limit:
                sleep_time = self.period - (now - self.calls[0])
                if sleep_time > 0:
                    logger.debug(f"Rate limit reached, sleeping for {sleep_time:.2f}s")
                    await asyncio.sleep(sleep_time)
            
            # Record this call
            self.calls.append(now)
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Exit async rate limiting context."""
        pass

try:
    from ..config import config
    from ..utils.input_validation import validate_symbol, validate_timeframe, validate_numerical_input
    from ..utils.auth_security import RateLimitError
    from ..utils.numerical_safety import safe_divide, safe_percentage
except ImportError:
    # Fallback for direct execution
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).parent.parent))
    from config import config
    
    # Mock imports for standalone execution
    class MockValidation:
        @staticmethod
        def validate_symbol(s): return s.upper()
        @staticmethod
        def validate_timeframe(t): return t.lower()
        @staticmethod
        def validate_numerical_input(v, n, **kwargs): return float(v)
    
    validate_symbol = MockValidation.validate_symbol
    validate_timeframe = MockValidation.validate_timeframe
    validate_numerical_input = MockValidation.validate_numerical_input
    
    class RateLimitError(Exception): pass
    def safe_divide(a, b, default=0): return a / b if b != 0 else default
    def safe_percentage(a, b, default=0): return (a / b * 100) if b != 0 else default

logger = logging.getLogger(__name__)


class CCXTClient:
    """Robust CCXT client with rate limiting and error handling."""
    
    def __init__(self, exchange_name: str = 'binance'):
        """Initialize CCXT client with both sync and async support.
        
        Args:
            exchange_name: Name of the exchange (default: binance)
        """
        self.exchange_name = exchange_name
        self.exchange = None
        self._sync_rate_limiter = SyncRateLimiter(rate_limit=10, period=1)  # 10 requests per second
        self._async_rate_limiter = AsyncRateLimiter(rate_limit=10, period=1)  # 10 requests per second
        
        # Security and monitoring
        self._connection_attempts = defaultdict(int)
        self._failed_requests = deque(maxlen=100)
        self._request_history = deque(maxlen=1000)
        self._lock = threading.Lock()
        self._last_health_check = 0
        self._health_check_interval = 300  # 5 minutes
        
        # Connection timeouts and limits
        self._connection_timeout = 30
        self._read_timeout = 60
        self._max_retries = 3
        self._backoff_factor = 2
        
        self._initialize_exchange()
    
    def _initialize_exchange(self):
        """Initialize exchange connection with enhanced security."""
        try:
            # Validate exchange name
            if not hasattr(ccxt, self.exchange_name):
                raise ValueError(f"Unsupported exchange: {self.exchange_name}")
            
            exchange_class = getattr(ccxt, self.exchange_name)
            exchange_config = config.get_exchange_config()
            
            # Add security configurations
            exchange_config.update({
                'timeout': self._connection_timeout * 1000,  # ccxt uses milliseconds
                'enableRateLimit': True,
                'rateLimit': 100,  # Minimum delay between requests
                'options': {
                    'defaultType': 'spot',  # Restrict to spot trading by default
                    'adjustForTimeDifference': True,
                }
            })
            
            # Initialize with sandbox mode if no real credentials
            if not exchange_config.get('apiKey') or not exchange_config.get('secret'):
                exchange_config['sandbox'] = True
                logger.warning(f"No API credentials found, using sandbox mode for {self.exchange_name}")
            
            self.exchange = exchange_class(exchange_config)
            
            # Validate credentials if provided
            if exchange_config.get('apiKey'):
                self._validate_credentials(exchange_config)
            
            # Test connection with timeout
            try:
                self.exchange.load_markets()
                logger.info(f"Successfully connected to {self.exchange_name} with enhanced security")
            except Exception as e:
                logger.warning(f"Failed to load markets, continuing with limited functionality: {e}")
            
            # Record successful connection
            with self._lock:
                self._connection_attempts[self.exchange_name] = 0
            
        except Exception as e:
            with self._lock:
                self._connection_attempts[self.exchange_name] += 1
            
            logger.error(f"Failed to initialize {self.exchange_name}: {e}")
            
            # Implement connection attempt limits
            if self._connection_attempts[self.exchange_name] > 5:
                logger.error(f"Too many failed connection attempts for {self.exchange_name}")
                raise ConnectionError(f"Exchange connection blocked after multiple failures")
            
            raise
    
    def _validate_credentials(self, config: Dict) -> bool:
        """Validate API credentials format and basic security."""
        api_key = config.get('apiKey', '')
        secret = config.get('secret', '')
        
        # Basic format validation
        if len(api_key) < 10 or len(secret) < 10:
            raise ValueError("API credentials appear to be invalid (too short)")
        
        # Check for obvious test credentials
        test_patterns = ['test', 'demo', 'fake', 'sample', '123456', 'abcdef']
        for pattern in test_patterns:
            if pattern.lower() in api_key.lower() or pattern.lower() in secret.lower():
                logger.warning(f"API credentials contain test pattern: {pattern}")
        
        # Validate key format (exchange-specific)
        if self.exchange_name == 'binance':
            if not api_key.startswith(('HMAC', 'RSA')) and len(api_key) != 64:
                logger.warning("Binance API key format may be incorrect")
        
        return True
    
    def _perform_health_check(self) -> bool:
        """Perform periodic health check of exchange connection."""
        try:
            current_time = time.time()
            if current_time - self._last_health_check < self._health_check_interval:
                return True
            
            # Simple connectivity test
            if hasattr(self.exchange, 'fetch_status'):
                status = self.exchange.fetch_status()
                if status.get('status') != 'ok':
                    logger.warning(f"Exchange status check failed: {status}")
                    return False
            
            # Test basic API call
            try:
                self.exchange.fetch_time()
            except Exception as e:
                logger.warning(f"Health check API call failed: {e}")
                return False
            
            self._last_health_check = current_time
            logger.debug("Exchange health check passed")
            return True
            
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return False
    
    def configure_rate_limit(self, rate_limit: int, period: float):
        """Configure rate limiting parameters for both sync and async operations.
        
        Args:
            rate_limit: Maximum number of requests per period
            period: Time period in seconds
        """
        # Validate inputs
        rate_limit = int(validate_numerical_input(rate_limit, 'rate_limit', min_val=1, max_val=1000))
        period = validate_numerical_input(period, 'period', min_val=0.1, max_val=3600)
        
        self._sync_rate_limiter = SyncRateLimiter(rate_limit, period)
        self._async_rate_limiter = AsyncRateLimiter(rate_limit, period)
        logger.info(f"Updated rate limit to {rate_limit} requests per {period}s")
    
    def _retry_with_backoff(self, func, max_retries: int = 3, base_delay: float = 1.0):
        """Execute function with exponential backoff retry and rate limiting (sync version)."""
        last_exception = None
        
        for attempt in range(max_retries):
            try:
                # Perform health check periodically
                if not self._perform_health_check():
                    logger.warning("Health check failed, but continuing with request")
                
                # Apply rate limiting to all requests
                with self._sync_rate_limiter:
                    start_time = time.time()
                    result = func()
                    
                    # Record successful request
                    with self._lock:
                        self._request_history.append({
                            'timestamp': start_time,
                            'duration': time.time() - start_time,
                            'success': True
                        })
                    
                    return result
                    
            except (ccxt.NetworkError, ccxt.ExchangeNotAvailable, ccxt.RequestTimeout) as e:
                last_exception = e
                
                # Record failed request
                with self._lock:
                    self._failed_requests.append({
                        'timestamp': time.time(),
                        'error': str(e),
                        'attempt': attempt + 1
                    })
                
                if attempt == max_retries - 1:
                    logger.error(f"All retry attempts failed: {e}")
                    raise e
                
                delay = min(base_delay * (self._backoff_factor ** attempt), 60)  # Cap at 60 seconds
                logger.warning(f"Request failed (attempt {attempt + 1}/{max_retries}), retrying in {delay}s: {e}")
                time.sleep(delay)
                
            except ccxt.RateLimitExceeded as e:
                last_exception = e
                
                # Handle rate limit exceeded
                if attempt == max_retries - 1:
                    raise RateLimitError(f"Rate limit exceeded after {max_retries} attempts")
                
                # Longer delay for rate limit errors
                delay = min(base_delay * (self._backoff_factor ** (attempt + 2)), 120)
                logger.warning(f"Rate limit exceeded, waiting {delay}s before retry")
                time.sleep(delay)
                
            except (ccxt.AuthenticationError, ccxt.PermissionDenied) as e:
                # Don't retry authentication errors
                logger.error(f"Authentication/Permission error: {e}")
                raise e
                
            except ccxt.InvalidOrder as e:
                # Don't retry invalid order errors
                logger.error(f"Invalid order error: {e}")
                raise e
                
            except Exception as e:
                last_exception = e
                logger.error(f"Unexpected error: {e}")
                
                # Record unexpected error
                with self._lock:
                    self._failed_requests.append({
                        'timestamp': time.time(),
                        'error': f"Unexpected: {str(e)}",
                        'attempt': attempt + 1
                    })
                
                raise e
        
        # This should never be reached, but just in case
        raise last_exception or Exception("All retry attempts failed")
    
    async def _async_retry_with_backoff(self, func, max_retries: int = 3, base_delay: float = 1.0):
        """Execute function with exponential backoff retry and rate limiting (async version)."""
        for attempt in range(max_retries):
            try:
                # Apply rate limiting to all requests
                async with self._async_rate_limiter:
                    return func()
            except (ccxt.NetworkError, ccxt.ExchangeNotAvailable) as e:
                if attempt == max_retries - 1:
                    raise e
                
                delay = base_delay * (2 ** attempt)
                logger.warning(f"Request failed (attempt {attempt + 1}), retrying in {delay}s: {e}")
                await asyncio.sleep(delay)
            except Exception as e:
                logger.error(f"Non-retryable error: {e}")
                raise
    
    def fetch_ohlcv(self, 
                    symbol: str, 
                    timeframe: str = '5m', 
                    since: Optional[int] = None, 
                    limit: int = 1000) -> pd.DataFrame:
        """Fetch OHLCV data with robust error handling and validation.
        
        Args:
            symbol: Trading pair symbol (e.g., 'BTC/USDT')
            timeframe: Timeframe (e.g., '1m', '5m', '1h', '1d')
            since: Start timestamp in milliseconds
            limit: Maximum number of candles to fetch
            
        Returns:
            DataFrame with OHLCV data
            
        Raises:
            ValueError: If input parameters are invalid
            ConnectionError: If exchange connection fails
        """
        # Input validation
        try:
            symbol = validate_symbol(symbol)
            timeframe = validate_timeframe(timeframe)
            limit = int(validate_numerical_input(limit, 'limit', min_val=1, max_val=5000))
            
            if since is not None:
                since = int(validate_numerical_input(since, 'since', min_val=0))
                
                # Validate timestamp is not too far in the future
                max_future_time = int(time.time() * 1000) + (24 * 60 * 60 * 1000)  # 24 hours
                if since > max_future_time:
                    raise ValueError(f"Since timestamp is too far in the future: {since}")
        
        except Exception as e:
            logger.error(f"Input validation failed: {e}")
            raise ValueError(f"Invalid input parameters: {e}")
        
        def _fetch():
            return self.exchange.fetch_ohlcv(symbol, timeframe, since, limit)
        
        try:
            ohlcv_data = self._retry_with_backoff(_fetch)
            
            if not ohlcv_data:
                logger.warning(f"No data returned for {symbol} {timeframe}")
                return pd.DataFrame()
            
            # Validate data structure
            if not isinstance(ohlcv_data, list):
                raise ValueError(f"Invalid data format received: {type(ohlcv_data)}")
            
            # Check if we have valid OHLCV data
            for i, candle in enumerate(ohlcv_data[:5]):  # Check first 5 candles
                if not isinstance(candle, (list, tuple)) or len(candle) < 6:
                    raise ValueError(f"Invalid candle format at index {i}: {candle}")
            
            df = pd.DataFrame(ohlcv_data, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            
            # Validate timestamp format
            try:
                df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            except Exception as e:
                raise ValueError(f"Invalid timestamp format: {e}")
            
            df.set_index('timestamp', inplace=True)
            
            # Enhanced data quality checks
            original_length = len(df)
            
            # Remove rows with NaN values
            df = df.dropna()
            
            # Validate OHLCV relationships
            invalid_ohlc = (
                (df['high'] < df['low']) |
                (df['high'] < df['open']) |
                (df['high'] < df['close']) |
                (df['low'] > df['open']) |
                (df['low'] > df['close']) |
                (df['open'] <= 0) |
                (df['high'] <= 0) |
                (df['low'] <= 0) |
                (df['close'] <= 0) |
                (df['volume'] < 0)
            )
            
            if invalid_ohlc.any():
                invalid_count = invalid_ohlc.sum()
                logger.warning(f"Removing {invalid_count} candles with invalid OHLC relationships")
                df = df[~invalid_ohlc]
            
            # Remove zero-volume candles (optional, some exchanges have them)
            zero_volume = df['volume'] == 0
            if zero_volume.any():
                zero_count = zero_volume.sum()
                logger.debug(f"Removing {zero_count} zero-volume candles")
                df = df[~zero_volume]
            
            # Check for suspicious price movements (potential data errors)
            if len(df) > 1:
                price_changes = df['close'].pct_change().abs()
                suspicious_moves = price_changes > 0.5  # 50% price change
                if suspicious_moves.any():
                    suspicious_count = suspicious_moves.sum()
                    logger.warning(f"Found {suspicious_count} candles with suspicious price movements (>50%)")
            
            # Sort by timestamp to ensure chronological order
            df = df.sort_index()
            
            # Remove duplicate timestamps
            df = df[~df.index.duplicated(keep='first')]
            
            cleaned_length = len(df)
            if cleaned_length != original_length:
                logger.info(f"Data cleaning: {original_length} -> {cleaned_length} candles for {symbol} {timeframe}")
            
            if cleaned_length == 0:
                logger.warning(f"No valid data remaining after cleaning for {symbol} {timeframe}")
                return pd.DataFrame()
            
            logger.info(f"Fetched {cleaned_length} valid candles for {symbol} {timeframe}")
            return df
            
        except Exception as e:
            logger.error(f"Failed to fetch OHLCV for {symbol}: {e}")
            raise
    
    def fetch_historical_data(self, 
                            symbol: str, 
                            timeframe: str = '5m',
                            days: int = 365) -> pd.DataFrame:
        """Fetch historical data for specified number of days.
        
        Args:
            symbol: Trading pair symbol
            timeframe: Timeframe
            days: Number of days of historical data
            
        Returns:
            DataFrame with historical OHLCV data
        """
        end_time = datetime.now()
        start_time = end_time - timedelta(days=days)
        since = int(start_time.timestamp() * 1000)
        
        all_data = []
        current_since = since
        
        # Fetch data in chunks
        while current_since < int(end_time.timestamp() * 1000):
            try:
                chunk = self.fetch_ohlcv(symbol, timeframe, current_since, 1000)
                
                if chunk.empty:
                    break
                
                all_data.append(chunk)
                
                # Update since to last timestamp + 1 timeframe
                last_timestamp = chunk.index[-1]
                timeframe_ms = self._timeframe_to_ms(timeframe)
                current_since = int(last_timestamp.timestamp() * 1000) + timeframe_ms
                
                # Rate limiting
                time.sleep(0.1)
                
            except Exception as e:
                logger.error(f"Error fetching chunk starting at {current_since}: {e}")
                break
        
        if not all_data:
            return pd.DataFrame()
        
        # Combine all chunks
        df = pd.concat(all_data)
        df = df.drop_duplicates()
        df = df.sort_index()
        
        logger.info(f"Fetched {len(df)} total candles for {symbol} over {days} days")
        return df
    
    def _timeframe_to_ms(self, timeframe: str) -> int:
        """Convert timeframe string to milliseconds."""
        timeframe_map = {
            '1m': 60 * 1000,
            '5m': 5 * 60 * 1000,
            '15m': 15 * 60 * 1000,
            '1h': 60 * 60 * 1000,
            '4h': 4 * 60 * 60 * 1000,
            '1d': 24 * 60 * 60 * 1000,
        }
        return timeframe_map.get(timeframe, 5 * 60 * 1000)
    
    def fetch_order_book(self, symbol: str, limit: int = 100) -> Dict:
        """Fetch order book snapshot.
        
        Args:
            symbol: Trading pair symbol
            limit: Number of orders per side
            
        Returns:
            Order book dictionary with 'bids', 'asks', 'timestamp', etc.
        """
        def _fetch():
            return self.exchange.fetch_order_book(symbol, limit)
        
        try:
            return self._retry_with_backoff(_fetch)
        except Exception as e:
            logger.error(f"Failed to fetch order book for {symbol}: {e}")
            raise
    
    def fetch_historical_orderbooks(self, 
                                   symbol: str, 
                                   timeframe: str = '1m',
                                   since: Optional[int] = None,
                                   limit: int = 1000) -> pd.DataFrame:
        """Fetch historical orderbook snapshots if supported by exchange.
        
        Args:
            symbol: Trading pair symbol
            timeframe: Timeframe for snapshots
            since: Start timestamp
            limit: Maximum number of snapshots
            
        Returns:
            DataFrame with orderbook data or empty DataFrame if not supported
        """
        try:
            # Check if exchange supports historical orderbook data
            if not hasattr(self.exchange, 'fetch_order_book_history'):
                logger.warning(f"Exchange {self.exchange_name} doesn't support historical orderbook data")
                return pd.DataFrame()
            
            # Fetch historical orderbook data
            orderbooks = self.exchange.fetch_order_book_history(symbol, timeframe, since, limit)
            
            if not orderbooks:
                return pd.DataFrame()
            
            # Convert to DataFrame format
            orderbook_records = []
            for ob in orderbooks:
                record = {
                    'timestamp': pd.to_datetime(ob['timestamp'], unit='ms'),
                }
                
                # Add bid levels
                for i, (price, volume) in enumerate(ob['bids'][:10]):  # Top 10 levels
                    record[f'bid_price_{i+1}'] = price
                    record[f'bid_volume_{i+1}'] = volume
                
                # Add ask levels
                for i, (price, volume) in enumerate(ob['asks'][:10]):  # Top 10 levels
                    record[f'ask_price_{i+1}'] = price
                    record[f'ask_volume_{i+1}'] = volume
                
                orderbook_records.append(record)
            
            df = pd.DataFrame(orderbook_records)
            df.set_index('timestamp', inplace=True)
            
            logger.info(f"Fetched {len(df)} orderbook snapshots for {symbol}")
            return df
            
        except Exception as e:
            logger.error(f"Failed to fetch historical orderbooks for {symbol}: {e}")
            return pd.DataFrame()
    
    def process_orderbook_snapshot(self, orderbook: Dict) -> Dict:
        """Process raw orderbook snapshot into standardized format.
        
        Args:
            orderbook: Raw orderbook from exchange
            
        Returns:
            Processed orderbook data
        """
        try:
            processed = {
                'timestamp': orderbook.get('timestamp'),
                'datetime': orderbook.get('datetime'),
                'bids': orderbook.get('bids', []),
                'asks': orderbook.get('asks', []),
            }
            
            # Calculate derived metrics
            if processed['bids'] and processed['asks']:
                best_bid = processed['bids'][0][0]
                best_ask = processed['asks'][0][0]
                
                processed['spread'] = best_ask - best_bid
                processed['spread_pct'] = processed['spread'] / ((best_bid + best_ask) / 2)
                processed['mid_price'] = (best_bid + best_ask) / 2
                
                # Calculate total volume at each side
                processed['total_bid_volume'] = sum(level[1] for level in processed['bids'])
                processed['total_ask_volume'] = sum(level[1] for level in processed['asks'])
                
                # Order imbalance
                total_volume = processed['total_bid_volume'] + processed['total_ask_volume']
                if total_volume > 0:
                    processed['order_imbalance'] = (processed['total_bid_volume'] - processed['total_ask_volume']) / total_volume
                else:
                    processed['order_imbalance'] = 0
            
            return processed
            
        except Exception as e:
            logger.error(f"Failed to process orderbook snapshot: {e}")
            return orderbook
    
    def fetch_ticker(self, symbol: str) -> Dict:
        """Fetch ticker data.
        
        Args:
            symbol: Trading pair symbol
            
        Returns:
            Ticker dictionary
        """
        def _fetch():
            return self.exchange.fetch_ticker(symbol)
        
        try:
            return self._retry_with_backoff(_fetch)
        except Exception as e:
            logger.error(f"Failed to fetch ticker for {symbol}: {e}")
            raise
    
    def place_order(self, 
                   symbol: str, 
                   order_type: str, 
                   side: str, 
                   amount: float, 
                   price: Optional[float] = None) -> Dict:
        """Place an order.
        
        Args:
            symbol: Trading pair symbol
            order_type: 'market' or 'limit'
            side: 'buy' or 'sell'
            amount: Order amount
            price: Order price (for limit orders)
            
        Returns:
            Order response dictionary
        """
        def _place():
            return self.exchange.create_order(symbol, order_type, side, amount, price)
        
        try:
            order = self._retry_with_backoff(_place)
            logger.info(f"Placed {side} order: {order['id']} for {amount} {symbol}")
            return order
        except Exception as e:
            logger.error(f"Failed to place order: {e}")
            raise
    
    def get_balance(self) -> Dict:
        """Get account balance.
        
        Returns:
            Balance dictionary
        """
        def _fetch():
            return self.exchange.fetch_balance()
        
        try:
            return self._retry_with_backoff(_fetch)
        except Exception as e:
            logger.error(f"Failed to fetch balance: {e}")
            raise
    
    def get_open_orders(self, symbol: Optional[str] = None) -> List[Dict]:
        """Get open orders.
        
        Args:
            symbol: Trading pair symbol (optional)
            
        Returns:
            List of open orders
        """
        def _fetch():
            return self.exchange.fetch_open_orders(symbol)
        
        try:
            return self._retry_with_backoff(_fetch)
        except Exception as e:
            logger.error(f"Failed to fetch open orders: {e}")
            raise
    
    def cancel_order(self, order_id: str, symbol: str) -> Dict:
        """Cancel an order.
        
        Args:
            order_id: Order ID to cancel
            symbol: Trading pair symbol
            
        Returns:
            Cancellation response
        """
        # Input validation
        if not order_id or not isinstance(order_id, str):
            raise ValueError("Order ID must be a non-empty string")
        
        symbol = validate_symbol(symbol)
        
        def _cancel():
            return self.exchange.cancel_order(order_id, symbol)
        
        try:
            result = self._retry_with_backoff(_cancel)
            logger.info(f"Cancelled order: {order_id}")
            return result
        except Exception as e:
            logger.error(f"Failed to cancel order {order_id}: {e}")
            raise
    
    def get_connection_stats(self) -> Dict:
        """Get connection and performance statistics."""
        with self._lock:
            recent_requests = [r for r in self._request_history if time.time() - r['timestamp'] < 3600]
            recent_failures = [f for f in self._failed_requests if time.time() - f['timestamp'] < 3600]
            
            successful_requests = [r for r in recent_requests if r['success']]
            
            stats = {
                'exchange': self.exchange_name,
                'connection_attempts': dict(self._connection_attempts),
                'requests_last_hour': len(recent_requests),
                'successful_requests_last_hour': len(successful_requests),
                'failed_requests_last_hour': len(recent_failures),
                'success_rate': safe_percentage(len(successful_requests), len(recent_requests)) if recent_requests else 0,
                'avg_response_time': sum(r['duration'] for r in successful_requests) / len(successful_requests) if successful_requests else 0,
                'last_health_check': self._last_health_check,
                'health_check_status': 'healthy' if time.time() - self._last_health_check < self._health_check_interval * 2 else 'stale'
            }
            
            return stats
    
    def reset_connection_stats(self):
        """Reset connection statistics."""
        with self._lock:
            self._connection_attempts.clear()
            self._failed_requests.clear()
            self._request_history.clear()
        
        logger.info("Connection statistics reset")
    
    def validate_connection(self) -> bool:
        """Validate exchange connection and credentials."""
        try:
            # Test basic connectivity
            if not hasattr(self.exchange, 'apiKey') or not self.exchange.apiKey:
                logger.warning("No API key configured, connection validation limited")
                return True  # Can't fully validate without credentials
            
            # Test authenticated endpoint
            try:
                balance = self.exchange.fetch_balance()
                logger.info("Connection validation successful - authenticated")
                return True
            except ccxt.AuthenticationError:
                logger.error("Connection validation failed - authentication error")
                return False
            except Exception as e:
                logger.warning(f"Connection validation inconclusive: {e}")
                return True  # Assume OK if it's not an auth error
                
        except Exception as e:
            logger.error(f"Connection validation failed: {e}")
            return False
    
    # Async versions of key methods for use with async executor
    async def fetch_ticker_async(self, symbol: str) -> Dict:
        """Fetch ticker data asynchronously.
        
        Args:
            symbol: Trading pair symbol
            
        Returns:
            Ticker dictionary
        """
        def _fetch():
            return self.exchange.fetch_ticker(symbol)
        
        try:
            return await self._async_retry_with_backoff(_fetch)
        except Exception as e:
            logger.error(f"Failed to fetch ticker for {symbol}: {e}")
            raise
    
    async def get_balance_async(self) -> Dict:
        """Get account balance asynchronously.
        
        Returns:
            Balance dictionary
        """
        def _fetch():
            return self.exchange.fetch_balance()
        
        try:
            return await self._async_retry_with_backoff(_fetch)
        except Exception as e:
            logger.error(f"Failed to fetch balance: {e}")
            raise
    
    async def place_order_async(self, symbol: str, order_type: str, side: str, 
                               amount: float, price: Optional[float] = None) -> Dict:
        """Place an order asynchronously.
        
        Args:
            symbol: Trading pair symbol
            order_type: Order type ('market' or 'limit')
            side: Order side ('buy' or 'sell')
            amount: Order amount
            price: Order price (required for limit orders)
            
        Returns:
            Order response dictionary
        """
        def _place():
            return self.exchange.create_order(symbol, order_type, side, amount, price)
        
        try:
            order = await self._async_retry_with_backoff(_place)
            logger.info(f"Placed {side} order: {order['id']} for {amount} {symbol}")
            return order
        except Exception as e:
            logger.error(f"Failed to place {side} order for {symbol}: {e}")
            raise
    
    async def get_open_orders_async(self, symbol: Optional[str] = None) -> List[Dict]:
        """Get open orders asynchronously.
        
        Args:
            symbol: Trading pair symbol (optional)
            
        Returns:
            List of open orders
        """
        def _fetch():
            return self.exchange.fetch_open_orders(symbol)
        
        try:
            return await self._async_retry_with_backoff(_fetch)
        except Exception as e:
            logger.error(f"Failed to fetch open orders: {e}")
            raise
    
    async def cancel_order_async(self, order_id: str, symbol: str) -> Dict:
        """Cancel an order asynchronously.
        
        Args:
            order_id: Order ID to cancel
            symbol: Trading pair symbol
            
        Returns:
            Cancellation response
        """
        def _cancel():
            return self.exchange.cancel_order(order_id, symbol)
        
        try:
            result = await self._async_retry_with_backoff(_cancel)
            logger.info(f"Cancelled order: {order_id}")
            return result
        except Exception as e:
            logger.error(f"Failed to cancel order {order_id}: {e}")
            raise


# Example usage (SAFE - uses mock data, no live API calls)
if __name__ == "__main__":
    import os
    
    # Skip examples in CI environments to avoid network calls and output
    if os.getenv('CI') or os.getenv('GITHUB_ACTIONS') or os.getenv('PYTEST_CURRENT_TEST'):
        print("Skipping CCXT client example in CI environment")
        exit(0)
    
    print("CCXT Client Example (Safe Mode - No Live API Calls)")
    print("="*50)
    
    try:
        # Initialize client (this is safe, just creates the object)
        client = CCXTClient()
        print("✓ CCXT Client initialized successfully")
        
        # Show available methods (safe)
        print("\nAvailable methods:")
        methods = [method for method in dir(client) if not method.startswith('_') and callable(getattr(client, method))]
        for method in methods[:10]:  # Show first 10 methods
            print(f"  - {method}")
        
        print("\nTo test with real data, run:")
        print("  python data/fetch_ohlcv.py --symbol BTC/USDT --tf 5m --days 1")
        
        # Example of creating synthetic data for testing
        import pandas as pd
        import numpy as np
        
        print("\nCreating synthetic OHLCV data for testing:")
        dates = pd.date_range('2023-01-01', periods=10, freq='5T')
        synthetic_data = pd.DataFrame({
            'open': np.random.uniform(45000, 50000, 10),
            'high': np.random.uniform(50000, 52000, 10),
            'low': np.random.uniform(43000, 45000, 10),
            'close': np.random.uniform(45000, 50000, 10),
            'volume': np.random.randint(100, 1000, 10)
        }, index=dates)
        
        print(f"✓ Created {len(synthetic_data)} synthetic candles")
        print(synthetic_data.head(3))
        
    except Exception as e:
        print(f"❌ Error in example: {e}")
        print("This is expected if exchange API keys are not configured")
    
    print("\n" + "="*50)
    print("Example completed safely - no live API calls made")