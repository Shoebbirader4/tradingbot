"""
Live trading executor with position management and risk controls.
"""

import asyncio
import logging
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
import json

try:
    from ..connectors.ccxt_client import CCXTClient
    from ..config import config
    from .risk import RiskManager
except ImportError:
    # Fallback for direct execution
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).parent.parent))
    from connectors.ccxt_client import CCXTClient
    from config import config
    from execution.risk import RiskManager

logger = logging.getLogger(__name__)


@dataclass
class Position:
    """Trading position."""
    symbol: str
    side: str  # 'long' or 'short'
    size: float
    entry_price: float
    entry_time: datetime
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    unrealized_pnl: float = 0.0
    market_value: float = 0.0


@dataclass
class Order:
    """Trading order."""
    id: str
    symbol: str
    side: str  # 'buy' or 'sell'
    type: str  # 'market' or 'limit'
    amount: float
    price: Optional[float] = None
    status: str = 'pending'
    created_at: datetime = field(default_factory=datetime.now)
    filled_at: Optional[datetime] = None
    filled_price: Optional[float] = None
    filled_amount: float = 0.0


class TradingExecutor:
    """Live trading executor with risk management."""
    
    def __init__(self, 
                 exchange_client: CCXTClient,
                 risk_manager: RiskManager,
                 symbol: str = 'BTC/USDT',
                 dry_run: bool = True):
        """Initialize trading executor.
        
        Args:
            exchange_client: Exchange client
            risk_manager: Risk manager
            symbol: Trading symbol
            dry_run: Whether to run in paper trading mode
        """
        self.client = exchange_client
        self.risk_manager = risk_manager
        self.symbol = symbol
        self.dry_run = dry_run
        
        # Trading state
        self.positions: Dict[str, Position] = {}
        self.orders: Dict[str, Order] = {}
        self.balance: Dict[str, float] = {}
        self.is_running = False
        
        # Performance tracking
        self.total_pnl = 0.0
        self.trade_count = 0
        self.last_update = datetime.now()
        
        # Background task management
        self._monitor_tasks = []
        
        logger.info(f"Initialized executor for {symbol} (dry_run={dry_run})")
        
        # Check if client supports async methods
        self._client_has_async = hasattr(self.client, 'fetch_ticker_async')
        if self._client_has_async:
            logger.debug("Using async CCXT client methods for better performance")
        
        # Metrics API integration
        self.metrics_api = None
    
    async def start(self):
        """Start the trading executor."""
        logger.info("Starting trading executor")
        self.is_running = True
        
        # Initialize balance
        await self.update_balance()
        
        # Start monitoring tasks as background tasks
        self._monitor_tasks = [
            asyncio.create_task(self.monitor_positions()),
            asyncio.create_task(self.monitor_orders()),
            asyncio.create_task(self.risk_monitor())
        ]
        
        logger.info("Trading executor started with background monitoring tasks")
    
    async def stop(self):
        """Stop the trading executor."""
        logger.info("Stopping trading executor")
        self.is_running = False
        
        # Cancel background monitoring tasks
        if hasattr(self, '_monitor_tasks'):
            for task in self._monitor_tasks:
                if not task.done():
                    task.cancel()
            
            # Wait for tasks to complete cancellation
            try:
                await asyncio.gather(*self._monitor_tasks, return_exceptions=True)
            except Exception as e:
                logger.debug(f"Exception during task cancellation: {e}")
        
        # Close all positions
        await self.close_all_positions("system_shutdown")
        
        # Cancel all orders
        await self.cancel_all_orders()
        
        logger.info("Trading executor stopped")
    
    async def execute_signal(self, 
                           signal: int, 
                           probability: float,
                           current_price: float,
                           atr: float) -> bool:
        """Execute trading signal.
        
        Args:
            signal: Trading signal (1 for buy, -1 for sell, 0 for hold)
            probability: Model probability
            current_price: Current market price
            atr: Average True Range for stop loss calculation
            
        Returns:
            True if order was placed successfully
        """
        # Auto-start executor if not running (for convenience)
        if not self.is_running:
            logger.info("Auto-starting executor for signal execution")
            await self.start()
        
        # Check if we already have a position
        current_position = self.positions.get(self.symbol)
        
        # Risk checks
        if not self.risk_manager.can_trade():
            logger.warning("Risk manager blocked trading")
            return False
        
        # Signal processing
        if signal == 0:
            return True  # No action needed
        
        # Check probability threshold
        if probability < config.PREDICTION_THRESHOLD:
            logger.debug(f"Probability {probability:.3f} below threshold {config.PREDICTION_THRESHOLD}")
            return True
        
        # Close existing position if signal is opposite
        if current_position and np.sign(signal) != np.sign(self._position_side_to_signal(current_position.side)):
            await self.close_position(self.symbol, "signal_reversal")
        
        # Open new position if no current position
        if not current_position:
            return await self.open_position(signal, current_price, atr, probability)
        
        return True
    
    async def open_position(self, 
                          signal: int, 
                          price: float, 
                          atr: float,
                          probability: float) -> bool:
        """Open a new position.
        
        Args:
            signal: Trading signal (1 for long, -1 for short)
            price: Entry price
            atr: Average True Range
            probability: Model probability
            
        Returns:
            True if position was opened successfully
        """
        try:
            # Calculate position size
            position_size = self.risk_manager.calculate_position_size(
                price, atr, self.get_available_capital()
            )
            
            if position_size == 0:
                logger.warning("Position size is zero, skipping trade")
                return False
            
            # Determine order side
            side = 'buy' if signal > 0 else 'sell'
            position_side = 'long' if signal > 0 else 'short'
            
            # Calculate stop loss and take profit
            if signal > 0:  # Long position
                stop_loss = price - (atr * config.STOP_LOSS_ATR_MULTIPLIER)
                take_profit = price + (atr * config.TAKE_PROFIT_ATR_MULTIPLIER)
            else:  # Short position
                stop_loss = price + (atr * config.STOP_LOSS_ATR_MULTIPLIER)
                take_profit = price - (atr * config.TAKE_PROFIT_ATR_MULTIPLIER)
            
            # Place market order
            if self.dry_run:
                order_id = f"dry_run_{datetime.now().timestamp()}"
                filled_price = price * (1 + config.SLIPPAGE * np.sign(signal))
                
                # Create position
                position = Position(
                    symbol=self.symbol,
                    side=position_side,
                    size=position_size,
                    entry_price=filled_price,
                    entry_time=datetime.now(),
                    stop_loss=stop_loss,
                    take_profit=take_profit
                )
                
                self.positions[self.symbol] = position
                self.trade_count += 1
                
                logger.info(f"Opened {position_side} position: {position_size:.6f} @ {filled_price:.2f}")
                
            else:
                # Place real order (use async if available)
                if self._client_has_async:
                    order_response = await self.client.place_order_async(
                        self.symbol, 'market', side, position_size
                    )
                else:
                    order_response = self.client.place_order(
                        self.symbol, 'market', side, position_size
                    )
                
                if order_response:
                    # Create position (simplified - in reality, wait for fill confirmation)
                    position = Position(
                        symbol=self.symbol,
                        side=position_side,
                        size=position_size,
                        entry_price=order_response.get('price', price),
                        entry_time=datetime.now(),
                        stop_loss=stop_loss,
                        take_profit=take_profit
                    )
                    
                    self.positions[self.symbol] = position
                    self.trade_count += 1
                    
                    logger.info(f"Placed {side} order: {order_response['id']}")
            
            # Update risk manager
            self.risk_manager.on_position_opened(position)
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to open position: {e}")
            return False
    
    async def close_position(self, symbol: str, reason: str = "manual") -> bool:
        """Close a position.
        
        Args:
            symbol: Trading symbol
            reason: Reason for closing
            
        Returns:
            True if position was closed successfully
        """
        position = self.positions.get(symbol)
        if not position:
            logger.warning(f"No position found for {symbol}")
            return False
        
        try:
            # Determine order side (opposite of position)
            side = 'sell' if position.side == 'long' else 'buy'
            
            if self.dry_run:
                # Get current price (use async if available)
                if self._client_has_async:
                    ticker = await self.client.fetch_ticker_async(symbol)
                else:
                    ticker = self.client.fetch_ticker(symbol)
                current_price = ticker['last']
                
                # Calculate PnL
                if position.side == 'long':
                    pnl = position.size * (current_price - position.entry_price)
                else:
                    pnl = position.size * (position.entry_price - current_price)
                
                # Apply slippage
                exit_price = current_price * (1 - config.SLIPPAGE * (1 if side == 'sell' else -1))
                
                # Apply fees
                fees = position.size * exit_price * config.TRANSACTION_COST
                pnl_net = pnl - fees
                
                self.total_pnl += pnl_net
                
                logger.info(f"Closed {position.side} position: PnL = ${pnl_net:.2f} (reason: {reason})")
                
            else:
                # Place real order (use async if available)
                if self._client_has_async:
                    order_response = await self.client.place_order_async(
                        symbol, 'market', side, position.size
                    )
                else:
                    order_response = self.client.place_order(
                        symbol, 'market', side, position.size
                    )
                
                if order_response:
                    logger.info(f"Placed close order: {order_response['id']} (reason: {reason})")
            
            # Update risk manager
            self.risk_manager.on_position_closed(position, pnl_net if self.dry_run else 0)
            
            # Remove position
            del self.positions[symbol]
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to close position for {symbol}: {e}")
            return False
    
    async def close_all_positions(self, reason: str = "manual"):
        """Close all open positions."""
        symbols = list(self.positions.keys())
        for symbol in symbols:
            await self.close_position(symbol, reason)
    
    async def cancel_all_orders(self):
        """Cancel all open orders."""
        if self.dry_run:
            self.orders.clear()
            return
        
        try:
            # Get and cancel orders (use async if available)
            if self._client_has_async:
                open_orders = await self.client.get_open_orders_async(self.symbol)
                for order in open_orders:
                    await self.client.cancel_order_async(order['id'], self.symbol)
                    logger.info(f"Cancelled order: {order['id']}")
            else:
                open_orders = self.client.get_open_orders(self.symbol)
                for order in open_orders:
                    self.client.cancel_order(order['id'], self.symbol)
                    logger.info(f"Cancelled order: {order['id']}")
        except Exception as e:
            logger.error(f"Failed to cancel orders: {e}")
    
    async def monitor_positions(self):
        """Monitor positions for stop loss and take profit."""
        logger.debug("Position monitoring task started")
        
        try:
            while self.is_running:
                try:
                    for symbol, position in list(self.positions.items()):
                        # Get current price (use async if available)
                        if self._client_has_async:
                            ticker = await self.client.fetch_ticker_async(symbol)
                        else:
                            ticker = self.client.fetch_ticker(symbol)
                        current_price = ticker['last']
                        
                        # Update unrealized PnL
                        if position.side == 'long':
                            position.unrealized_pnl = position.size * (current_price - position.entry_price)
                        else:
                            position.unrealized_pnl = position.size * (position.entry_price - current_price)
                        
                        position.market_value = position.size * current_price
                        
                        # Check stop loss
                        if position.stop_loss:
                            if (position.side == 'long' and current_price <= position.stop_loss) or \
                               (position.side == 'short' and current_price >= position.stop_loss):
                                await self.close_position(symbol, "stop_loss")
                                continue
                        
                        # Check take profit
                        if position.take_profit:
                            if (position.side == 'long' and current_price >= position.take_profit) or \
                               (position.side == 'short' and current_price <= position.take_profit):
                                await self.close_position(symbol, "take_profit")
                                continue
                    
                    await asyncio.sleep(1)  # Check every second
                    
                except asyncio.CancelledError:
                    logger.debug("Position monitoring task cancelled")
                    break
                except Exception as e:
                    logger.error(f"Error in position monitoring: {e}")
                    await asyncio.sleep(5)
        
        except asyncio.CancelledError:
            logger.debug("Position monitoring task cancelled")
        finally:
            logger.debug("Position monitoring task ended")
    
    async def monitor_orders(self):
        """Monitor order status."""
        logger.debug("Order monitoring task started")
        
        try:
            while self.is_running:
                try:
                    if not self.dry_run:
                        # Check order status for real trading (use async if available)
                        if self._client_has_async:
                            open_orders = await self.client.get_open_orders_async(self.symbol)
                        else:
                            open_orders = self.client.get_open_orders(self.symbol)
                        # Update order status logic here
                        pass
                    
                    await asyncio.sleep(5)  # Check every 5 seconds
                    
                except asyncio.CancelledError:
                    logger.debug("Order monitoring task cancelled")
                    break
                except Exception as e:
                    logger.error(f"Error in order monitoring: {e}")
                    await asyncio.sleep(10)
        
        except asyncio.CancelledError:
            logger.debug("Order monitoring task cancelled")
        finally:
            logger.debug("Order monitoring task ended")
    
    async def risk_monitor(self):
        """Monitor risk metrics and trigger kill switch if needed."""
        logger.debug("Risk monitoring task started")
        
        try:
            while self.is_running:
                try:
                    # Update risk manager with current state
                    total_exposure = sum(pos.market_value for pos in self.positions.values())
                    unrealized_pnl = sum(pos.unrealized_pnl for pos in self.positions.values())
                    
                    self.risk_manager.update_metrics(
                        total_exposure=total_exposure,
                        unrealized_pnl=unrealized_pnl,
                        realized_pnl=self.total_pnl
                    )
                    
                    # Check kill switch
                    if self.risk_manager.should_kill_switch():
                        logger.critical("KILL SWITCH ACTIVATED - Closing all positions")
                        await self.close_all_positions("kill_switch")
                        self.is_running = False
                        break
                    
                    await asyncio.sleep(10)  # Check every 10 seconds
                    
                except asyncio.CancelledError:
                    logger.debug("Risk monitoring task cancelled")
                    break
                except Exception as e:
                    logger.error(f"Error in risk monitoring: {e}")
                    await asyncio.sleep(30)
        
        except asyncio.CancelledError:
            logger.debug("Risk monitoring task cancelled")
        finally:
            logger.debug("Risk monitoring task ended")
    
    async def update_balance(self):
        """Update account balance."""
        try:
            if self.dry_run:
                # Use paper trading balance from risk manager (consistent source)
                initial_capital = self.risk_manager.initial_capital if self.risk_manager else config.INITIAL_CAPITAL
                self.balance = {
                    'USDT': initial_capital,
                    'BTC': 0.0
                }
                logger.debug(f"Using paper trading balance: ${initial_capital}")
            else:
                # Get balance (use async if available)
                if self._client_has_async:
                    balance_response = await self.client.get_balance_async()
                else:
                    balance_response = self.client.get_balance()
                self.balance = {
                    asset: info['free'] 
                    for asset, info in balance_response.items() 
                    if info['free'] > 0
                }
                logger.debug(f"Updated live balance: {len(self.balance)} assets")
            
            logger.debug(f"Current balance: {self.balance}")
            
        except Exception as e:
            logger.error(f"Failed to update balance: {e}")
    
    def get_available_capital(self) -> float:
        """Get available capital for trading."""
        base_currency = 'USDT'  # Assuming USDT as base
        return self.balance.get(base_currency, 0.0)
    
    def _position_side_to_signal(self, side: str) -> int:
        """Convert position side to signal."""
        return 1 if side == 'long' else -1
    
    def get_status(self) -> Dict[str, Any]:
        """Get current executor status."""
        return {
            'is_running': self.is_running,
            'monitoring_active': self.is_monitoring_active(),
            'monitor_tasks_count': len(self._monitor_tasks) if hasattr(self, '_monitor_tasks') else 0,
            'positions': {
                symbol: {
                    'side': pos.side,
                    'size': pos.size,
                    'entry_price': pos.entry_price,
                    'unrealized_pnl': pos.unrealized_pnl,
                    'market_value': pos.market_value
                }
                for symbol, pos in self.positions.items()
            },
            'balance': self.balance,
            'total_pnl': self.total_pnl,
            'trade_count': self.trade_count,
            'last_update': self.last_update.isoformat()
        }
    
    def save_state(self, filepath: str):
        """Save executor state to file."""
        state = {
            'positions': {
                symbol: {
                    'symbol': pos.symbol,
                    'side': pos.side,
                    'size': pos.size,
                    'entry_price': pos.entry_price,
                    'entry_time': pos.entry_time.isoformat(),
                    'stop_loss': pos.stop_loss,
                    'take_profit': pos.take_profit,
                    'unrealized_pnl': pos.unrealized_pnl
                }
                for symbol, pos in self.positions.items()
            },
            'total_pnl': self.total_pnl,
            'trade_count': self.trade_count,
            'balance': self.balance
        }
        
        with open(filepath, 'w') as f:
            json.dump(state, f, indent=2)
        
        logger.info(f"Saved executor state to {filepath}")
    
    def load_state(self, filepath: str):
        """Load executor state from file."""
        try:
            with open(filepath, 'r') as f:
                state = json.load(f)
            
            # Restore positions
            self.positions = {}
            for symbol, pos_data in state.get('positions', {}).items():
                position = Position(
                    symbol=pos_data['symbol'],
                    side=pos_data['side'],
                    size=pos_data['size'],
                    entry_price=pos_data['entry_price'],
                    entry_time=datetime.fromisoformat(pos_data['entry_time']),
                    stop_loss=pos_data.get('stop_loss'),
                    take_profit=pos_data.get('take_profit'),
                    unrealized_pnl=pos_data.get('unrealized_pnl', 0.0)
                )
                self.positions[symbol] = position
            
            # Restore other state
            self.total_pnl = state.get('total_pnl', 0.0)
            self.trade_count = state.get('trade_count', 0)
            self.balance = state.get('balance', {})
            
            logger.info(f"Loaded executor state from {filepath}")
            
        except Exception as e:
            logger.error(f"Failed to load state from {filepath}: {e}")
    
    def connect_metrics_api(self, metrics_api):
        """Connect to metrics API for status reporting.
        
        Args:
            metrics_api: TradingMetricsAPI instance
        """
        self.metrics_api = metrics_api
        if hasattr(metrics_api, 'set_executor'):
            metrics_api.set_executor(self)
        logger.info("Connected to metrics API")
    
    def update_metrics_status(self):
        """Update metrics API with current status."""
        if self.metrics_api:
            status = self.get_status()
            self.metrics_api.update_status(status)
    
    def is_monitoring_active(self) -> bool:
        """Check if background monitoring tasks are active."""
        if not hasattr(self, '_monitor_tasks') or not self._monitor_tasks:
            return False
        
        return any(not task.done() for task in self._monitor_tasks)
    
    async def ensure_started(self):
        """Ensure executor is started with monitoring tasks."""
        if not self.is_running or not self.is_monitoring_active():
            await self.start()


# Example usage (SAFE - paper trading mode only)
if __name__ == "__main__":
    import os
    
    # Skip examples in CI environments to avoid network calls and output
    if os.getenv('CI') or os.getenv('GITHUB_ACTIONS') or os.getenv('PYTEST_CURRENT_TEST'):
        print("Skipping executor example in CI environment")
        exit(0)
    
    print("Trading Executor Example (Safe Paper Trading Mode)")
    print("="*55)
    
    try:
        # Import with fallback for direct execution
        try:
            from ..connectors.ccxt_client import CCXTClient
            from .risk import RiskManager
        except ImportError:
            import sys
            from pathlib import Path
            sys.path.append(str(Path(__file__).parent.parent))
            from connectors.ccxt_client import CCXTClient
            from execution.risk import RiskManager
        
        # Initialize components (SAFE - dry_run=True ensures no real trades)
        print("Initializing components...")
        client = CCXTClient()
        risk_manager = RiskManager(initial_capital=10000)
        executor = TradingExecutor(client, risk_manager, symbol='BTC/USDT', dry_run=True)
        
        print("✓ Components initialized in PAPER TRADING mode")
        print(f"✓ Risk Manager: ${risk_manager.initial_capital} initial capital")
        print(f"✓ Executor: {executor.symbol} symbol, dry_run={executor.dry_run}")
        
        # Example signal execution (SAFE - simulated only)
        async def test_execution():
            print("\nStarting paper trading simulation...")
            
            # Start the executor (now returns immediately with background tasks)
            await executor.start()
            print("✓ Executor started with background monitoring")
            
            # Note: This will NOT make real trades due to dry_run=True
            print("⚠️  This is PAPER TRADING - no real money at risk")
            
            # Wait a moment for monitoring tasks to initialize
            await asyncio.sleep(0.5)
            
            # Simulate trading signals
            print("\n1. Simulating BUY signal (probability: 0.7, price: $50,000)")
            result1 = await executor.execute_signal(1, 0.7, 50000, 1000)
            print(f"   Result: {'Success' if result1 else 'Failed'}")
            
            # Show current status
            status = executor.get_status()
            print(f"   Positions: {len(status['positions'])}")
            print(f"   Total PnL: ${status['total_pnl']:.2f}")
            
            await asyncio.sleep(2)  # Allow monitoring tasks to run
            
            print("\n2. Simulating SELL signal (probability: 0.8, price: $51,000)")
            result2 = await executor.execute_signal(-1, 0.8, 51000, 1000)
            print(f"   Result: {'Success' if result2 else 'Failed'}")
            
            # Final status
            final_status = executor.get_status()
            print(f"\nFinal Status:")
            print(f"   Positions: {len(final_status['positions'])}")
            print(f"   Total PnL: ${final_status['total_pnl']:.2f}")
            print(f"   Trade Count: {final_status['trade_count']}")
            
            # Properly stop the executor
            await executor.stop()
            print("✓ Executor stopped and background tasks cancelled")
            
            print("\n✅ Paper trading simulation completed safely")
        
        # Run test
        print("\nRunning async simulation...")
        asyncio.run(test_execution())
        
    except Exception as e:
        print(f"❌ Error in example: {e}")
        print("This may occur if dependencies are missing or configuration is invalid")
    
    print("\n" + "="*55)
    print("Example completed - no real trades were executed")