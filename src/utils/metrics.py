"""
Metrics collection and monitoring utilities.
"""

import time
import logging
from typing import Dict, Any, Optional
from datetime import datetime
from prometheus_client import Counter, Histogram, Gauge, start_http_server
from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.responses import JSONResponse
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
import uvicorn
import threading
import json
import hashlib
import hmac
from typing import Optional

try:
    from ..config import config
except ImportError:
    # Fallback for direct execution
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).parent.parent))
    from config import config

logger = logging.getLogger(__name__)


class MetricsCollector:
    """Prometheus metrics collector for trading system."""
    
    def __init__(self):
        """Initialize metrics collector."""
        # Trading metrics
        self.trades_total = Counter('trades_total', 'Total number of trades', ['side', 'symbol'])
        self.trade_pnl = Histogram('trade_pnl_dollars', 'Trade PnL in dollars', ['side', 'symbol'])
        self.trade_duration = Histogram('trade_duration_seconds', 'Trade duration in seconds')
        
        # Position metrics
        self.open_positions = Gauge('open_positions_total', 'Number of open positions')
        self.total_exposure = Gauge('total_exposure_dollars', 'Total portfolio exposure in dollars')
        self.unrealized_pnl = Gauge('unrealized_pnl_dollars', 'Unrealized PnL in dollars')
        
        # Portfolio metrics
        self.portfolio_value = Gauge('portfolio_value_dollars', 'Total portfolio value')
        self.realized_pnl = Gauge('realized_pnl_dollars', 'Realized PnL in dollars')
        self.drawdown = Gauge('drawdown_percent', 'Current drawdown percentage')
        self.win_rate = Gauge('win_rate_percent', 'Win rate percentage')
        
        # System metrics
        self.prediction_latency = Histogram('prediction_latency_seconds', 'Model prediction latency')
        self.order_latency = Histogram('order_latency_seconds', 'Order execution latency')
        self.heartbeat = Gauge('system_heartbeat_timestamp', 'System heartbeat timestamp')
        
        # Error metrics
        self.errors_total = Counter('errors_total', 'Total number of errors', ['type', 'component'])
        self.api_errors = Counter('api_errors_total', 'API errors', ['exchange', 'endpoint'])
        
        # Model metrics
        self.predictions_total = Counter('predictions_total', 'Total predictions made', ['model'])
        self.model_accuracy = Gauge('model_accuracy_percent', 'Model accuracy percentage', ['model'])
        
        logger.info("Initialized Prometheus metrics collector")
    
    def record_trade(self, side: str, symbol: str, pnl: float, duration_seconds: float):
        """Record a completed trade.
        
        Args:
            side: Trade side ('long' or 'short')
            symbol: Trading symbol
            pnl: Trade PnL in dollars
            duration_seconds: Trade duration in seconds
        """
        self.trades_total.labels(side=side, symbol=symbol).inc()
        self.trade_pnl.labels(side=side, symbol=symbol).observe(pnl)
        self.trade_duration.observe(duration_seconds)
    
    def update_positions(self, count: int, total_exposure: float, unrealized_pnl: float):
        """Update position metrics.
        
        Args:
            count: Number of open positions
            total_exposure: Total exposure in dollars
            unrealized_pnl: Unrealized PnL in dollars
        """
        self.open_positions.set(count)
        self.total_exposure.set(total_exposure)
        self.unrealized_pnl.set(unrealized_pnl)
    
    def update_portfolio(self, value: float, realized_pnl: float, drawdown_pct: float, win_rate_pct: float):
        """Update portfolio metrics.
        
        Args:
            value: Total portfolio value
            realized_pnl: Realized PnL
            drawdown_pct: Current drawdown percentage
            win_rate_pct: Win rate percentage
        """
        self.portfolio_value.set(value)
        self.realized_pnl.set(realized_pnl)
        self.drawdown.set(drawdown_pct)
        self.win_rate.set(win_rate_pct)
    
    def record_prediction(self, model: str, latency_seconds: float):
        """Record a model prediction.
        
        Args:
            model: Model name
            latency_seconds: Prediction latency in seconds
        """
        self.predictions_total.labels(model=model).inc()
        self.prediction_latency.observe(latency_seconds)
    
    def record_order(self, latency_seconds: float):
        """Record order execution.
        
        Args:
            latency_seconds: Order execution latency
        """
        self.order_latency.observe(latency_seconds)
    
    def record_error(self, error_type: str, component: str):
        """Record an error.
        
        Args:
            error_type: Type of error
            component: Component where error occurred
        """
        self.errors_total.labels(type=error_type, component=component).inc()
    
    def record_api_error(self, exchange: str, endpoint: str):
        """Record an API error.
        
        Args:
            exchange: Exchange name
            endpoint: API endpoint
        """
        self.api_errors.labels(exchange=exchange, endpoint=endpoint).inc()
    
    def update_heartbeat(self):
        """Update system heartbeat."""
        self.heartbeat.set(time.time())
    
    def update_model_accuracy(self, model: str, accuracy_pct: float):
        """Update model accuracy.
        
        Args:
            model: Model name
            accuracy_pct: Accuracy percentage
        """
        self.model_accuracy.labels(model=model).set(accuracy_pct)


class TradingMetricsAPI:
    """FastAPI server for trading metrics and status with risk management integration."""
    
    def __init__(self, metrics_collector: MetricsCollector, risk_manager=None, executor=None):
        """Initialize metrics API.
        
        Args:
            metrics_collector: Metrics collector instance
            risk_manager: RiskManager instance for kill-switch control
            executor: TradingExecutor instance for system control
        """
        self.metrics = metrics_collector
        self.risk_manager = risk_manager
        self.executor = executor
        self.app = FastAPI(title="Strumind Trader Metrics API")
        self.current_status = {}
        self.security = HTTPBearer(auto_error=False)
        
        # API authentication settings
        self.api_key = config.API_KEY if hasattr(config, 'API_KEY') else None
        self.api_secret = config.API_SECRET if hasattr(config, 'API_SECRET') else None
        
        self.setup_routes()
    
    def _verify_api_key(self, credentials: Optional[HTTPAuthorizationCredentials] = None) -> bool:
        """Verify API key authentication.
        
        Args:
            credentials: HTTP authorization credentials
            
        Returns:
            True if authenticated, False otherwise
        """
        if not self.api_key:
            # No API key configured, allow access (development mode)
            return True
        
        if not credentials:
            return False
        
        # Simple bearer token authentication
        return credentials.credentials == self.api_key
    
    def _verify_signature(self, payload: str, signature: str) -> bool:
        """Verify HMAC signature for sensitive operations.
        
        Args:
            payload: Request payload
            signature: HMAC signature to verify
            
        Returns:
            True if signature is valid
        """
        if not self.api_secret:
            return True  # No secret configured, skip verification
        
        expected_signature = hmac.new(
            self.api_secret.encode(),
            payload.encode(),
            hashlib.sha256
        ).hexdigest()
        
        return hmac.compare_digest(signature, expected_signature)
    
    async def _get_authenticated_user(self, credentials: HTTPAuthorizationCredentials = Depends(HTTPBearer(auto_error=False))):
        """Dependency for authenticated endpoints."""
        if not self._verify_api_key(credentials):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid API key",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return True
    
    def setup_routes(self):
        """Setup API routes."""
        
        @self.app.get("/")
        async def root():
            return {"message": "Strumind Trader Metrics API", "status": "running"}
        
        @self.app.get("/health")
        async def health():
            return {
                "status": "healthy",
                "timestamp": datetime.now().isoformat(),
                "uptime_seconds": time.time() - self.start_time if hasattr(self, 'start_time') else 0,
                "risk_manager_connected": self.risk_manager is not None,
                "executor_connected": self.executor is not None
            }
        
        @self.app.get("/status")
        async def status():
            """Get current system status."""
            status_data = self.current_status.copy()
            
            # Add real-time risk manager status if available
            if self.risk_manager:
                risk_report = self.risk_manager.get_risk_report()
                status_data.update({
                    "risk_manager": {
                        "kill_switch_active": risk_report.get("kill_switch_active", False),
                        "can_trade": risk_report.get("can_trade", False),
                        "current_drawdown_pct": risk_report.get("current_drawdown_pct", 0),
                        "position_count": risk_report.get("position_count", 0),
                        "total_exposure": risk_report.get("total_exposure", 0)
                    }
                })
            
            # Add executor status if available
            if self.executor:
                executor_status = self.executor.get_status()
                status_data.update({
                    "executor": {
                        "is_running": executor_status.get("is_running", False),
                        "positions": executor_status.get("positions", {}),
                        "total_pnl": executor_status.get("total_pnl", 0),
                        "trade_count": executor_status.get("trade_count", 0)
                    }
                })
            
            return JSONResponse(content=status_data)
        
        @self.app.get("/metrics/summary")
        async def metrics_summary():
            """Get trading metrics summary."""
            summary = {
                "portfolio": {
                    "value": self.current_status.get("portfolio_value", 0),
                    "realized_pnl": self.current_status.get("realized_pnl", 0),
                    "unrealized_pnl": self.current_status.get("unrealized_pnl", 0),
                    "drawdown_pct": self.current_status.get("drawdown_pct", 0),
                    "win_rate_pct": self.current_status.get("win_rate_pct", 0)
                },
                "positions": {
                    "count": self.current_status.get("position_count", 0),
                    "total_exposure": self.current_status.get("total_exposure", 0)
                },
                "trading": {
                    "total_trades": self.current_status.get("total_trades", 0),
                    "can_trade": self.current_status.get("can_trade", False),
                    "kill_switch_active": self.current_status.get("kill_switch_active", False)
                }
            }
            
            # Add real-time data from risk manager
            if self.risk_manager:
                risk_report = self.risk_manager.get_risk_report()
                summary["risk"] = {
                    "current_drawdown_pct": risk_report.get("current_drawdown_pct", 0),
                    "max_drawdown_pct": risk_report.get("max_drawdown_pct", 0),
                    "daily_pnl": risk_report.get("daily_pnl", 0),
                    "exposure_pct": risk_report.get("exposure_pct", 0),
                    "kill_switch_active": risk_report.get("kill_switch_active", False)
                }
            
            return summary
        
        @self.app.get("/risk/report")
        async def risk_report():
            """Get detailed risk management report."""
            if not self.risk_manager:
                raise HTTPException(status_code=503, detail="Risk manager not available")
            
            return self.risk_manager.get_risk_report()
        
        @self.app.post("/control/kill_switch")
        async def activate_kill_switch(authenticated: bool = Depends(self._get_authenticated_user)):
            """Activate emergency kill switch to stop all trading."""
            if not self.risk_manager:
                raise HTTPException(status_code=503, detail="Risk manager not available")
            
            try:
                # Activate kill switch in risk manager
                self.risk_manager.kill_switch_active = True
                
                # Stop executor if available
                if self.executor and self.executor.is_running:
                    await self.executor.close_all_positions("api_kill_switch")
                    await self.executor.cancel_all_orders()
                    logger.critical("Kill switch activated via API - All positions closed")
                
                # Record the action
                self.metrics.record_error("kill_switch_activated", "api")
                
                return {
                    "message": "Kill switch activated successfully",
                    "timestamp": datetime.now().isoformat(),
                    "action": "all_trading_stopped",
                    "positions_closed": True if self.executor else False
                }
                
            except Exception as e:
                logger.error(f"Failed to activate kill switch via API: {e}")
                raise HTTPException(status_code=500, detail=f"Failed to activate kill switch: {str(e)}")
        
        @self.app.post("/control/reset_kill_switch")
        async def reset_kill_switch(authenticated: bool = Depends(self._get_authenticated_user)):
            """Reset kill switch to allow trading (use with caution)."""
            if not self.risk_manager:
                raise HTTPException(status_code=503, detail="Risk manager not available")
            
            try:
                # Check if it's safe to reset
                risk_report = self.risk_manager.get_risk_report()
                current_drawdown = abs(risk_report.get("current_drawdown_pct", 0))
                max_allowed_drawdown = self.risk_manager.max_drawdown_pct * 100
                
                if current_drawdown >= max_allowed_drawdown * 0.8:  # 80% of max drawdown
                    raise HTTPException(
                        status_code=400, 
                        detail=f"Cannot reset kill switch: drawdown too high ({current_drawdown:.2f}%)"
                    )
                
                # Reset kill switch
                self.risk_manager.reset_kill_switch()
                
                logger.warning("Kill switch reset via API - Trading re-enabled")
                
                return {
                    "message": "Kill switch reset successfully",
                    "timestamp": datetime.now().isoformat(),
                    "action": "trading_enabled",
                    "warning": "Monitor system closely after reset"
                }
                
            except HTTPException:
                raise
            except Exception as e:
                logger.error(f"Failed to reset kill switch via API: {e}")
                raise HTTPException(status_code=500, detail=f"Failed to reset kill switch: {str(e)}")
        
        @self.app.post("/control/close_positions")
        async def close_all_positions(authenticated: bool = Depends(self._get_authenticated_user)):
            """Close all open positions immediately."""
            if not self.executor:
                raise HTTPException(status_code=503, detail="Executor not available")
            
            try:
                positions_before = len(self.executor.positions)
                await self.executor.close_all_positions("api_close_all")
                
                return {
                    "message": "All positions closed successfully",
                    "timestamp": datetime.now().isoformat(),
                    "positions_closed": positions_before
                }
                
            except Exception as e:
                logger.error(f"Failed to close positions via API: {e}")
                raise HTTPException(status_code=500, detail=f"Failed to close positions: {str(e)}")
        
        @self.app.post("/control/cancel_orders")
        async def cancel_all_orders(authenticated: bool = Depends(self._get_authenticated_user)):
            """Cancel all pending orders."""
            if not self.executor:
                raise HTTPException(status_code=503, detail="Executor not available")
            
            try:
                await self.executor.cancel_all_orders()
                
                return {
                    "message": "All orders cancelled successfully",
                    "timestamp": datetime.now().isoformat()
                }
                
            except Exception as e:
                logger.error(f"Failed to cancel orders via API: {e}")
                raise HTTPException(status_code=500, detail=f"Failed to cancel orders: {str(e)}")
        
        @self.app.get("/control/system_info")
        async def system_info():
            """Get system information and capabilities."""
            return {
                "api_version": "1.0.0",
                "features": {
                    "kill_switch": self.risk_manager is not None,
                    "position_control": self.executor is not None,
                    "risk_monitoring": self.risk_manager is not None,
                    "metrics_collection": True,
                    "authentication": self.api_key is not None
                },
                "endpoints": {
                    "public": ["/", "/health", "/status", "/metrics/summary", "/control/system_info"],
                    "authenticated": ["/control/kill_switch", "/control/reset_kill_switch", 
                                    "/control/close_positions", "/control/cancel_orders", "/risk/report"]
                }
            }
    
    def update_status(self, status: Dict[str, Any]):
        """Update current status.
        
        Args:
            status: Status dictionary
        """
        self.current_status = {
            **status,
            "last_updated": datetime.now().isoformat()
        }
    
    def set_risk_manager(self, risk_manager):
        """Set or update the risk manager instance.
        
        Args:
            risk_manager: RiskManager instance
        """
        self.risk_manager = risk_manager
        logger.info("Risk manager connected to metrics API")
    
    def set_executor(self, executor):
        """Set or update the executor instance.
        
        Args:
            executor: TradingExecutor instance
        """
        self.executor = executor
        logger.info("Executor connected to metrics API")
    
    def start_server(self, host: str = "0.0.0.0", port: int = 8000):
        """Start the metrics API server.
        
        Args:
            host: Server host
            port: Server port
        """
        self.start_time = time.time()
        
        def run_server():
            uvicorn.run(self.app, host=host, port=port, log_level="info")
        
        server_thread = threading.Thread(target=run_server, daemon=True)
        server_thread.start()
        
        logger.info(f"Started metrics API server on {host}:{port}")


class PerformanceTracker:
    """Performance tracking and analysis utilities."""
    
    def __init__(self):
        """Initialize performance tracker."""
        self.trades = []
        self.equity_curve = []
        self.daily_returns = []
        self.start_time = datetime.now()
        self.start_capital = 0
    
    def add_trade(self, trade_data: Dict[str, Any]):
        """Add a trade record.
        
        Args:
            trade_data: Trade data dictionary
        """
        trade_data['timestamp'] = datetime.now().isoformat()
        self.trades.append(trade_data)
    
    def update_equity(self, equity: float):
        """Update equity curve.
        
        Args:
            equity: Current equity value
        """
        self.equity_curve.append({
            'timestamp': datetime.now().isoformat(),
            'equity': equity
        })
        
        if self.start_capital == 0:
            self.start_capital = equity
    
    def calculate_metrics(self) -> Dict[str, Any]:
        """Calculate performance metrics.
        
        Returns:
            Performance metrics dictionary
        """
        if not self.trades or not self.equity_curve:
            return {}
        
        # Basic metrics
        total_trades = len(self.trades)
        winning_trades = [t for t in self.trades if t.get('pnl', 0) > 0]
        losing_trades = [t for t in self.trades if t.get('pnl', 0) <= 0]
        
        # Import numerical safety utilities
        from .numerical_safety import safe_divide, safe_percentage, safe_average, safe_sum, clamp_value
        
        # Win rate with safe division
        win_rate = safe_divide(len(winning_trades), total_trades, 0.0)
        
        # PnL metrics with safe calculations
        total_pnl = safe_sum([t.get('pnl', 0) for t in self.trades], 0.0)
        
        # Average win/loss with safe division
        winning_pnls = [t.get('pnl', 0) for t in winning_trades]
        losing_pnls = [t.get('pnl', 0) for t in losing_trades]
        
        avg_win = safe_average(winning_pnls, 0.0)
        avg_loss = safe_average(losing_pnls, 0.0)
        
        # Profit factor with safe calculation
        total_wins = safe_sum(winning_pnls, 0.0)
        total_losses = abs(safe_sum(losing_pnls, 0.0))
        
        # Use safe division for profit factor, cap at reasonable maximum
        if total_losses > 0:
            profit_factor = safe_divide(total_wins, total_losses, 0.0)
            profit_factor = clamp_value(profit_factor, 0.0, 999.0)  # Cap at 999 instead of infinity
        elif total_wins > 0:
            profit_factor = 999.0  # Very high but finite profit factor
        else:
            profit_factor = 1.0  # Neutral (no wins, no losses)
        
        # Return metrics with safe calculation
        current_equity = self.equity_curve[-1]['equity'] if self.equity_curve else self.start_capital
        total_return = safe_percentage(current_equity, self.start_capital, 0.0)
        
        # Time metrics with safe division
        runtime_seconds = (datetime.now() - self.start_time).total_seconds()
        runtime_hours = safe_divide(runtime_seconds, 3600, 0.0)
        trades_per_hour = safe_divide(total_trades, runtime_hours, 0.0)
        
        return {
            'total_trades': total_trades,
            'win_rate_pct': clamp_value(win_rate * 100, 0.0, 100.0),
            'profit_factor': profit_factor,
            'avg_win': clamp_value(avg_win, -1e6, 1e6),
            'avg_loss': clamp_value(avg_loss, -1e6, 1e6),
            'total_pnl': clamp_value(total_pnl, -1e9, 1e9),
            'total_return_pct': clamp_value(total_return, -100.0, 10000.0),
            'current_equity': clamp_value(current_equity, 0.0, 1e9),
            'runtime_hours': clamp_value(runtime_hours, 0.0, 1e6),
            'trades_per_hour': clamp_value(trades_per_hour, 0.0, 1000.0)
        }
    
    def export_data(self, filepath: str):
        """Export performance data to JSON file.
        
        Args:
            filepath: Output file path
        """
        data = {
            'trades': self.trades,
            'equity_curve': self.equity_curve,
            'metrics': self.calculate_metrics(),
            'export_timestamp': datetime.now().isoformat()
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        
        logger.info(f"Exported performance data to {filepath}")


# Global metrics instances
metrics_collector = MetricsCollector()
performance_tracker = PerformanceTracker()

# Global metrics API instance (will be initialized with components)
metrics_api = None

# Prometheus server state
_prometheus_server_started = False

# Auto-start metrics if explicitly enabled (backward compatibility)
# This is disabled by default to avoid side effects during imports/testing
if config.METRICS_ENABLED and config.METRICS_AUTO_START:
    try:
        init_prometheus_server(force=True)
        logger.info("Auto-started Prometheus server on import (METRICS_AUTO_START=true)")
    except Exception as e:
        logger.warning(f"Failed to auto-start Prometheus server: {e}")


def init_prometheus_server(port: int = None, force: bool = False):
    """Initialize Prometheus metrics server.
    
    Args:
        port: Port to start server on (defaults to config.PROMETHEUS_PORT)
        force: Force start even if METRICS_ENABLED is False
        
    Returns:
        bool: True if server started successfully
    """
    global _prometheus_server_started
    
    if _prometheus_server_started:
        logger.debug("Prometheus server already started")
        return True
    
    if not force and not config.METRICS_ENABLED:
        logger.debug("Prometheus metrics disabled in config")
        return False
    
    if port is None:
        port = config.PROMETHEUS_PORT
    
    try:
        start_http_server(port)
        _prometheus_server_started = True
        logger.info(f"Started Prometheus metrics server on port {port}")
        return True
    except Exception as e:
        logger.error(f"Failed to start Prometheus server: {e}")
        return False


def initialize_metrics_api(risk_manager=None, executor=None):
    """Initialize the metrics API with system components.
    
    Args:
        risk_manager: RiskManager instance
        executor: TradingExecutor instance
    """
    global metrics_api
    metrics_api = TradingMetricsAPI(metrics_collector, risk_manager, executor)
    logger.info("Metrics API initialized with system components")


def init_metrics_system(enable_prometheus: bool = None, 
                       prometheus_port: int = None,
                       risk_manager=None, 
                       executor=None):
    """Initialize the complete metrics system.
    
    Args:
        enable_prometheus: Whether to start Prometheus server (defaults to config.METRICS_ENABLED)
        prometheus_port: Port for Prometheus server (defaults to config.PROMETHEUS_PORT)
        risk_manager: RiskManager instance for API integration
        executor: TradingExecutor instance for API integration
        
    Returns:
        dict: Status of initialization
    """
    results = {
        'prometheus_started': False,
        'api_initialized': False
    }
    
    # Initialize Prometheus server if requested
    if enable_prometheus is None:
        enable_prometheus = config.METRICS_ENABLED
    
    if enable_prometheus:
        results['prometheus_started'] = init_prometheus_server(prometheus_port, force=True)
    
    # Initialize metrics API if components provided
    if risk_manager is not None or executor is not None:
        initialize_metrics_api(risk_manager, executor)
        results['api_initialized'] = True
    
    logger.info(f"Metrics system initialized: {results}")
    return results


def start_metrics_api(host: str = "0.0.0.0", port: int = None, risk_manager=None, executor=None):
    """Start the metrics API server.
    
    Args:
        host: Server host
        port: Server port
        risk_manager: RiskManager instance
        executor: TradingExecutor instance
    """
    global metrics_api
    
    if port is None:
        port = config.API_PORT
    
    # Initialize Prometheus server if enabled
    if config.METRICS_ENABLED:
        init_prometheus_server()
    
    # Initialize with components if not already done
    if metrics_api is None:
        initialize_metrics_api(risk_manager, executor)
    
    metrics_api.start_server(host, port)


# Example usage (SAFE - no automatic server startup)
if __name__ == "__main__":
    import os
    
    # Skip examples in CI environments to avoid output
    if os.getenv('CI') or os.getenv('GITHUB_ACTIONS') or os.getenv('PYTEST_CURRENT_TEST'):
        print("Skipping metrics example in CI environment")
        exit(0)
    
    print("Metrics System Example (Safe Mode)")
    print("="*40)
    
    # Test metrics collection (safe)
    print("1. Testing metrics collection...")
    metrics_collector.record_trade('long', 'BTC/USDT', 100.0, 3600)
    metrics_collector.update_positions(2, 50000, 200)
    metrics_collector.update_portfolio(10500, 500, -2.5, 65.0)
    metrics_collector.update_heartbeat()
    print("   ✓ Metrics collection working")
    
    # Test performance tracking (safe)
    print("2. Testing performance tracking...")
    performance_tracker.add_trade({
        'symbol': 'BTC/USDT',
        'side': 'long',
        'pnl': 100.0,
        'duration': 3600
    })
    performance_tracker.update_equity(10100)
    
    metrics = performance_tracker.calculate_metrics()
    print(f"   ✓ Performance metrics: {len(metrics)} calculated")
    
    # Show initialization options (safe)
    print("3. Metrics system initialization options:")
    print("   - init_prometheus_server(): Start Prometheus metrics")
    print("   - initialize_metrics_api(): Initialize FastAPI server")
    print("   - init_metrics_system(): Initialize complete system")
    print("   - start_metrics_api(): Start API with auto-init")
    
    print("\n4. To start servers manually:")
    print("   python -c \"from src.utils.metrics import init_metrics_system; init_metrics_system(True)\"")
    print("   python -c \"from src.utils.metrics import start_metrics_api; start_metrics_api()\"")
    
    print("\n✅ Example completed safely - no servers started automatically")
    print("="*40)