"""
API client for interacting with the Strumind Trader metrics API.
"""

import requests
import json
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


class TradingAPIClient:
    """Client for interacting with the trading metrics API."""
    
    def __init__(self, base_url: str = "http://localhost:8001", api_key: Optional[str] = None):
        """Initialize API client.
        
        Args:
            base_url: Base URL of the API
            api_key: API key for authentication
        """
        self.base_url = base_url.rstrip('/')
        self.api_key = api_key
        self.session = requests.Session()
        
        if self.api_key:
            self.session.headers.update({
                'Authorization': f'Bearer {self.api_key}',
                'Content-Type': 'application/json'
            })
    
    def _make_request(self, method: str, endpoint: str, **kwargs) -> Dict[str, Any]:
        """Make HTTP request to API.
        
        Args:
            method: HTTP method
            endpoint: API endpoint
            **kwargs: Additional request parameters
            
        Returns:
            Response JSON data
        """
        url = f"{self.base_url}{endpoint}"
        
        try:
            response = self.session.request(method, url, **kwargs)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            logger.error(f"API request failed: {e}")
            raise
    
    def get_health(self) -> Dict[str, Any]:
        """Get system health status."""
        return self._make_request('GET', '/health')
    
    def get_status(self) -> Dict[str, Any]:
        """Get current system status."""
        return self._make_request('GET', '/status')
    
    def get_metrics_summary(self) -> Dict[str, Any]:
        """Get trading metrics summary."""
        return self._make_request('GET', '/metrics/summary')
    
    def get_risk_report(self) -> Dict[str, Any]:
        """Get detailed risk management report."""
        return self._make_request('GET', '/risk/report')
    
    def activate_kill_switch(self) -> Dict[str, Any]:
        """Activate emergency kill switch."""
        return self._make_request('POST', '/control/kill_switch')
    
    def reset_kill_switch(self) -> Dict[str, Any]:
        """Reset kill switch to allow trading."""
        return self._make_request('POST', '/control/reset_kill_switch')
    
    def close_all_positions(self) -> Dict[str, Any]:
        """Close all open positions."""
        return self._make_request('POST', '/control/close_positions')
    
    def cancel_all_orders(self) -> Dict[str, Any]:
        """Cancel all pending orders."""
        return self._make_request('POST', '/control/cancel_orders')
    
    def get_system_info(self) -> Dict[str, Any]:
        """Get system information and capabilities."""
        return self._make_request('GET', '/control/system_info')
    
    def print_status_summary(self):
        """Print a formatted status summary."""
        try:
            status = self.get_status()
            metrics = self.get_metrics_summary()
            
            print("\n" + "="*50)
            print("TRADING SYSTEM STATUS")
            print("="*50)
            
            # System health
            health = self.get_health()
            print(f"System Status: {health.get('status', 'unknown')}")
            print(f"Uptime: {health.get('uptime_seconds', 0):.0f} seconds")
            
            # Risk management
            if 'risk_manager' in status:
                risk = status['risk_manager']
                print(f"\nRisk Management:")
                print(f"  Kill Switch: {'ACTIVE' if risk.get('kill_switch_active') else 'Inactive'}")
                print(f"  Can Trade: {'Yes' if risk.get('can_trade') else 'No'}")
                print(f"  Current Drawdown: {risk.get('current_drawdown_pct', 0):.2f}%")
                print(f"  Open Positions: {risk.get('position_count', 0)}")
            
            # Trading metrics
            if 'portfolio' in metrics:
                portfolio = metrics['portfolio']
                print(f"\nPortfolio:")
                print(f"  Value: ${portfolio.get('value', 0):.2f}")
                print(f"  Realized PnL: ${portfolio.get('realized_pnl', 0):.2f}")
                print(f"  Unrealized PnL: ${portfolio.get('unrealized_pnl', 0):.2f}")
                print(f"  Win Rate: {portfolio.get('win_rate_pct', 0):.1f}%")
            
            # Executor status
            if 'executor' in status:
                executor = status['executor']
                print(f"\nExecutor:")
                print(f"  Running: {'Yes' if executor.get('is_running') else 'No'}")
                print(f"  Total Trades: {executor.get('trade_count', 0)}")
                print(f"  Open Positions: {len(executor.get('positions', {}))}")
            
            print("="*50)
            
        except Exception as e:
            print(f"Failed to get status: {e}")


# Example usage and testing functions
def test_api_endpoints(api_key: Optional[str] = None):
    """Test API endpoints functionality."""
    client = TradingAPIClient(api_key=api_key)
    
    print("Testing Strumind Trader API endpoints...")
    
    try:
        # Test public endpoints
        print("\n1. Testing public endpoints:")
        
        health = client.get_health()
        print(f"   Health: {health.get('status')}")
        
        system_info = client.get_system_info()
        print(f"   Features: {list(system_info.get('features', {}).keys())}")
        
        # Test status endpoints
        print("\n2. Testing status endpoints:")
        
        status = client.get_status()
        print(f"   Status keys: {list(status.keys())}")
        
        metrics = client.get_metrics_summary()
        print(f"   Metrics keys: {list(metrics.keys())}")
        
        # Test authenticated endpoints (if API key provided)
        if api_key:
            print("\n3. Testing authenticated endpoints:")
            
            try:
                risk_report = client.get_risk_report()
                print(f"   Risk report: {risk_report.get('can_trade', 'N/A')}")
            except Exception as e:
                print(f"   Risk report failed: {e}")
            
            # Note: Not testing kill switch activation in automated test
            print("   Kill switch endpoints available (not tested automatically)")
        
        print("\n✅ API endpoints test completed successfully!")
        
    except Exception as e:
        print(f"\n❌ API test failed: {e}")


if __name__ == "__main__":
    import os
    
    # Skip examples in CI environments to avoid network calls and output
    if os.getenv('CI') or os.getenv('GITHUB_ACTIONS') or os.getenv('PYTEST_CURRENT_TEST'):
        print("Skipping API client example in CI environment")
        exit(0)
    
    print("Trading API Client Example")
    print("="*40)
    
    print("This example demonstrates the API client usage.")
    print("Note: Requires the metrics API server to be running.")
    print()
    
    # Check if API server is likely running
    import socket
    
    def check_api_server(host='localhost', port=8001):
        """Check if API server is running."""
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(1)
            result = sock.connect_ex((host, port))
            sock.close()
            return result == 0
        except Exception as e:
            logger.debug(f"Failed to check API server at {host}:{port}: {e}")
            return False
    
    try:
        if check_api_server():
            print("✓ API server detected at localhost:8001")
            print("\nTesting API endpoints (safe read-only calls)...")
            
            try:
                # Test without authentication (safe)
                test_api_endpoints()
                
                print("\nTesting client status summary...")
                # Example of using the client (safe read-only)
                client = TradingAPIClient()
                client.print_status_summary()
                
            except Exception as e:
                print(f"❌ API test failed: {e}")
                print("This is expected if the API server is not fully configured")
        else:
            print("ℹ️ API server not detected - skipping network tests")
            print("✓ API client module loaded successfully")
    except Exception as e:
        print(f"Example error (expected in some environments): {e}")
    
    else:
        print("⚠️  API server not detected at localhost:8001")
        print("\nTo test the API client:")
        print("1. Start the trading system with metrics:")
        print("   python src/cli.py papertrade --model models/xgb_model.joblib --metrics")
        print("2. Or start just the metrics API:")
        print("   python -c \"from src.utils.metrics import start_metrics_api; start_metrics_api()\"")
        print("3. Then run this example again")
        
        print("\nShowing client initialization (safe):")
        client = TradingAPIClient()
        print(f"✓ Client initialized with base URL: {client.base_url}")
        print(f"✓ Available methods: {[m for m in dir(client) if not m.startswith('_') and 'get' in m][:5]}...")
    
    print("\n" + "="*40)
    print("Example completed safely")