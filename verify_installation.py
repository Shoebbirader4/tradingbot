#!/usr/bin/env python3
"""
Installation verification script for the trading system.
Run this script to verify all dependencies and modules are properly installed.
"""
import sys
import importlib
from pathlib import Path

def check_dependencies():
    """Check if all required dependencies are installed."""
    print("🔧 CHECKING DEPENDENCIES")
    print("="*40)
    
    dependencies = [
        ('ccxt', 'CCXT exchange connectivity'),
        ('pandas', 'Data manipulation'),
        ('numpy', 'Numerical computing'),
        ('sklearn', 'Machine learning'),
        ('xgboost', 'XGBoost model'),
        ('lightgbm', 'LightGBM model'),
        ('torch', 'PyTorch deep learning'),
        ('ta', 'Technical analysis'),
        ('yfinance', 'Yahoo Finance data'),
        ('fastapi', 'Web API framework'),
        ('uvicorn', 'ASGI server'),
        ('matplotlib', 'Plotting'),
        ('seaborn', 'Statistical visualization'),
        ('dotenv', 'Environment variables'),
        ('prometheus_client', 'Metrics monitoring'),
        ('asyncio_throttle', 'Rate limiting')
    ]
    
    missing_deps = []
    
    for dep_name, description in dependencies:
        try:
            module = importlib.import_module(dep_name)
            version = getattr(module, '__version__', 'unknown')
            print(f"✅ {dep_name:20s} {version:15s} - {description}")
        except ImportError:
            print(f"❌ {dep_name:20s} {'MISSING':15s} - {description}")
            missing_deps.append(dep_name)
    
    return missing_deps

def check_trading_modules():
    """Check if all trading system modules can be imported."""
    print("\n🔧 CHECKING TRADING SYSTEM MODULES")
    print("="*40)
    
    # Add src to path
    src_path = Path(__file__).parent / 'src'
    sys.path.insert(0, str(src_path))
    
    modules = [
        ('config', 'config', 'Configuration management'),
        ('connectors.ccxt_client', 'CCXTClient', 'Exchange connectivity'),
        ('execution.risk', 'RiskManager', 'Risk management'),
        ('execution.executor', 'TradingExecutor', 'Trade execution'),
        ('utils.metrics', 'MetricsCollector', 'Performance metrics'),
        ('utils.numerical_safety', 'safe_divide', 'Numerical safety'),
        ('data.features', 'FeatureEngineer', 'Feature engineering'),
        ('models.tft_candidate', 'SimplifiedTFT', 'TFT model'),
        ('models.lstm_model', 'LSTMTrainerWrapper', 'LSTM model'),
        ('models.baseline_xgb', 'XGBoostTrader', 'XGBoost model'),
        ('backtest.backtester', 'Backtester', 'Backtesting engine')
    ]
    
    failed_modules = []
    
    for module_name, class_name, description in modules:
        try:
            module = importlib.import_module(module_name)
            if hasattr(module, class_name):
                print(f"✅ {module_name:25s} {class_name:20s} - {description}")
            else:
                print(f"⚠️  {module_name:25s} {class_name:20s} - {description} (class not found)")
                failed_modules.append((module_name, class_name))
        except Exception as e:
            print(f"❌ {module_name:25s} {class_name:20s} - {description} ({e})")
            failed_modules.append((module_name, class_name))
    
    return failed_modules

def main():
    """Run complete installation verification."""
    print("🛡️ TRADING SYSTEM INSTALLATION VERIFICATION")
    print("="*60)
    
    # Check dependencies
    missing_deps = check_dependencies()
    
    # Check trading modules
    failed_modules = check_trading_modules()
    
    # Summary
    print("\n" + "="*60)
    print("INSTALLATION VERIFICATION SUMMARY")
    print("="*60)
    
    if not missing_deps and not failed_modules:
        print("🎉 INSTALLATION VERIFICATION PASSED!")
        print("\n✅ All dependencies installed correctly")
        print("✅ All trading system modules working")
        print("\n🚀 SYSTEM IS READY FOR USE!")
        print("\n📋 Available Components:")
        print("  • Data fetching and processing")
        print("  • Feature engineering with safety checks")
        print("  • Machine learning models (XGBoost, LSTM, TFT)")
        print("  • Risk management system")
        print("  • Trading execution engine")
        print("  • Backtesting framework")
        print("  • Monitoring and metrics")
        print("  • Memory management")
        print("  • Numerical stability")
        
        print("\n💡 Next Steps:")
        print("  1. Configure your .env file with API keys")
        print("  2. Run: python example_workflow.py")
        print("  3. Or start with: python src/cli.py --help")
        
        return True
    else:
        print("❌ INSTALLATION VERIFICATION FAILED!")
        
        if missing_deps:
            print(f"\n📦 Missing Dependencies ({len(missing_deps)}):")
            for dep in missing_deps:
                print(f"  • {dep}")
            print("\nTo install missing dependencies:")
            print(f"  pip install {' '.join(missing_deps)}")
        
        if failed_modules:
            print(f"\n🔧 Module Issues ({len(failed_modules)}):")
            for module_name, class_name in failed_modules:
                print(f"  • {module_name}.{class_name}")
        
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)