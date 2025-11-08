#!/usr/bin/env python3
"""
Comprehensive security validation script for Strumind Trader.
Tests all security features and validates fixes.
"""

import sys
import os
from pathlib import Path
import traceback
from typing import List, Dict, Any

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

def test_file_security():
    """Test file security features."""
    print("🔒 Testing File Security...")
    results = []
    
    try:
        from utils.file_security import validate_path, FileSecurityError, validate_file_extension
        
        # Test path traversal prevention
        try:
            validate_path("../../../etc/passwd")
            results.append("❌ Path traversal not blocked")
        except FileSecurityError:
            results.append("✅ Path traversal blocked correctly")
        
        # Test file extension validation
        try:
            validate_file_extension("malicious.exe", {'.csv', '.json'})
            results.append("❌ Invalid extension not blocked")
        except FileSecurityError:
            results.append("✅ Invalid extension blocked correctly")
        
        # Test valid operations
        try:
            validate_path("data/test.csv", "data")
            results.append("✅ Valid path accepted")
        except Exception as e:
            results.append(f"❌ Valid path rejected: {e}")
            
    except ImportError as e:
        results.append(f"❌ File security module import failed: {e}")
    
    return results

def test_input_validation():
    """Test input validation features."""
    print("🔍 Testing Input Validation...")
    results = []
    
    try:
        from utils.input_validation import (
            validate_symbol, validate_timeframe, validate_numerical_input,
            sanitize_string_input, ValidationError
        )
        
        # Test symbol validation
        try:
            validate_symbol("BTC/USDT")
            results.append("✅ Valid symbol accepted")
        except Exception as e:
            results.append(f"❌ Valid symbol rejected: {e}")
        
        try:
            validate_symbol("malicious<script>")
            results.append("❌ Malicious symbol not blocked")
        except ValidationError:
            results.append("✅ Malicious symbol blocked correctly")
        
        # Test numerical validation
        try:
            validate_numerical_input("50000", "price", min_val=0, max_val=100000)
            results.append("✅ Valid numerical input accepted")
        except Exception as e:
            results.append(f"❌ Valid numerical input rejected: {e}")
        
        try:
            validate_numerical_input("999999999999", "price", min_val=0, max_val=100000)
            results.append("❌ Out-of-range input not blocked")
        except ValidationError:
            results.append("✅ Out-of-range input blocked correctly")
        
        # Test string sanitization
        try:
            clean = sanitize_string_input("normal text")
            results.append("✅ Normal text sanitized correctly")
        except Exception as e:
            results.append(f"❌ String sanitization failed: {e}")
        
        try:
            sanitize_string_input("<script>alert('xss')</script>")
            results.append("❌ XSS attempt not blocked")
        except ValidationError:
            results.append("✅ XSS attempt blocked correctly")
            
    except ImportError as e:
        results.append(f"❌ Input validation module import failed: {e}")
    
    return results

def test_authentication_security():
    """Test authentication and security features."""
    print("🔐 Testing Authentication Security...")
    results = []
    
    try:
        from utils.auth_security import APISecurityManager, AuthenticationError, RateLimitError
        
        # Test JWT token generation and validation
        try:
            security = APISecurityManager()
            token = security.generate_jwt_token("test_user")
            payload = security.verify_jwt_token(token)
            
            if payload.get('user_id') == 'test_user':
                results.append("✅ JWT token generation and validation working")
            else:
                results.append("❌ JWT token validation failed")
                
        except Exception as e:
            results.append(f"❌ JWT token system failed: {e}")
        
        # Test rate limiting
        try:
            security = APISecurityManager()
            
            # Should pass first few requests
            for i in range(3):
                security.check_rate_limit("test_client", limit=5, window=60)
            
            results.append("✅ Rate limiting allows normal requests")
            
            # Should fail after limit
            try:
                for i in range(10):
                    security.check_rate_limit("test_client", limit=5, window=60)
                results.append("❌ Rate limiting not enforced")
            except RateLimitError:
                results.append("✅ Rate limiting enforced correctly")
                
        except Exception as e:
            results.append(f"❌ Rate limiting system failed: {e}")
        
        # Test password hashing
        try:
            security = APISecurityManager()
            password = "test_password_123"
            hashed, salt = security.hash_password(password)
            
            if security.verify_password(password, hashed, salt):
                results.append("✅ Password hashing and verification working")
            else:
                results.append("❌ Password verification failed")
                
            if security.verify_password("wrong_password", hashed, salt):
                results.append("❌ Password verification accepts wrong password")
            else:
                results.append("✅ Password verification rejects wrong password")
                
        except Exception as e:
            results.append(f"❌ Password hashing system failed: {e}")
            
    except ImportError as e:
        results.append(f"❌ Authentication security module import failed: {e}")
    
    return results

def test_configuration_security():
    """Test configuration security features."""
    print("⚙️ Testing Configuration Security...")
    results = []
    
    try:
        from config import config
        
        # Test basic validation
        try:
            config.validate_basic()
            results.append("✅ Basic configuration validation passed")
        except Exception as e:
            results.append(f"❌ Basic configuration validation failed: {e}")
        
        # Test security warnings
        try:
            warnings = config.get_security_warnings()
            if isinstance(warnings, list):
                results.append(f"✅ Security warnings system working ({len(warnings)} warnings)")
            else:
                results.append("❌ Security warnings system not working")
        except Exception as e:
            results.append(f"❌ Security warnings system failed: {e}")
        
        # Test sanitized config
        try:
            sanitized = config.get_sanitized_config()
            if isinstance(sanitized, dict):
                # Check that sensitive fields are redacted
                sensitive_found = False
                for key, value in sanitized.items():
                    if 'key' in key.lower() or 'secret' in key.lower():
                        if value in ['[REDACTED]', '[NOT_SET]']:
                            sensitive_found = True
                            break
                
                if sensitive_found:
                    results.append("✅ Sensitive data properly redacted in sanitized config")
                else:
                    results.append("⚠️ No sensitive fields found to test redaction")
            else:
                results.append("❌ Sanitized config not returned as dict")
        except Exception as e:
            results.append(f"❌ Config sanitization failed: {e}")
            
    except ImportError as e:
        results.append(f"❌ Configuration module import failed: {e}")
    
    return results

def test_data_loader_security():
    """Test data loader security features."""
    print("📊 Testing Data Loader Security...")
    results = []
    
    try:
        from data.loader import DataLoader
        
        # Test secure initialization
        try:
            loader = DataLoader("data/", base_dir=".")
            results.append("✅ Secure DataLoader initialization working")
        except Exception as e:
            results.append(f"❌ DataLoader initialization failed: {e}")
        
        # Test load statistics
        try:
            loader = DataLoader()
            stats = loader.get_load_statistics()
            if isinstance(stats, dict):
                results.append("✅ Load statistics system working")
            else:
                results.append("❌ Load statistics not returned as dict")
        except Exception as e:
            results.append(f"❌ Load statistics failed: {e}")
            
    except ImportError as e:
        results.append(f"❌ Data loader module import failed: {e}")
    
    return results

def test_exchange_connector_security():
    """Test exchange connector security features."""
    print("🌐 Testing Exchange Connector Security...")
    results = []
    
    try:
        from connectors.ccxt_client import CCXTClient
        
        # Test secure initialization
        try:
            client = CCXTClient('binance')
            results.append("✅ Secure CCXTClient initialization working")
        except Exception as e:
            results.append(f"❌ CCXTClient initialization failed: {e}")
        
        # Test connection statistics
        try:
            client = CCXTClient('binance')
            stats = client.get_connection_stats()
            if isinstance(stats, dict):
                results.append("✅ Connection statistics system working")
            else:
                results.append("❌ Connection statistics not returned as dict")
        except Exception as e:
            results.append(f"❌ Connection statistics failed: {e}")
        
        # Test rate limiting configuration
        try:
            client = CCXTClient('binance')
            client.configure_rate_limit(10, 60)
            results.append("✅ Rate limit configuration working")
        except Exception as e:
            results.append(f"❌ Rate limit configuration failed: {e}")
            
    except ImportError as e:
        results.append(f"❌ Exchange connector module import failed: {e}")
    
    return results

def test_security_config():
    """Test security configuration system."""
    print("🛡️ Testing Security Configuration System...")
    results = []
    
    try:
        from utils.security_config import SecurityConfig, security_config
        
        # Test security config initialization
        try:
            config = SecurityConfig('development')
            results.append("✅ Security configuration initialization working")
        except Exception as e:
            results.append(f"❌ Security configuration initialization failed: {e}")
        
        # Test file size limits
        try:
            limit = security_config.get_file_size_limit('data')
            if isinstance(limit, int) and limit > 0:
                results.append("✅ File size limit configuration working")
            else:
                results.append("❌ File size limit not properly configured")
        except Exception as e:
            results.append(f"❌ File size limit configuration failed: {e}")
        
        # Test allowed extensions
        try:
            extensions = security_config.get_allowed_extensions('data')
            if isinstance(extensions, set) and len(extensions) > 0:
                results.append("✅ Allowed extensions configuration working")
            else:
                results.append("❌ Allowed extensions not properly configured")
        except Exception as e:
            results.append(f"❌ Allowed extensions configuration failed: {e}")
        
        # Test environment validation
        try:
            issues = security_config.validate_environment()
            if isinstance(issues, list):
                results.append(f"✅ Environment validation working ({len(issues)} issues found)")
            else:
                results.append("❌ Environment validation not working")
        except Exception as e:
            results.append(f"❌ Environment validation failed: {e}")
            
    except ImportError as e:
        results.append(f"❌ Security configuration module import failed: {e}")
    
    return results

def run_comprehensive_security_test():
    """Run comprehensive security validation."""
    print("🔒 STRUMIND TRADER - COMPREHENSIVE SECURITY VALIDATION")
    print("=" * 60)
    
    all_results = {}
    
    # Run all security tests
    test_functions = [
        ("File Security", test_file_security),
        ("Input Validation", test_input_validation),
        ("Authentication Security", test_authentication_security),
        ("Configuration Security", test_configuration_security),
        ("Data Loader Security", test_data_loader_security),
        ("Exchange Connector Security", test_exchange_connector_security),
        ("Security Configuration", test_security_config),
    ]
    
    total_tests = 0
    passed_tests = 0
    
    for test_name, test_func in test_functions:
        print(f"\n{test_name}:")
        print("-" * 40)
        
        try:
            results = test_func()
            all_results[test_name] = results
            
            for result in results:
                print(f"  {result}")
                total_tests += 1
                if result.startswith("✅"):
                    passed_tests += 1
                    
        except Exception as e:
            error_msg = f"❌ Test suite failed: {e}"
            print(f"  {error_msg}")
            all_results[test_name] = [error_msg]
            total_tests += 1
    
    # Summary
    print("\n" + "=" * 60)
    print("🎯 SECURITY VALIDATION SUMMARY")
    print("=" * 60)
    
    success_rate = (passed_tests / total_tests * 100) if total_tests > 0 else 0
    
    print(f"Total Tests: {total_tests}")
    print(f"Passed: {passed_tests}")
    print(f"Failed: {total_tests - passed_tests}")
    print(f"Success Rate: {success_rate:.1f}%")
    
    if success_rate >= 90:
        print("\n🎉 EXCELLENT: Security validation passed with high confidence!")
        print("✅ System is ready for production deployment.")
    elif success_rate >= 75:
        print("\n⚠️ GOOD: Most security features working, some issues to address.")
        print("🔧 Review failed tests and fix issues before production.")
    else:
        print("\n❌ CRITICAL: Significant security issues detected!")
        print("🚨 DO NOT deploy to production until issues are resolved.")
    
    # Detailed failure analysis
    failed_tests = []
    for test_name, results in all_results.items():
        for result in results:
            if result.startswith("❌"):
                failed_tests.append(f"{test_name}: {result}")
    
    if failed_tests:
        print(f"\n🔍 FAILED TESTS ({len(failed_tests)}):")
        print("-" * 40)
        for failure in failed_tests:
            print(f"  {failure}")
    
    return success_rate >= 90

def main():
    """Main function."""
    try:
        success = run_comprehensive_security_test()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\n⚠️ Security validation interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Security validation failed with error: {e}")
        print("\nFull traceback:")
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()