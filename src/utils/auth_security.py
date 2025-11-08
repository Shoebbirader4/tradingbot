"""
Authentication and API security utilities.
"""

import hashlib
import hmac
import secrets
import time
from typing import Dict, Optional, Tuple
import jwt
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)

class AuthenticationError(Exception):
    """Raised when authentication fails."""
    pass

class RateLimitError(Exception):
    """Raised when rate limit is exceeded."""
    pass

class APISecurityManager:
    """Manages API authentication and security."""
    
    def __init__(self, secret_key: Optional[str] = None):
        self.secret_key = secret_key or secrets.token_urlsafe(32)
        self.rate_limits = {}
        self.failed_attempts = {}
        
    def generate_api_key(self) -> str:
        """Generate a secure API key."""
        return secrets.token_urlsafe(32)
    
    def generate_jwt_token(self, user_id: str, expires_in: int = 3600) -> str:
        """
        Generate JWT token for authentication.
        
        Args:
            user_id: User identifier
            expires_in: Token expiration time in seconds
            
        Returns:
            JWT token string
        """
        payload = {
            'user_id': user_id,
            'exp': datetime.utcnow() + timedelta(seconds=expires_in),
            'iat': datetime.utcnow(),
            'jti': secrets.token_urlsafe(16)  # Unique token ID
        }
        
        return jwt.encode(payload, self.secret_key, algorithm='HS256')
    
    def verify_jwt_token(self, token: str) -> Dict:
        """
        Verify JWT token and return payload.
        
        Args:
            token: JWT token to verify
            
        Returns:
            Token payload
            
        Raises:
            AuthenticationError: If token is invalid
        """
        try:
            payload = jwt.decode(token, self.secret_key, algorithms=['HS256'])
            return payload
        except jwt.ExpiredSignatureError:
            raise AuthenticationError("Token has expired")
        except jwt.InvalidTokenError:
            raise AuthenticationError("Invalid token")
    
    def hash_password(self, password: str) -> Tuple[str, str]:
        """
        Hash password with salt.
        
        Args:
            password: Plain text password
            
        Returns:
            Tuple of (hashed_password, salt)
        """
        salt = secrets.token_hex(32)
        hashed = hashlib.pbkdf2_hmac('sha256', password.encode(), salt.encode(), 100000)
        return hashed.hex(), salt
    
    def verify_password(self, password: str, hashed_password: str, salt: str) -> bool:
        """
        Verify password against hash.
        
        Args:
            password: Plain text password
            hashed_password: Stored hash
            salt: Password salt
            
        Returns:
            True if password matches
        """
        hashed = hashlib.pbkdf2_hmac('sha256', password.encode(), salt.encode(), 100000)
        return hmac.compare_digest(hashed.hex(), hashed_password)
    
    def check_rate_limit(self, identifier: str, limit: int = 100, window: int = 3600) -> bool:
        """
        Check if request is within rate limit.
        
        Args:
            identifier: Client identifier (IP, user ID, etc.)
            limit: Maximum requests per window
            window: Time window in seconds
            
        Returns:
            True if within limit
            
        Raises:
            RateLimitError: If rate limit exceeded
        """
        now = time.time()
        
        if identifier not in self.rate_limits:
            self.rate_limits[identifier] = []
        
        # Clean old entries
        self.rate_limits[identifier] = [
            timestamp for timestamp in self.rate_limits[identifier]
            if now - timestamp < window
        ]
        
        # Check limit
        if len(self.rate_limits[identifier]) >= limit:
            raise RateLimitError(f"Rate limit exceeded: {limit} requests per {window} seconds")
        
        # Add current request
        self.rate_limits[identifier].append(now)
        return True
    
    def record_failed_attempt(self, identifier: str, max_attempts: int = 5, lockout_time: int = 900):
        """
        Record failed authentication attempt.
        
        Args:
            identifier: Client identifier
            max_attempts: Maximum failed attempts before lockout
            lockout_time: Lockout duration in seconds
            
        Raises:
            AuthenticationError: If account is locked out
        """
        now = time.time()
        
        if identifier not in self.failed_attempts:
            self.failed_attempts[identifier] = []
        
        # Clean old attempts
        self.failed_attempts[identifier] = [
            timestamp for timestamp in self.failed_attempts[identifier]
            if now - timestamp < lockout_time
        ]
        
        # Check if locked out
        if len(self.failed_attempts[identifier]) >= max_attempts:
            raise AuthenticationError(f"Account locked due to {max_attempts} failed attempts")
        
        # Record attempt
        self.failed_attempts[identifier].append(now)
    
    def clear_failed_attempts(self, identifier: str):
        """Clear failed attempts for identifier."""
        if identifier in self.failed_attempts:
            del self.failed_attempts[identifier]
    
    def generate_csrf_token(self) -> str:
        """Generate CSRF token."""
        return secrets.token_urlsafe(32)
    
    def verify_csrf_token(self, token: str, stored_token: str) -> bool:
        """Verify CSRF token."""
        return hmac.compare_digest(token, stored_token)

class SecureAPIClient:
    """Secure API client with authentication and rate limiting."""
    
    def __init__(self, api_key: str, secret_key: str, base_url: str):
        self.api_key = api_key
        self.secret_key = secret_key
        self.base_url = base_url.rstrip('/')
        self.session_token = None
        self.token_expires = None
        
    def _generate_signature(self, method: str, endpoint: str, params: Dict, timestamp: str) -> str:
        """Generate request signature for authentication."""
        # Create query string
        query_string = '&'.join([f"{k}={v}" for k, v in sorted(params.items())])
        
        # Create message to sign
        message = f"{method.upper()}{endpoint}{query_string}{timestamp}"
        
        # Generate HMAC signature
        signature = hmac.new(
            self.secret_key.encode(),
            message.encode(),
            hashlib.sha256
        ).hexdigest()
        
        return signature
    
    def _get_headers(self, method: str, endpoint: str, params: Dict) -> Dict[str, str]:
        """Generate authenticated request headers."""
        timestamp = str(int(time.time() * 1000))
        signature = self._generate_signature(method, endpoint, params, timestamp)
        
        return {
            'X-API-Key': self.api_key,
            'X-Timestamp': timestamp,
            'X-Signature': signature,
            'Content-Type': 'application/json',
            'User-Agent': 'StrumindTrader/1.0'
        }
    
    def authenticate(self) -> bool:
        """Authenticate with the API and get session token."""
        try:
            # Implementation would depend on specific API
            # This is a template for secure authentication
            auth_data = {
                'api_key': self.api_key,
                'timestamp': int(time.time())
            }
            
            # Generate signature for auth request
            signature = self._generate_signature('POST', '/auth', auth_data, str(auth_data['timestamp']))
            auth_data['signature'] = signature
            
            # Make auth request (implementation needed)
            # response = requests.post(f"{self.base_url}/auth", json=auth_data)
            # self.session_token = response.json()['token']
            # self.token_expires = time.time() + response.json()['expires_in']
            
            return True
            
        except Exception as e:
            logger.error(f"Authentication failed: {e}")
            return False
    
    def is_authenticated(self) -> bool:
        """Check if client is authenticated and token is valid."""
        return (
            self.session_token is not None and
            self.token_expires is not None and
            time.time() < self.token_expires
        )
    
    def refresh_token(self) -> bool:
        """Refresh authentication token."""
        return self.authenticate()

def validate_api_permissions(required_permissions: list, user_permissions: list) -> bool:
    """
    Validate user has required API permissions.
    
    Args:
        required_permissions: List of required permissions
        user_permissions: List of user's permissions
        
    Returns:
        True if user has all required permissions
    """
    return all(perm in user_permissions for perm in required_permissions)

def secure_compare(a: str, b: str) -> bool:
    """
    Timing-safe string comparison to prevent timing attacks.
    
    Args:
        a: First string
        b: Second string
        
    Returns:
        True if strings are equal
    """
    return hmac.compare_digest(a.encode(), b.encode())

def generate_nonce() -> str:
    """Generate cryptographically secure nonce."""
    return secrets.token_urlsafe(16)

def validate_request_signature(request_data: str, signature: str, secret: str) -> bool:
    """
    Validate request signature for webhook security.
    
    Args:
        request_data: Raw request data
        signature: Provided signature
        secret: Webhook secret
        
    Returns:
        True if signature is valid
    """
    expected_signature = hmac.new(
        secret.encode(),
        request_data.encode(),
        hashlib.sha256
    ).hexdigest()
    
    return secure_compare(signature, expected_signature)