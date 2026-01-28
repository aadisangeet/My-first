"""
JWT Token handling utilities.

This module provides JWT token creation and validation functionality.
Tokens are used for stateless authentication after initial login.

Security considerations:
- Access tokens are short-lived (default 30 minutes)
- Refresh tokens are longer-lived (default 7 days)
- Tokens are signed using HS256 algorithm
- For production, consider using RS256 with key rotation
"""

from datetime import datetime, timedelta, timezone
from typing import Optional, Dict, Any
import json
import base64
import hmac
import hashlib

from app.core.config import get_settings


def _base64url_encode(data: bytes) -> str:
    """Base64url encode without padding."""
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("utf-8")


def _base64url_decode(data: str) -> bytes:
    """Base64url decode with padding restoration."""
    padding = 4 - len(data) % 4
    if padding != 4:
        data += "=" * padding
    return base64.urlsafe_b64decode(data)


def _create_signature(header_payload: str, secret: str) -> str:
    """Create HMAC-SHA256 signature."""
    signature = hmac.new(
        secret.encode("utf-8"),
        header_payload.encode("utf-8"),
        hashlib.sha256
    ).digest()
    return _base64url_encode(signature)


def create_access_token(
    data: Dict[str, Any],
    expires_delta: Optional[timedelta] = None
) -> str:
    """
    Create a JWT access token.
    
    Args:
        data: Payload data to encode in the token
        expires_delta: Optional custom expiration time
        
    Returns:
        Encoded JWT token string
    """
    settings = get_settings()
    
    to_encode = data.copy()
    
    if expires_delta:
        expire = datetime.now(timezone.utc) + expires_delta
    else:
        expire = datetime.now(timezone.utc) + timedelta(minutes=settings.jwt_access_token_expire_minutes)
    
    to_encode.update({
        "exp": int(expire.timestamp()),
        "iat": int(datetime.now(timezone.utc).timestamp()),
        "type": "access"
    })
    
    header = {"alg": settings.jwt_algorithm, "typ": "JWT"}
    header_encoded = _base64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    payload_encoded = _base64url_encode(json.dumps(to_encode, separators=(",", ":")).encode("utf-8"))
    
    header_payload = f"{header_encoded}.{payload_encoded}"
    signature = _create_signature(header_payload, settings.jwt_secret_key)
    
    return f"{header_payload}.{signature}"


def create_refresh_token(
    data: Dict[str, Any],
    expires_delta: Optional[timedelta] = None
) -> str:
    """
    Create a JWT refresh token.
    
    Refresh tokens are used to obtain new access tokens without re-authentication.
    They have a longer expiration time than access tokens.
    
    Args:
        data: Payload data to encode in the token
        expires_delta: Optional custom expiration time
        
    Returns:
        Encoded JWT refresh token string
    """
    settings = get_settings()
    
    to_encode = data.copy()
    
    if expires_delta:
        expire = datetime.now(timezone.utc) + expires_delta
    else:
        expire = datetime.now(timezone.utc) + timedelta(days=settings.jwt_refresh_token_expire_days)
    
    to_encode.update({
        "exp": int(expire.timestamp()),
        "iat": int(datetime.now(timezone.utc).timestamp()),
        "type": "refresh"
    })
    
    header = {"alg": settings.jwt_algorithm, "typ": "JWT"}
    header_encoded = _base64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    payload_encoded = _base64url_encode(json.dumps(to_encode, separators=(",", ":")).encode("utf-8"))
    
    header_payload = f"{header_encoded}.{payload_encoded}"
    signature = _create_signature(header_payload, settings.jwt_secret_key)
    
    return f"{header_payload}.{signature}"


def verify_token(token: str) -> bool:
    """
    Verify a JWT token's signature and expiration.
    
    Args:
        token: The JWT token to verify
        
    Returns:
        True if the token is valid, False otherwise
    """
    try:
        settings = get_settings()
        
        parts = token.split(".")
        if len(parts) != 3:
            return False
        
        header_encoded, payload_encoded, signature = parts
        
        header_payload = f"{header_encoded}.{payload_encoded}"
        expected_signature = _create_signature(header_payload, settings.jwt_secret_key)
        
        if not hmac.compare_digest(signature, expected_signature):
            return False
        
        payload = json.loads(_base64url_decode(payload_encoded))
        
        exp = payload.get("exp")
        if exp and datetime.now(timezone.utc).timestamp() > exp:
            return False
        
        return True
    except Exception:
        return False


def decode_token(token: str) -> Optional[Dict[str, Any]]:
    """
    Decode and validate a JWT token.
    
    Args:
        token: The JWT token to decode
        
    Returns:
        Decoded payload if valid, None otherwise
    """
    if not verify_token(token):
        return None
    
    try:
        parts = token.split(".")
        payload_encoded = parts[1]
        payload = json.loads(_base64url_decode(payload_encoded))
        return payload
    except Exception:
        return None
