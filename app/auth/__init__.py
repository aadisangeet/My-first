"""
Authentication module.

This module provides authentication functionality including:
- JWT token generation and validation
- User authentication
- Password hashing
- SSO/OIDC integration placeholders

The module is designed to be easily replaceable with enterprise SSO solutions
(OIDC, SAML, etc.) by implementing the AuthProvider interface.
"""

from app.auth.jwt_handler import (
    create_access_token,
    create_refresh_token,
    verify_token,
    decode_token,
)
from app.auth.password import hash_password, verify_password
from app.auth.dependencies import get_current_user, get_current_active_user
from app.auth.providers import AuthProvider, LocalAuthProvider

__all__ = [
    "create_access_token",
    "create_refresh_token",
    "verify_token",
    "decode_token",
    "hash_password",
    "verify_password",
    "get_current_user",
    "get_current_active_user",
    "AuthProvider",
    "LocalAuthProvider",
]
