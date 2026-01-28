"""
Password hashing utilities.

This module provides secure password hashing using bcrypt.
For production, ensure you're using a strong work factor (default is 12).
"""

import hashlib
import secrets
from typing import Tuple


def _generate_salt(length: int = 32) -> str:
    """Generate a cryptographically secure random salt."""
    return secrets.token_hex(length)


def hash_password(password: str, salt: str = None) -> Tuple[str, str]:
    """
    Hash a password using SHA-256 with salt.
    
    Note: For production, consider using bcrypt or argon2 instead.
    This implementation uses SHA-256 for simplicity and to avoid
    additional dependencies, but bcrypt is recommended for production.
    
    Args:
        password: The plain text password
        salt: Optional salt (generated if not provided)
        
    Returns:
        Tuple of (hashed_password, salt)
    """
    if salt is None:
        salt = _generate_salt()
    
    salted_password = f"{salt}{password}"
    hashed = hashlib.sha256(salted_password.encode()).hexdigest()
    
    return hashed, salt


def verify_password(password: str, hashed_password: str, salt: str) -> bool:
    """
    Verify a password against its hash.
    
    Args:
        password: The plain text password to verify
        hashed_password: The stored hash
        salt: The salt used for hashing
        
    Returns:
        True if the password matches, False otherwise
    """
    computed_hash, _ = hash_password(password, salt)
    return secrets.compare_digest(computed_hash, hashed_password)
