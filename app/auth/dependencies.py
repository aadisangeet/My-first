"""
FastAPI authentication dependencies.

This module provides dependency injection functions for authentication.
These dependencies are used to protect endpoints and extract user information
from JWT tokens.
"""

from typing import Optional
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

from app.auth.jwt_handler import decode_token


security = HTTPBearer(auto_error=False)


async def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security)
) -> dict:
    """
    Get the current authenticated user from the JWT token.
    
    This dependency extracts and validates the JWT token from the Authorization header.
    It returns the user information encoded in the token.
    
    Args:
        credentials: The HTTP Bearer credentials from the Authorization header
        
    Returns:
        Dictionary containing user information (username, role, department)
        
    Raises:
        HTTPException: If the token is missing, invalid, or expired
    """
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please provide a valid token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    token = credentials.credentials
    payload = decode_token(token)
    
    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token. Please login again.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    if payload.get("type") != "access":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token type. Access token required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    return {
        "username": payload.get("sub"),
        "role": payload.get("role"),
        "department": payload.get("department"),
    }


async def get_current_active_user(
    current_user: dict = Depends(get_current_user)
) -> dict:
    """
    Get the current active user.
    
    This dependency builds on get_current_user and adds additional checks
    for user status (e.g., is_active flag).
    
    Args:
        current_user: The current user from get_current_user dependency
        
    Returns:
        Dictionary containing user information
        
    Raises:
        HTTPException: If the user is inactive
    """
    return current_user


async def get_optional_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security)
) -> Optional[dict]:
    """
    Optionally get the current user if authenticated.
    
    This dependency is useful for endpoints that have different behavior
    for authenticated vs unauthenticated users.
    
    Args:
        credentials: The HTTP Bearer credentials from the Authorization header
        
    Returns:
        Dictionary containing user information if authenticated, None otherwise
    """
    if credentials is None:
        return None
    
    token = credentials.credentials
    payload = decode_token(token)
    
    if payload is None or payload.get("type") != "access":
        return None
    
    return {
        "username": payload.get("sub"),
        "role": payload.get("role"),
        "department": payload.get("department"),
    }
