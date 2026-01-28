"""Authentication-related Pydantic schemas."""

from typing import Optional
from pydantic import BaseModel, Field, field_validator
import re


class LoginRequest(BaseModel):
    """Request schema for user login."""
    
    username: str = Field(
        ...,
        min_length=3,
        max_length=50,
        description="Username for authentication"
    )
    password: str = Field(
        ...,
        min_length=8,
        max_length=128,
        description="User password"
    )
    
    @field_validator("username")
    @classmethod
    def validate_username(cls, v: str) -> str:
        """Validate username contains only allowed characters."""
        if not re.match(r"^[a-zA-Z0-9_.-]+$", v):
            raise ValueError("Username can only contain letters, numbers, underscores, dots, and hyphens")
        return v


class TokenResponse(BaseModel):
    """Response schema for authentication tokens."""
    
    access_token: str = Field(..., description="JWT access token")
    refresh_token: str = Field(..., description="JWT refresh token")
    token_type: str = Field(default="bearer", description="Token type")
    expires_in: int = Field(..., description="Access token expiration time in seconds")


class TokenRefreshRequest(BaseModel):
    """Request schema for token refresh."""
    
    refresh_token: str = Field(..., description="JWT refresh token")


class UserResponse(BaseModel):
    """Response schema for user information."""
    
    username: str = Field(..., description="Username")
    role: str = Field(..., description="User role (ADMIN, DEVELOPER, VIEWER)")
    department: Optional[str] = Field(None, description="User department")
    is_active: bool = Field(default=True, description="Whether user is active")


class UserCreate(BaseModel):
    """Schema for creating a new user (admin only)."""
    
    username: str = Field(
        ...,
        min_length=3,
        max_length=50,
        description="Username for the new user"
    )
    password: str = Field(
        ...,
        min_length=8,
        max_length=128,
        description="Password for the new user"
    )
    role: str = Field(
        ...,
        description="User role (ADMIN, DEVELOPER, VIEWER)"
    )
    department: Optional[str] = Field(
        None,
        description="User department (engineering, finance, hr, marketing, general)"
    )
    
    @field_validator("username")
    @classmethod
    def validate_username(cls, v: str) -> str:
        """Validate username contains only allowed characters."""
        if not re.match(r"^[a-zA-Z0-9_.-]+$", v):
            raise ValueError("Username can only contain letters, numbers, underscores, dots, and hyphens")
        return v
    
    @field_validator("role")
    @classmethod
    def validate_role(cls, v: str) -> str:
        """Validate role is one of the allowed values."""
        allowed_roles = {"ADMIN", "DEVELOPER", "VIEWER"}
        if v.upper() not in allowed_roles:
            raise ValueError(f"Role must be one of: {', '.join(allowed_roles)}")
        return v.upper()
