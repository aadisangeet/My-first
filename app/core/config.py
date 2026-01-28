"""
Application configuration module.

This module centralizes all configuration settings and environment variables.
For production, replace these with proper secret management (e.g., AWS Secrets Manager,
HashiCorp Vault, Azure Key Vault).
"""

import os
from typing import Optional
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables.
    
    For enterprise deployment, these should be loaded from:
    - Environment variables (current implementation)
    - Secret manager (AWS Secrets Manager, HashiCorp Vault, etc.)
    - Configuration service (Consul, etcd, etc.)
    """
    
    app_name: str = "Internal Chatbot Starter"
    app_version: str = "1.0.0"
    debug: bool = False
    
    jwt_secret_key: str = os.getenv("JWT_SECRET_KEY", "CHANGE_ME_IN_PRODUCTION_USE_STRONG_SECRET")
    jwt_algorithm: str = "HS256"
    jwt_access_token_expire_minutes: int = 30
    jwt_refresh_token_expire_days: int = 7
    
    oidc_enabled: bool = False
    oidc_issuer_url: Optional[str] = None
    oidc_client_id: Optional[str] = None
    oidc_client_secret: Optional[str] = None
    oidc_redirect_uri: Optional[str] = None
    
    saml_enabled: bool = False
    saml_idp_metadata_url: Optional[str] = None
    saml_sp_entity_id: Optional[str] = None
    
    rate_limit_requests_per_minute: int = 60
    
    log_level: str = "INFO"
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


settings = Settings()


def get_settings() -> Settings:
    """Get application settings instance."""
    return settings
