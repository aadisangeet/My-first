"""
Authentication Providers.

This module defines the authentication provider interface and implementations.
The provider pattern allows easy swapping of authentication mechanisms:
- LocalAuthProvider: Username/password with in-memory storage (current)
- OIDCAuthProvider: OpenID Connect integration (placeholder)
- SAMLAuthProvider: SAML 2.0 integration (placeholder)

To replace authentication with enterprise SSO:
1. Implement the AuthProvider interface
2. Configure the provider in settings
3. Update the auth router to use the new provider
"""

from abc import ABC, abstractmethod
from typing import Optional, Dict, Any
from datetime import datetime

from app.auth.password import hash_password, verify_password
from app.rbac.roles import Role


class AuthProvider(ABC):
    """
    Abstract base class for authentication providers.
    
    Implement this interface to add new authentication mechanisms.
    All providers must implement authenticate() and get_user_info().
    """
    
    @abstractmethod
    async def authenticate(self, credentials: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Authenticate a user with the given credentials.
        
        Args:
            credentials: Dictionary containing authentication credentials
                        (e.g., username/password, token, etc.)
        
        Returns:
            User information dictionary if authentication succeeds, None otherwise
        """
        pass
    
    @abstractmethod
    async def get_user_info(self, user_id: str) -> Optional[Dict[str, Any]]:
        """
        Get user information by user ID.
        
        Args:
            user_id: The unique identifier for the user
            
        Returns:
            User information dictionary if found, None otherwise
        """
        pass
    
    @abstractmethod
    async def create_user(self, user_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Create a new user.
        
        Args:
            user_data: Dictionary containing user information
            
        Returns:
            Created user information if successful, None otherwise
        """
        pass


class LocalAuthProvider(AuthProvider):
    """
    Local authentication provider using in-memory storage.
    
    This provider is suitable for development and testing.
    For production, replace with a database-backed provider or SSO.
    
    Default users are created for testing purposes.
    In production, remove default users and use proper user management.
    """
    
    def __init__(self):
        """Initialize the local auth provider with default users."""
        self._users: Dict[str, Dict[str, Any]] = {}
        self._initialize_default_users()
    
    def _initialize_default_users(self):
        """
        Initialize default users for testing.
        
        WARNING: Remove or change these users in production!
        """
        default_users = [
            {
                "username": "admin",
                "password": "admin123!",
                "role": Role.ADMIN.value,
                "department": "engineering",
            },
            {
                "username": "developer",
                "password": "dev12345!",
                "role": Role.DEVELOPER.value,
                "department": "engineering",
            },
            {
                "username": "viewer",
                "password": "view1234!",
                "role": Role.VIEWER.value,
                "department": "general",
            },
            {
                "username": "tony",
                "password": "password123",
                "role": Role.DEVELOPER.value,
                "department": "engineering",
            },
            {
                "username": "bruce",
                "password": "securepass",
                "role": Role.DEVELOPER.value,
                "department": "marketing",
            },
            {
                "username": "sam",
                "password": "financepass",
                "role": Role.VIEWER.value,
                "department": "finance",
            },
        ]
        
        for user in default_users:
            hashed, salt = hash_password(user["password"])
            self._users[user["username"].lower()] = {
                "username": user["username"],
                "password_hash": hashed,
                "password_salt": salt,
                "role": user["role"],
                "department": user["department"],
                "is_active": True,
                "created_at": datetime.utcnow().isoformat(),
            }
    
    async def authenticate(self, credentials: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Authenticate a user with username and password.
        
        Args:
            credentials: Dictionary with 'username' and 'password' keys
            
        Returns:
            User information if authentication succeeds, None otherwise
        """
        username = credentials.get("username", "").lower()
        password = credentials.get("password", "")
        
        user = self._users.get(username)
        if not user:
            return None
        
        if not user.get("is_active", False):
            return None
        
        if not verify_password(password, user["password_hash"], user["password_salt"]):
            return None
        
        return {
            "username": user["username"],
            "role": user["role"],
            "department": user["department"],
            "is_active": user["is_active"],
        }
    
    async def get_user_info(self, user_id: str) -> Optional[Dict[str, Any]]:
        """
        Get user information by username.
        
        Args:
            user_id: The username
            
        Returns:
            User information if found, None otherwise
        """
        user = self._users.get(user_id.lower())
        if not user:
            return None
        
        return {
            "username": user["username"],
            "role": user["role"],
            "department": user["department"],
            "is_active": user["is_active"],
        }
    
    async def create_user(self, user_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Create a new user.
        
        Args:
            user_data: Dictionary with username, password, role, and department
            
        Returns:
            Created user information if successful, None otherwise
        """
        username = user_data.get("username", "").lower()
        
        if username in self._users:
            return None
        
        hashed, salt = hash_password(user_data["password"])
        
        self._users[username] = {
            "username": user_data["username"],
            "password_hash": hashed,
            "password_salt": salt,
            "role": user_data.get("role", Role.VIEWER.value),
            "department": user_data.get("department", "general"),
            "is_active": True,
            "created_at": datetime.utcnow().isoformat(),
        }
        
        return {
            "username": user_data["username"],
            "role": user_data.get("role", Role.VIEWER.value),
            "department": user_data.get("department", "general"),
            "is_active": True,
        }
    
    def list_users(self) -> list:
        """
        List all users (admin function).
        
        Returns:
            List of user information dictionaries
        """
        return [
            {
                "username": user["username"],
                "role": user["role"],
                "department": user["department"],
                "is_active": user["is_active"],
            }
            for user in self._users.values()
        ]


class OIDCAuthProvider(AuthProvider):
    """
    OpenID Connect authentication provider (placeholder).
    
    To implement OIDC authentication:
    1. Configure OIDC settings in config.py
    2. Implement the authenticate method to:
       - Redirect to OIDC provider for authentication
       - Handle the callback with authorization code
       - Exchange code for tokens
       - Validate ID token and extract user info
    3. Map OIDC claims to application roles
    
    Required OIDC configuration:
    - OIDC_ISSUER_URL: The OIDC provider's issuer URL
    - OIDC_CLIENT_ID: Your application's client ID
    - OIDC_CLIENT_SECRET: Your application's client secret
    - OIDC_REDIRECT_URI: Callback URL for your application
    """
    
    def __init__(self):
        """Initialize OIDC provider with configuration."""
        from app.core.config import get_settings
        settings = get_settings()
        
        self.issuer_url = settings.oidc_issuer_url
        self.client_id = settings.oidc_client_id
        self.client_secret = settings.oidc_client_secret
        self.redirect_uri = settings.oidc_redirect_uri
    
    async def authenticate(self, credentials: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Authenticate using OIDC.
        
        This is a placeholder implementation. In production:
        1. Validate the ID token from the OIDC provider
        2. Extract user claims (sub, email, groups, etc.)
        3. Map claims to application user model
        """
        raise NotImplementedError(
            "OIDC authentication not implemented. "
            "See OIDCAuthProvider docstring for implementation guide."
        )
    
    async def get_user_info(self, user_id: str) -> Optional[Dict[str, Any]]:
        """Get user info from OIDC provider's userinfo endpoint."""
        raise NotImplementedError("OIDC get_user_info not implemented.")
    
    async def create_user(self, user_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        User creation is typically handled by the OIDC provider.
        This method can be used for local user record creation after OIDC auth.
        """
        raise NotImplementedError("OIDC user creation not implemented.")


class SAMLAuthProvider(AuthProvider):
    """
    SAML 2.0 authentication provider (placeholder).
    
    To implement SAML authentication:
    1. Configure SAML settings in config.py
    2. Set up SP metadata and exchange with IdP
    3. Implement the authenticate method to:
       - Generate SAML AuthnRequest
       - Handle SAML Response from IdP
       - Validate assertions and signatures
       - Extract user attributes
    4. Map SAML attributes to application roles
    
    Required SAML configuration:
    - SAML_IDP_METADATA_URL: IdP metadata URL
    - SAML_SP_ENTITY_ID: Your SP entity ID
    - SAML_SP_CERTIFICATE: SP certificate for signing
    - SAML_SP_PRIVATE_KEY: SP private key
    """
    
    async def authenticate(self, credentials: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Authenticate using SAML.
        
        This is a placeholder implementation.
        """
        raise NotImplementedError(
            "SAML authentication not implemented. "
            "See SAMLAuthProvider docstring for implementation guide."
        )
    
    async def get_user_info(self, user_id: str) -> Optional[Dict[str, Any]]:
        """Get user info from SAML attributes."""
        raise NotImplementedError("SAML get_user_info not implemented.")
    
    async def create_user(self, user_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """User creation is typically handled by the SAML IdP."""
        raise NotImplementedError("SAML user creation not implemented.")


auth_provider = LocalAuthProvider()


def get_auth_provider() -> AuthProvider:
    """
    Get the configured authentication provider.
    
    This function returns the appropriate auth provider based on configuration.
    To switch providers, update this function or use dependency injection.
    """
    from app.core.config import get_settings
    settings = get_settings()
    
    if settings.oidc_enabled:
        return OIDCAuthProvider()
    elif settings.saml_enabled:
        return SAMLAuthProvider()
    else:
        return auth_provider
