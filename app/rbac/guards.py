"""
RBAC Guards and Decorators.

This module provides dependency injection guards for FastAPI endpoints.
Guards are the enforcement mechanism for RBAC - they intercept requests
and verify the user has the required permissions before allowing access.

Usage:
------
    @app.get("/admin/logs")
    def get_logs(user: dict = Depends(require_permission(Permission.VIEW_LOGS))):
        return {"logs": [...]}

    @app.post("/chat")
    def chat(user: dict = Depends(require_role(Role.DEVELOPER))):
        return {"response": "..."}
"""

from typing import Callable, List

from fastapi import Depends, HTTPException, status

from app.rbac.roles import Role, Permission, ROLE_PERMISSIONS, role_from_string


class RBACGuard:
    """
    RBAC Guard class for permission and role checking.
    
    This class provides methods to verify user permissions and roles.
    It's designed to be used as a FastAPI dependency.
    """
    
    @staticmethod
    def check_permission(user_role: str, required_permission: Permission) -> bool:
        """
        Check if a user's role has the required permission.
        
        Args:
            user_role: The user's role as a string
            required_permission: The permission to check
            
        Returns:
            True if the user has the permission
        """
        try:
            role = role_from_string(user_role)
            role_permissions = ROLE_PERMISSIONS.get(role, set())
            return required_permission in role_permissions
        except ValueError:
            return False
    
    @staticmethod
    def check_role(user_role: str, required_role: Role) -> bool:
        """
        Check if a user has the required role.
        
        Args:
            user_role: The user's role as a string
            required_role: The required role
            
        Returns:
            True if the user has the role
        """
        try:
            role = role_from_string(user_role)
            return role == required_role
        except ValueError:
            return False
    
    @staticmethod
    def check_any_role(user_role: str, allowed_roles: List[Role]) -> bool:
        """
        Check if a user has any of the allowed roles.
        
        Args:
            user_role: The user's role as a string
            allowed_roles: List of allowed roles
            
        Returns:
            True if the user has any of the allowed roles
        """
        try:
            role = role_from_string(user_role)
            return role in allowed_roles
        except ValueError:
            return False


def require_permission(permission: Permission) -> Callable:
    """
    Create a dependency that requires a specific permission.
    
    This is the primary way to protect endpoints with permission-based access control.
    
    Args:
        permission: The required permission
        
    Returns:
        A FastAPI dependency function
        
    Example:
        @app.get("/admin/logs")
        def get_logs(user: dict = Depends(require_permission(Permission.VIEW_LOGS))):
            return {"logs": [...]}
    """
    from app.auth.dependencies import get_current_user
    
    async def permission_checker(user: dict = Depends(get_current_user)) -> dict:
        if not RBACGuard.check_permission(user["role"], permission):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Permission denied. Required permission: {permission.value}"
            )
        return user
    
    return permission_checker


def require_role(role: Role) -> Callable:
    """
    Create a dependency that requires a specific role.
    
    Args:
        role: The required role
        
    Returns:
        A FastAPI dependency function
        
    Example:
        @app.post("/admin/users")
        def create_user(user: dict = Depends(require_role(Role.ADMIN))):
            return {"status": "created"}
    """
    from app.auth.dependencies import get_current_user
    
    async def role_checker(user: dict = Depends(get_current_user)) -> dict:
        if not RBACGuard.check_role(user["role"], role):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Access denied. Required role: {role.value}"
            )
        return user
    
    return role_checker


def require_any_role(roles: List[Role]) -> Callable:
    """
    Create a dependency that requires any of the specified roles.
    
    Args:
        roles: List of allowed roles
        
    Returns:
        A FastAPI dependency function
        
    Example:
        @app.get("/settings")
        def get_settings(user: dict = Depends(require_any_role([Role.ADMIN, Role.DEVELOPER]))):
            return {"settings": {...}}
    """
    from app.auth.dependencies import get_current_user
    
    async def roles_checker(user: dict = Depends(get_current_user)) -> dict:
        if not RBACGuard.check_any_role(user["role"], roles):
            role_names = ", ".join(r.value for r in roles)
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Access denied. Required one of roles: {role_names}"
            )
        return user
    
    return roles_checker
