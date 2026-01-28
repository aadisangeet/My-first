"""
Role-Based Access Control (RBAC) module.

This module provides centralized role and permission management for the application.
All authorization logic is contained here to ensure consistent enforcement and
easy maintenance.
"""

from app.rbac.roles import Role, Permission, ROLE_PERMISSIONS
from app.rbac.guards import (
    require_permission,
    require_role,
    require_any_role,
    RBACGuard,
)

__all__ = [
    "Role",
    "Permission",
    "ROLE_PERMISSIONS",
    "require_permission",
    "require_role",
    "require_any_role",
    "RBACGuard",
]
