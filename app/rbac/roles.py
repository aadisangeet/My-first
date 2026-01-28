"""
Centralized role and permission definitions.

This module defines all roles and their associated permissions in a single location.
This design ensures:
1. Single source of truth for authorization rules
2. Easy auditing of permissions
3. Simple updates when roles/permissions change
4. Clear documentation of access control model

RBAC Model:
-----------
Roles:
  - ADMIN: Full system access, can configure prompts, models, view logs, manage users
  - DEVELOPER: Full chat access, can read most resources
  - VIEWER: Read-only access, limited chat interaction

Permissions:
  - CHAT_READ: Can view chat history
  - CHAT_WRITE: Can send messages to chatbot
  - CONFIG_PROMPT: Can modify system prompts
  - CONFIG_MODEL: Can modify model settings
  - VIEW_LOGS: Can access system logs
  - MANAGE_USERS: Can create/modify/delete users
"""

from enum import Enum
from typing import Set, Dict


class Permission(str, Enum):
    """
    Enumeration of all permissions in the system.
    
    Permissions are granular access rights that can be assigned to roles.
    Using an enum ensures type safety and prevents typos in permission checks.
    """
    
    CHAT_READ = "chat:read"
    CHAT_WRITE = "chat:write"
    CONFIG_PROMPT = "config:prompt"
    CONFIG_MODEL = "config:model"
    VIEW_LOGS = "admin:logs"
    MANAGE_USERS = "admin:users"
    VIEW_SETTINGS = "settings:view"
    MODIFY_SETTINGS = "settings:modify"


class Role(str, Enum):
    """
    Enumeration of all roles in the system.
    
    Roles are collections of permissions assigned to users.
    The hierarchy is: ADMIN > DEVELOPER > VIEWER
    """
    
    ADMIN = "ADMIN"
    DEVELOPER = "DEVELOPER"
    VIEWER = "VIEWER"


ROLE_PERMISSIONS: Dict[Role, Set[Permission]] = {
    Role.ADMIN: {
        Permission.CHAT_READ,
        Permission.CHAT_WRITE,
        Permission.CONFIG_PROMPT,
        Permission.CONFIG_MODEL,
        Permission.VIEW_LOGS,
        Permission.MANAGE_USERS,
        Permission.VIEW_SETTINGS,
        Permission.MODIFY_SETTINGS,
    },
    Role.DEVELOPER: {
        Permission.CHAT_READ,
        Permission.CHAT_WRITE,
        Permission.VIEW_SETTINGS,
    },
    Role.VIEWER: {
        Permission.CHAT_READ,
        Permission.VIEW_SETTINGS,
    },
}


def get_permissions_for_role(role: Role) -> Set[Permission]:
    """
    Get all permissions associated with a role.
    
    Args:
        role: The role to get permissions for
        
    Returns:
        Set of permissions for the role
    """
    return ROLE_PERMISSIONS.get(role, set())


def has_permission(role: Role, permission: Permission) -> bool:
    """
    Check if a role has a specific permission.
    
    Args:
        role: The role to check
        permission: The permission to verify
        
    Returns:
        True if the role has the permission, False otherwise
    """
    role_perms = get_permissions_for_role(role)
    return permission in role_perms


def role_from_string(role_str: str) -> Role:
    """
    Convert a string to a Role enum.
    
    Args:
        role_str: String representation of the role
        
    Returns:
        Role enum value
        
    Raises:
        ValueError: If the string doesn't match any role
    """
    try:
        return Role(role_str.upper())
    except ValueError:
        raise ValueError(f"Invalid role: {role_str}. Must be one of: {', '.join(r.value for r in Role)}")
