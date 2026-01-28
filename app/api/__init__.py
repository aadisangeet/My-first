"""
API module containing all route definitions.

This module organizes API endpoints into logical groups:
- auth: Authentication endpoints (login, refresh, logout)
- chat: Chat endpoints (send message, get history)
- admin: Admin endpoints (user management, configuration, logs)
"""

from app.api.routes import auth_router, chat_router, admin_router

__all__ = [
    "auth_router",
    "chat_router",
    "admin_router",
]
