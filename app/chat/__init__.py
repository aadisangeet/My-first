"""
Chat module for the internal chatbot.

This module provides:
- System prompt management
- Role-based chat behavior
- Chat service for processing messages
"""

from app.chat.prompts import (
    get_system_prompt,
    get_role_specific_prompt,
    SystemPromptManager,
)
from app.chat.service import ChatService

__all__ = [
    "get_system_prompt",
    "get_role_specific_prompt",
    "SystemPromptManager",
    "ChatService",
]
