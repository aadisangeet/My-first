"""Chat-related Pydantic schemas."""

from typing import Optional
from datetime import datetime
from pydantic import BaseModel, Field, field_validator
import re


class ChatMessage(BaseModel):
    """Schema for a single chat message."""
    
    role: str = Field(..., description="Message role (user, assistant, system)")
    content: str = Field(..., description="Message content")
    timestamp: Optional[datetime] = Field(default=None, description="Message timestamp")
    
    @field_validator("role")
    @classmethod
    def validate_role(cls, v: str) -> str:
        """Validate message role."""
        allowed_roles = {"user", "assistant", "system"}
        if v.lower() not in allowed_roles:
            raise ValueError(f"Role must be one of: {', '.join(allowed_roles)}")
        return v.lower()
    
    @field_validator("content")
    @classmethod
    def sanitize_content(cls, v: str) -> str:
        """Basic input sanitization for message content."""
        if len(v) > 10000:
            raise ValueError("Message content exceeds maximum length of 10000 characters")
        dangerous_patterns = [
            r"<script[^>]*>.*?</script>",
            r"javascript:",
            r"on\w+\s*=",
        ]
        sanitized = v
        for pattern in dangerous_patterns:
            sanitized = re.sub(pattern, "", sanitized, flags=re.IGNORECASE | re.DOTALL)
        return sanitized.strip()


class ChatRequest(BaseModel):
    """Request schema for chat endpoint."""
    
    message: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="User message to the chatbot"
    )
    conversation_id: Optional[str] = Field(
        None,
        description="Optional conversation ID for context continuity"
    )
    
    @field_validator("message")
    @classmethod
    def sanitize_message(cls, v: str) -> str:
        """Sanitize user message input."""
        if not v.strip():
            raise ValueError("Message cannot be empty or whitespace only")
        dangerous_patterns = [
            r"<script[^>]*>.*?</script>",
            r"javascript:",
            r"on\w+\s*=",
        ]
        sanitized = v
        for pattern in dangerous_patterns:
            sanitized = re.sub(pattern, "", sanitized, flags=re.IGNORECASE | re.DOTALL)
        return sanitized.strip()


class ChatResponse(BaseModel):
    """Response schema for chat endpoint."""
    
    response: str = Field(..., description="Chatbot response")
    conversation_id: str = Field(..., description="Conversation ID for context continuity")
    timestamp: datetime = Field(default_factory=datetime.utcnow, description="Response timestamp")
    metadata: Optional[dict] = Field(default=None, description="Additional response metadata")
