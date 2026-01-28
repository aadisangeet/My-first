"""Admin-related Pydantic schemas."""

from typing import Optional, List
from pydantic import BaseModel, Field, field_validator


class SystemPromptConfig(BaseModel):
    """Schema for system prompt configuration (admin only)."""
    
    base_prompt: str = Field(
        ...,
        min_length=10,
        max_length=5000,
        description="Base system prompt for the chatbot"
    )
    role_specific_prompts: Optional[dict] = Field(
        default=None,
        description="Role-specific prompt additions"
    )
    department_context_enabled: bool = Field(
        default=True,
        description="Whether to include department-specific context"
    )
    
    @field_validator("base_prompt")
    @classmethod
    def validate_base_prompt(cls, v: str) -> str:
        """Validate base prompt is not empty."""
        if not v.strip():
            raise ValueError("Base prompt cannot be empty")
        return v.strip()


class ModelConfig(BaseModel):
    """Schema for model configuration (admin only)."""
    
    model_name: str = Field(
        default="gpt-4",
        description="Name of the LLM model to use"
    )
    temperature: float = Field(
        default=0.7,
        ge=0.0,
        le=2.0,
        description="Model temperature for response generation"
    )
    max_tokens: int = Field(
        default=1000,
        ge=1,
        le=4096,
        description="Maximum tokens in response"
    )
    top_p: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Top-p sampling parameter"
    )
    
    @field_validator("model_name")
    @classmethod
    def validate_model_name(cls, v: str) -> str:
        """Validate model name is not empty."""
        if not v.strip():
            raise ValueError("Model name cannot be empty")
        return v.strip()


class LogEntry(BaseModel):
    """Schema for log entries (admin view)."""
    
    timestamp: str = Field(..., description="Log timestamp")
    level: str = Field(..., description="Log level")
    message: str = Field(..., description="Log message")
    user: Optional[str] = Field(None, description="Associated user")
    action: Optional[str] = Field(None, description="Action performed")


class LogsResponse(BaseModel):
    """Response schema for logs endpoint."""
    
    logs: List[LogEntry] = Field(default_factory=list, description="List of log entries")
    total_count: int = Field(..., description="Total number of logs")
    page: int = Field(default=1, description="Current page")
    page_size: int = Field(default=50, description="Page size")
