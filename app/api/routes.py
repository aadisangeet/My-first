"""
API route definitions.

This module defines all API endpoints organized by functionality:
- Authentication routes (/auth/*)
- Chat routes (/chat/*)
- Admin routes (/admin/*)

All routes use dependency injection for authentication and authorization.
RBAC is enforced through guards defined in the rbac module.
"""

from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, status

from app.auth.jwt_handler import create_access_token, create_refresh_token, decode_token
from app.auth.providers import get_auth_provider, auth_provider
from app.auth.dependencies import get_current_user
from app.rbac import (
    Role,
    Permission,
    require_permission,
)
from app.rbac.roles import ROLE_PERMISSIONS
from app.chat.service import get_chat_service
from app.chat.prompts import prompt_manager
from app.schemas.auth import (
    LoginRequest,
    TokenResponse,
    TokenRefreshRequest,
    UserResponse,
    UserCreate,
)
from app.schemas.chat import ChatRequest, ChatResponse
from app.schemas.admin import SystemPromptConfig, ModelConfig, LogsResponse, LogEntry
from app.core.config import get_settings


auth_router = APIRouter(prefix="/auth", tags=["Authentication"])
chat_router = APIRouter(prefix="/chat", tags=["Chat"])
admin_router = APIRouter(prefix="/admin", tags=["Administration"])


@auth_router.post("/login", response_model=TokenResponse)
async def login(request: LoginRequest):
    """
    Authenticate user and return JWT tokens.
    
    This endpoint accepts username/password credentials and returns
    access and refresh tokens for subsequent API calls.
    """
    provider = get_auth_provider()
    
    user = await provider.authenticate({
        "username": request.username,
        "password": request.password,
    })
    
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    settings = get_settings()
    
    token_data = {
        "sub": user["username"],
        "role": user["role"],
        "department": user.get("department"),
    }
    
    access_token = create_access_token(token_data)
    refresh_token = create_refresh_token(token_data)
    
    return TokenResponse(
        access_token=access_token,
        refresh_token=refresh_token,
        token_type="bearer",
        expires_in=settings.jwt_access_token_expire_minutes * 60,
    )


@auth_router.post("/refresh", response_model=TokenResponse)
async def refresh_token(request: TokenRefreshRequest):
    """
    Refresh access token using a valid refresh token.
    
    This endpoint allows clients to obtain a new access token without
    re-authenticating with username/password.
    """
    payload = decode_token(request.refresh_token)
    
    if not payload or payload.get("type") != "refresh":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired refresh token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    settings = get_settings()
    
    token_data = {
        "sub": payload.get("sub"),
        "role": payload.get("role"),
        "department": payload.get("department"),
    }
    
    access_token = create_access_token(token_data)
    refresh_token = create_refresh_token(token_data)
    
    return TokenResponse(
        access_token=access_token,
        refresh_token=refresh_token,
        token_type="bearer",
        expires_in=settings.jwt_access_token_expire_minutes * 60,
    )


@auth_router.get("/me", response_model=UserResponse)
async def get_current_user_info(user: dict = Depends(get_current_user)):
    """
    Get current authenticated user information.
    
    Returns the user's profile including role and department.
    """
    return UserResponse(
        username=user["username"],
        role=user["role"],
        department=user.get("department"),
        is_active=True,
    )


@auth_router.get("/permissions")
async def get_user_permissions(user: dict = Depends(get_current_user)):
    """
    Get permissions for the current user's role.
    
    Returns a list of permissions granted to the user based on their role.
    """
    try:
        role = Role(user["role"])
        permissions = ROLE_PERMISSIONS.get(role, set())
        return {
            "role": role.value,
            "permissions": [p.value for p in permissions],
        }
    except ValueError:
        return {
            "role": user["role"],
            "permissions": [],
        }


@chat_router.post("/", response_model=ChatResponse)
async def send_message(
    request: ChatRequest,
    user: dict = Depends(require_permission(Permission.CHAT_WRITE))
):
    """
    Send a message to the chatbot.
    
    Requires CHAT_WRITE permission (ADMIN, DEVELOPER roles).
    VIEWER role cannot send messages.
    """
    chat_service = get_chat_service()
    
    result = await chat_service.process_message(
        message=request.message,
        user=user,
        conversation_id=request.conversation_id,
    )
    
    return ChatResponse(
        response=result["response"],
        conversation_id=result["conversation_id"],
        timestamp=result["timestamp"],
        metadata=result.get("metadata"),
    )


@chat_router.get("/history/{conversation_id}")
async def get_chat_history(
    conversation_id: str,
    user: dict = Depends(require_permission(Permission.CHAT_READ))
):
    """
    Get chat history for a conversation.
    
    Requires CHAT_READ permission (all roles).
    """
    chat_service = get_chat_service()
    
    conversation = chat_service.get_conversation(conversation_id)
    
    if not conversation:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )
    
    messages = [
        msg for msg in conversation
        if msg["role"] != "system"
    ]
    
    return {
        "conversation_id": conversation_id,
        "messages": messages,
        "message_count": len(messages),
    }


@chat_router.delete("/history/{conversation_id}")
async def clear_chat_history(
    conversation_id: str,
    user: dict = Depends(require_permission(Permission.CHAT_WRITE))
):
    """
    Clear chat history for a conversation.
    
    Requires CHAT_WRITE permission.
    """
    chat_service = get_chat_service()
    
    if chat_service.clear_conversation(conversation_id):
        return {"message": "Conversation cleared successfully"}
    else:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found",
        )


@admin_router.get("/users")
async def list_users(user: dict = Depends(require_permission(Permission.MANAGE_USERS))):
    """
    List all users.
    
    Requires MANAGE_USERS permission (ADMIN only).
    """
    users = auth_provider.list_users()
    return {"users": users, "total": len(users)}


@admin_router.post("/users", response_model=UserResponse)
async def create_user(
    request: UserCreate,
    user: dict = Depends(require_permission(Permission.MANAGE_USERS))
):
    """
    Create a new user.
    
    Requires MANAGE_USERS permission (ADMIN only).
    """
    provider = get_auth_provider()
    
    new_user = await provider.create_user({
        "username": request.username,
        "password": request.password,
        "role": request.role,
        "department": request.department,
    })
    
    if not new_user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="User already exists or could not be created",
        )
    
    return UserResponse(
        username=new_user["username"],
        role=new_user["role"],
        department=new_user.get("department"),
        is_active=new_user.get("is_active", True),
    )


@admin_router.get("/config/prompt")
async def get_prompt_config(
    user: dict = Depends(require_permission(Permission.CONFIG_PROMPT))
):
    """
    Get current system prompt configuration.
    
    Requires CONFIG_PROMPT permission (ADMIN only).
    """
    return prompt_manager.get_config()


@admin_router.put("/config/prompt")
async def update_prompt_config(
    config: SystemPromptConfig,
    user: dict = Depends(require_permission(Permission.CONFIG_PROMPT))
):
    """
    Update system prompt configuration.
    
    Requires CONFIG_PROMPT permission (ADMIN only).
    """
    prompt_manager.update_base_prompt(config.base_prompt)
    
    if config.role_specific_prompts:
        for role_str, prompt in config.role_specific_prompts.items():
            try:
                role = Role(role_str.upper())
                prompt_manager.update_role_prompt(role, prompt)
            except ValueError:
                pass
    
    prompt_manager.set_department_context_enabled(config.department_context_enabled)
    
    return {"message": "Prompt configuration updated successfully"}


@admin_router.get("/config/model")
async def get_model_config(
    user: dict = Depends(require_permission(Permission.CONFIG_MODEL))
):
    """
    Get current model configuration.
    
    Requires CONFIG_MODEL permission (ADMIN only).
    """
    chat_service = get_chat_service()
    return chat_service.get_model_config()


@admin_router.put("/config/model")
async def update_model_config(
    config: ModelConfig,
    user: dict = Depends(require_permission(Permission.CONFIG_MODEL))
):
    """
    Update model configuration.
    
    Requires CONFIG_MODEL permission (ADMIN only).
    """
    chat_service = get_chat_service()
    chat_service.update_model_config(config.model_dump())
    
    return {"message": "Model configuration updated successfully"}


@admin_router.get("/logs", response_model=LogsResponse)
async def get_logs(
    page: int = 1,
    page_size: int = 50,
    user: dict = Depends(require_permission(Permission.VIEW_LOGS))
):
    """
    Get system logs.
    
    Requires VIEW_LOGS permission (ADMIN only).
    
    Note: This is a placeholder implementation. In production,
    integrate with your logging infrastructure (ELK, CloudWatch, etc.).
    """
    sample_logs = [
        LogEntry(
            timestamp=datetime.utcnow().isoformat(),
            level="INFO",
            message="System started successfully",
            user=None,
            action="startup",
        ),
        LogEntry(
            timestamp=datetime.utcnow().isoformat(),
            level="INFO",
            message=f"Admin {user['username']} accessed logs",
            user=user["username"],
            action="view_logs",
        ),
    ]
    
    return LogsResponse(
        logs=sample_logs,
        total_count=len(sample_logs),
        page=page,
        page_size=page_size,
    )


@admin_router.get("/settings")
async def get_settings_info(
    user: dict = Depends(require_permission(Permission.VIEW_SETTINGS))
):
    """
    Get application settings (non-sensitive).
    
    Requires VIEW_SETTINGS permission.
    """
    settings = get_settings()
    return {
        "app_name": settings.app_name,
        "app_version": settings.app_version,
        "oidc_enabled": settings.oidc_enabled,
        "saml_enabled": settings.saml_enabled,
        "rate_limit_requests_per_minute": settings.rate_limit_requests_per_minute,
    }
