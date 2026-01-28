"""
Internal Chatbot Starter - Main Application

This is the entry point for the FastAPI application. It configures:
- CORS middleware for cross-origin requests
- API routers for authentication, chat, and admin functionality
- Health check endpoint
- Error handling

Architecture Overview:
---------------------
The application follows clean architecture principles with clear separation:
- /auth: Authentication module (JWT, providers, SSO placeholders)
- /rbac: Role-Based Access Control (roles, permissions, guards)
- /chat: Chat functionality (prompts, service)
- /api: API route definitions
- /schemas: Pydantic models for request/response validation
- /core: Configuration and shared utilities

For enterprise deployment, see README.md for:
- SSO/OIDC integration guide
- RBAC model documentation
- Security hardening recommendations
"""

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError

from app.api import auth_router, chat_router, admin_router
from app.core.config import get_settings


settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Internal Enterprise Chatbot with Role-Based Access Control. "
        "This starter template provides authentication, RBAC, and chat functionality "
        "suitable for internal developer portals and enterprise applications."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Handle validation errors with clear messages."""
    errors = []
    for error in exc.errors():
        field = ".".join(str(loc) for loc in error["loc"])
        errors.append({
            "field": field,
            "message": error["msg"],
            "type": error["type"],
        })
    
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "detail": "Validation error",
            "errors": errors,
        },
    )


@app.get("/", tags=["Health"])
async def root():
    """
    Root endpoint - API information.
    
    Returns basic API information and available endpoints.
    """
    return {
        "name": settings.app_name,
        "version": settings.app_version,
        "status": "running",
        "docs": "/docs",
        "endpoints": {
            "auth": "/auth",
            "chat": "/chat",
            "admin": "/admin",
        },
    }


@app.get("/health", tags=["Health"])
async def health_check():
    """
    Health check endpoint.
    
    Use this endpoint for load balancer health checks and monitoring.
    """
    return {
        "status": "healthy",
        "version": settings.app_version,
    }


app.include_router(auth_router)
app.include_router(chat_router)
app.include_router(admin_router)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
