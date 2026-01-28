# Internal Chatbot Starter

A production-ready Internal Chatbot template with Role-Based Access Control (RBAC) for enterprise applications and internal developer portals.

## Overview

This starter template provides a secure, extensible foundation for building internal chatbots with proper authentication, authorization, and clean architecture. It's designed to be easily integrated into existing enterprise infrastructure and can be extended with your preferred LLM backend.

## Features

- **JWT-based Authentication** with refresh token support
- **Role-Based Access Control (RBAC)** with three roles: ADMIN, DEVELOPER, VIEWER
- **Centralized Permission Management** with guard-based enforcement
- **Internal-focused System Prompts** that prevent external/public advice
- **Clean Architecture** with clear separation of concerns
- **SSO/OIDC Ready** with placeholder implementations for enterprise SSO
- **Input Validation** and request sanitization
- **Extensible Design** for easy customization

## Architecture

```
app/
├── main.py              # Application entry point
├── api/                 # API route definitions
│   ├── __init__.py
│   └── routes.py        # Auth, Chat, Admin endpoints
├── auth/                # Authentication module
│   ├── __init__.py
│   ├── dependencies.py  # FastAPI dependencies
│   ├── jwt_handler.py   # JWT token management
│   ├── password.py      # Password hashing
│   └── providers.py     # Auth providers (Local, OIDC, SAML)
├── rbac/                # Role-Based Access Control
│   ├── __init__.py
│   ├── roles.py         # Role and permission definitions
│   └── guards.py        # Permission enforcement guards
├── chat/                # Chat functionality
│   ├── __init__.py
│   ├── prompts.py       # System prompt management
│   └── service.py       # Chat service
├── schemas/             # Pydantic models
│   ├── __init__.py
│   ├── auth.py          # Auth request/response models
│   ├── chat.py          # Chat request/response models
│   └── admin.py         # Admin request/response models
└── core/                # Core utilities
    ├── __init__.py
    └── config.py        # Application configuration
```

## RBAC Model

### Roles

| Role | Description |
|------|-------------|
| ADMIN | Full system access including user management, configuration, and logs |
| DEVELOPER | Full chat access and technical resource access |
| VIEWER | Read-only access with limited chat interaction |

### Permissions

| Permission | ADMIN | DEVELOPER | VIEWER |
|------------|-------|-----------|--------|
| chat:read | Yes | Yes | Yes |
| chat:write | Yes | Yes | No |
| config:prompt | Yes | No | No |
| config:model | Yes | No | No |
| admin:logs | Yes | No | No |
| admin:users | Yes | No | No |
| settings:view | Yes | Yes | Yes |
| settings:modify | Yes | No | No |

### Permission Enforcement

Permissions are enforced through FastAPI dependency injection guards:

```python
from app.rbac import require_permission, Permission

@app.post("/chat")
async def send_message(
    user: dict = Depends(require_permission(Permission.CHAT_WRITE))
):
    # Only users with CHAT_WRITE permission can access this endpoint
    pass
```

## Authentication Flow

### Login Flow

```
1. Client sends POST /auth/login with username/password
2. Server validates credentials against auth provider
3. Server returns access_token and refresh_token
4. Client includes access_token in Authorization header for subsequent requests
```

### Token Refresh Flow

```
1. Client sends POST /auth/refresh with refresh_token
2. Server validates refresh_token
3. Server returns new access_token and refresh_token
```

### API Authentication

All protected endpoints require a Bearer token in the Authorization header:

```
Authorization: Bearer <access_token>
```

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/codebasics/ds-rpc-01.git
cd ds-rpc-01

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -e .

# For development dependencies
pip install -e ".[dev]"
```

### Configuration

```bash
# Copy environment template
cp .env.example .env

# Edit .env with your settings
# IMPORTANT: Change JWT_SECRET_KEY in production!
```

### Running the Application

```bash
# Development mode with auto-reload
fastapi dev app/main.py

# Production mode
fastapi run app/main.py
```

### Default Users (Development Only)

| Username | Password | Role |
|----------|----------|------|
| admin | admin123! | ADMIN |
| developer | dev12345! | DEVELOPER |
| viewer | view1234! | VIEWER |

**WARNING**: Remove or change default users in production!

## API Endpoints

### Authentication

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | /auth/login | Login with username/password |
| POST | /auth/refresh | Refresh access token |
| GET | /auth/me | Get current user info |
| GET | /auth/permissions | Get user permissions |

### Chat

| Method | Endpoint | Description | Permission |
|--------|----------|-------------|------------|
| POST | /chat/ | Send message to chatbot | chat:write |
| GET | /chat/history/{id} | Get conversation history | chat:read |
| DELETE | /chat/history/{id} | Clear conversation | chat:write |

### Administration

| Method | Endpoint | Description | Permission |
|--------|----------|-------------|------------|
| GET | /admin/users | List all users | admin:users |
| POST | /admin/users | Create new user | admin:users |
| GET | /admin/config/prompt | Get prompt config | config:prompt |
| PUT | /admin/config/prompt | Update prompt config | config:prompt |
| GET | /admin/config/model | Get model config | config:model |
| PUT | /admin/config/model | Update model config | config:model |
| GET | /admin/logs | View system logs | admin:logs |
| GET | /admin/settings | View app settings | settings:view |

## Replacing Authentication with SSO/OIDC

The authentication module is designed for easy replacement with enterprise SSO solutions.

### Step 1: Configure OIDC Settings

Update your `.env` file:

```env
OIDC_ENABLED=true
OIDC_ISSUER_URL=https://your-idp.com/oauth2
OIDC_CLIENT_ID=your-client-id
OIDC_CLIENT_SECRET=your-client-secret
OIDC_REDIRECT_URI=https://your-app.com/auth/callback
```

### Step 2: Implement OIDCAuthProvider

Complete the implementation in `app/auth/providers.py`:

```python
class OIDCAuthProvider(AuthProvider):
    async def authenticate(self, credentials: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        # 1. Validate ID token from OIDC provider
        # 2. Extract user claims (sub, email, groups)
        # 3. Map OIDC groups to application roles
        # 4. Return user info dict
        pass
```

### Step 3: Map OIDC Claims to Roles

Create a mapping from OIDC groups/claims to application roles:

```python
OIDC_ROLE_MAPPING = {
    "chatbot-admins": Role.ADMIN,
    "developers": Role.DEVELOPER,
    "employees": Role.VIEWER,
}
```

### SAML Integration

For SAML 2.0 integration, follow a similar pattern with the `SAMLAuthProvider` class. You'll need to configure SP metadata, exchange metadata with your IdP, implement SAML assertion validation, and map SAML attributes to application roles.

## Integrating an LLM Backend

The chat service includes a placeholder for LLM integration. To add your preferred LLM:

### OpenAI Integration Example

```python
# In app/chat/service.py

import openai

def _generate_response(self, message: str, role: Role, department: str) -> str:
    system_prompt = get_system_prompt(role, department)
    
    response = openai.ChatCompletion.create(
        model=self._model_config["model_name"],
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": message}
        ],
        temperature=self._model_config["temperature"],
        max_tokens=self._model_config["max_tokens"],
    )
    
    return response.choices[0].message.content
```

## Enterprise Readiness Notes

### Production Ready

The following components are production-ready: JWT-based authentication with configurable expiration, role-based access control with centralized permission management, input validation and sanitization on all endpoints, clean architecture with separation of concerns, environment-based configuration (no hardcoded secrets), health check endpoint for load balancer integration, CORS middleware configured, and comprehensive API documentation (OpenAPI/Swagger).

### Needs Hardening for Production

1. **Secret Management**: Replace environment variables with a secret manager (AWS Secrets Manager, HashiCorp Vault, Azure Key Vault)

2. **Password Hashing**: Upgrade from SHA-256 to bcrypt or Argon2 for stronger password security

3. **Database Integration**: Replace in-memory storage with a persistent database (PostgreSQL, MongoDB)

4. **Rate Limiting**: Implement proper rate limiting middleware using slowapi or similar

5. **Logging**: Integrate with centralized logging (ELK Stack, CloudWatch, Datadog)

6. **Monitoring**: Add metrics and tracing (Prometheus, Jaeger, OpenTelemetry)

7. **Session Management**: Consider adding token revocation/blacklisting for logout

8. **Audit Logging**: Implement comprehensive audit trails for compliance

9. **HTTPS**: Ensure TLS termination at load balancer or reverse proxy

10. **Security Headers**: Add security headers middleware (HSTS, CSP, etc.)

### Security Checklist

Before deploying to production, ensure you have: changed the default JWT secret key, removed or changed default users, enabled HTTPS, configured proper CORS origins (not "*"), implemented rate limiting, set up audit logging, configured secret management, enabled security headers, set up monitoring and alerting, and performed security review/penetration testing.

## Development

### Running Tests

```bash
pip install -e ".[dev]"
pytest
pytest --cov=app
```

### Code Quality

```bash
ruff check app/
ruff format app/
```

## Original Challenge

This project is based on Codebasics's [Resume Project Challenge](https://codebasics.io/challenge/codebasics-gen-ai-data-science-resume-project-challenge) for building a RAG-based Internal Chatbot with role-based access control.

![Challenge Thumbnail](resources/RPC_01_Thumbnail.jpg)

## License

This project is provided as a starter template for educational and enterprise use.
