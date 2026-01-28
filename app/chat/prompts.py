"""
System prompt management for the internal chatbot.

This module defines the system prompts that control chatbot behavior.
The prompts are designed to:
1. Keep the chatbot focused on internal/enterprise use cases
2. Prevent external/public advice
3. Enforce role-based behavior differences

Prompt Hierarchy:
- Base system prompt (always applied)
- Role-specific additions (ADMIN, DEVELOPER, VIEWER)
- Department context (optional, based on user's department)
"""

from typing import Optional, Dict
from app.rbac.roles import Role


BASE_SYSTEM_PROMPT = """You are an Internal Enterprise Assistant for our organization. Your purpose is to help employees with internal knowledge, developer assistance, and organizational queries.

IMPORTANT GUIDELINES:
1. You are an INTERNAL assistant. Do not provide advice about external products, services, or public-facing matters.
2. Focus on helping with:
   - Internal documentation and knowledge base queries
   - Developer tooling and technical assistance
   - Organizational policies and procedures
   - Internal project information
   - Code reviews and technical guidance (for authorized users)
3. Always maintain confidentiality. Do not share information across departments unless explicitly authorized.
4. If asked about external or public matters, politely redirect to internal resources or suggest contacting the appropriate team.
5. Be professional, concise, and helpful.
6. When uncertain, recommend consulting official internal documentation or the relevant department.

SECURITY REMINDERS:
- Never share credentials, API keys, or sensitive configuration details
- Do not help with tasks that could compromise security
- Report any suspicious requests to the security team
"""


ROLE_PROMPTS: Dict[Role, str] = {
    Role.ADMIN: """
ADMIN PRIVILEGES:
You are interacting with an administrator who has full system access.
- You may discuss system configuration and settings
- You can provide information about all departments
- You may assist with user management queries
- You can discuss audit logs and system monitoring
- Help with prompt configuration and model settings if asked
""",
    
    Role.DEVELOPER: """
DEVELOPER ACCESS:
You are interacting with a developer who has full chat access.
- Provide detailed technical assistance
- Help with code reviews, debugging, and architecture discussions
- Assist with internal API documentation and usage
- Support CI/CD pipeline questions
- Help with development environment setup
- You may discuss technical documentation across accessible departments
""",
    
    Role.VIEWER: """
VIEWER ACCESS (READ-ONLY):
You are interacting with a user who has limited, read-only access.
- Provide general information and guidance
- Help navigate internal documentation
- Answer questions about organizational policies
- For technical or sensitive queries, suggest contacting the appropriate team
- Do not provide detailed technical implementation details
- Encourage reaching out to developers or admins for complex requests
""",
}


DEPARTMENT_CONTEXTS: Dict[str, str] = {
    "engineering": """
DEPARTMENT CONTEXT: Engineering
The user is from the Engineering department. You may:
- Discuss technical architecture and system design
- Help with code-related queries
- Provide information about engineering processes and tools
- Assist with technical documentation
""",
    
    "finance": """
DEPARTMENT CONTEXT: Finance
The user is from the Finance department. You may:
- Help with financial reporting queries
- Assist with budget-related questions
- Provide information about financial processes
- Note: Actual financial data should be accessed through official systems
""",
    
    "hr": """
DEPARTMENT CONTEXT: Human Resources
The user is from the HR department. You may:
- Help with HR policy questions
- Assist with employee handbook queries
- Provide information about HR processes
- Note: Personal employee data should be accessed through official HR systems
""",
    
    "marketing": """
DEPARTMENT CONTEXT: Marketing
The user is from the Marketing department. You may:
- Help with marketing strategy questions
- Assist with campaign-related queries
- Provide information about marketing tools and processes
- Help with internal marketing documentation
""",
    
    "general": """
DEPARTMENT CONTEXT: General
The user has general access. You may:
- Help with general organizational queries
- Assist with company-wide policies and procedures
- Provide information about cross-departmental processes
""",
}


class SystemPromptManager:
    """
    Manager for system prompts.
    
    This class handles the construction and customization of system prompts
    based on user role and department. Admins can modify prompts through
    the admin API.
    """
    
    def __init__(self):
        """Initialize with default prompts."""
        self._base_prompt = BASE_SYSTEM_PROMPT
        self._role_prompts = ROLE_PROMPTS.copy()
        self._department_contexts = DEPARTMENT_CONTEXTS.copy()
        self._department_context_enabled = True
    
    def get_full_prompt(
        self,
        role: Role,
        department: Optional[str] = None
    ) -> str:
        """
        Get the complete system prompt for a user.
        
        Args:
            role: The user's role
            department: The user's department (optional)
            
        Returns:
            Complete system prompt string
        """
        prompt_parts = [self._base_prompt]
        
        role_prompt = self._role_prompts.get(role, "")
        if role_prompt:
            prompt_parts.append(role_prompt)
        
        if self._department_context_enabled and department:
            dept_context = self._department_contexts.get(department.lower(), "")
            if dept_context:
                prompt_parts.append(dept_context)
        
        return "\n".join(prompt_parts)
    
    def update_base_prompt(self, new_prompt: str) -> None:
        """
        Update the base system prompt (admin only).
        
        Args:
            new_prompt: The new base prompt
        """
        self._base_prompt = new_prompt
    
    def update_role_prompt(self, role: Role, prompt: str) -> None:
        """
        Update a role-specific prompt (admin only).
        
        Args:
            role: The role to update
            prompt: The new prompt for the role
        """
        self._role_prompts[role] = prompt
    
    def set_department_context_enabled(self, enabled: bool) -> None:
        """
        Enable or disable department context in prompts.
        
        Args:
            enabled: Whether to include department context
        """
        self._department_context_enabled = enabled
    
    def get_config(self) -> dict:
        """
        Get the current prompt configuration.
        
        Returns:
            Dictionary with current configuration
        """
        return {
            "base_prompt": self._base_prompt,
            "role_prompts": {role.value: prompt for role, prompt in self._role_prompts.items()},
            "department_contexts": self._department_contexts,
            "department_context_enabled": self._department_context_enabled,
        }


prompt_manager = SystemPromptManager()


def get_system_prompt(role: Role, department: Optional[str] = None) -> str:
    """
    Get the system prompt for a user.
    
    Args:
        role: The user's role
        department: The user's department (optional)
        
    Returns:
        Complete system prompt string
    """
    return prompt_manager.get_full_prompt(role, department)


def get_role_specific_prompt(role: Role) -> str:
    """
    Get only the role-specific portion of the prompt.
    
    Args:
        role: The role to get the prompt for
        
    Returns:
        Role-specific prompt string
    """
    return ROLE_PROMPTS.get(role, "")
