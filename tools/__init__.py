"""Krishna Runtime — pluggable tool system."""
from tools.registry import ToolRegistry, ToolDefinition, tool  # noqa: F401
import tools.builtin  # noqa: F401  — triggers @tool registration
