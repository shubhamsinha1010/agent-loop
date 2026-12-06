"""A small, readable LLM agent loop built from scratch on the Groq API."""

from agent_loop.agent import Agent, AgentError, MaxStepsExceededError
from agent_loop.tools import Tool, ToolRegistry, default_registry

__all__ = [
    "Agent",
    "AgentError",
    "MaxStepsExceededError",
    "Tool",
    "ToolRegistry",
    "default_registry",
]

__version__ = "0.1.0"
