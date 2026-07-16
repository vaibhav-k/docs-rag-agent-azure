"""
LLM package.

Provides Azure AI model clients.
"""

from .azure_llm import chat_model

__all__ = [
    "chat_model",
]
