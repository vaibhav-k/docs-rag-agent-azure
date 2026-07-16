"""
Deep Agent configuration.

Creates an AI agent capable of:
- reasoning
- enterprise document retrieval
- tool selection
"""

from pathlib import Path

from deepagents import create_deep_agent

from llm.azure_llm import chat_model
from retrieval.rag_tool import enterprise_search

SYSTEM_PROMPT_PATH = (
    Path(__file__).resolve().parent.parent / "prompts" / "system_prompt.txt"
)


def load_system_prompt() -> str:
    """Load the agent system prompt from disk."""

    if SYSTEM_PROMPT_PATH.is_file():
        return SYSTEM_PROMPT_PATH.read_text(encoding="utf-8").strip()

    return (
        "You are an enterprise AI assistant. "
        "Use the enterprise_search tool whenever company "
        "documentation is required."
    )


def create_agent():
    """Create the DeepAgent instance."""

    return create_deep_agent(
        model=chat_model,
        tools=[enterprise_search],
        system_prompt=load_system_prompt(),
    )


agent = create_agent()
