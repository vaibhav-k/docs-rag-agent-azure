"""
Azure AI Foundry ChatModel adapter.

Provides:
- LangChain BaseChatModel compatibility
- Azure AI Foundry Chat Completions
- OpenAI compatible tool calling
- DeepAgent compatibility
"""

from __future__ import annotations

import json
from typing import Any

from azure.ai.inference import ChatCompletionsClient
from azure.core.credentials import AzureKeyCredential

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage as LCSystemMessage,
    ToolMessage as LCToolMessage,
)

from langchain_core.outputs import (
    ChatGeneration,
    ChatResult,
)

from langchain_core.tools import BaseTool
from pydantic import ConfigDict, Field
from config.settings import settings


class AzureFoundryChatModel(BaseChatModel):
    """
    LangChain wrapper for Azure AI Foundry Chat Completions.

    Supports:
    - normal chat completion
    - function calling
    - LangGraph / DeepAgent execution
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)
    client: ChatCompletionsClient | None = None
    tools: list[BaseTool] = Field(default_factory=list)
    tool_choice: Any = None

    def __init__(
        self,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        if self.client is None:
            object.__setattr__(
                self,
                "client",
                ChatCompletionsClient(
                    endpoint=settings.inference_endpoint,
                    credential=AzureKeyCredential(settings.inference_key),
                ),
            )

    @property
    def _llm_type(self) -> str:
        return "azure-ai-foundry"

    @property
    def _identifying_params(self):
        return {
            "deployment": settings.AZURE_OPENAI_CHAT_DEPLOYMENT,
        }

    def bind_tools(
        self,
        tools: list[BaseTool],
        tool_choice=None,
        **kwargs,
    ):
        """
        Return a bound model instance.

        Required by LangChain agents.
        """
        model = self.model_copy(deep=True)
        model.tools = list(tools)
        model.tool_choice = tool_choice
        return model

    def _convert_messages(
        self,
        messages: list[BaseMessage],
    ) -> list[dict]:
        """
        Convert LangChain messages into
        OpenAI compatible message schema.
        """
        converted = []
        for message in messages:
            if isinstance(
                message,
                LCSystemMessage,
            ):
                converted.append(
                    {
                        "role": "system",
                        "content": message.content,
                    }
                )
            elif isinstance(
                message,
                HumanMessage,
            ):
                converted.append(
                    {
                        "role": "user",
                        "content": message.content,
                    }
                )
            elif isinstance(
                message,
                AIMessage,
            ):
                assistant = {
                    "role": "assistant",
                    "content": message.content or "",
                }
                if message.tool_calls:
                    assistant["tool_calls"] = [
                        {
                            "id": call["id"],
                            "type": "function",
                            "function": {
                                "name": call["name"],
                                "arguments": json.dumps(call["args"]),
                            },
                        }
                        for call in message.tool_calls
                    ]

                converted.append(assistant)
            elif isinstance(
                message,
                LCToolMessage,
            ):
                converted.append(
                    {
                        "role": "tool",
                        "tool_call_id": message.tool_call_id,
                        "content": message.content,
                    }
                )
        return converted

    def _convert_tool_calls(
        self,
        message: Any,
    ) -> list[dict]:
        """
        Convert Azure tool calls into
        LangChain tool_calls format.
        """
        result = []
        for call in (
            getattr(
                message,
                "tool_calls",
                [],
            )
            or []
        ):
            if hasattr(
                call,
                "function",
            ):
                result.append(
                    {
                        "id": call.id,
                        "type": "tool_call",
                        "name": call.function.name,
                        "args": json.loads(call.function.arguments or "{}"),
                    }
                )
            elif isinstance(
                call,
                dict,
            ):
                fn = call.get(
                    "function",
                    {},
                )
                result.append(
                    {
                        "id": call.get("id"),
                        "type": "tool_call",
                        "name": fn.get("name"),
                        "args": json.loads(
                            fn.get(
                                "arguments",
                                "{}",
                            )
                        ),
                    }
                )
        return result

    def _parse_content(
        self,
        content,
    ) -> str:
        if content is None:
            return ""
        if isinstance(
            content,
            str,
        ):
            return content
        if isinstance(
            content,
            list,
        ):
            output = []
            for item in content:
                if hasattr(
                    item,
                    "text",
                ):
                    output.append(item.text)
                elif isinstance(
                    item,
                    dict,
                ):
                    output.append(
                        item.get(
                            "text",
                            "",
                        )
                    )
            return "\n".join(x for x in output if x)
        return str(content)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop=None,
        run_manager=None,
        **kwargs,
    ) -> ChatResult:
        request = {
            "model": settings.AZURE_OPENAI_CHAT_DEPLOYMENT,
            "messages": self._convert_messages(messages),
            "temperature": settings.TEMPERATURE,
        }
        if self.tools:
            request["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.args_schema.model_json_schema(),
                    },
                }
                for tool in self.tools
            ]
        if self.tool_choice:
            request["tool_choice"] = self.tool_choice
        response = self.client.complete(**request)
        choice = response.choices[0]
        message = choice.message
        ai_message = AIMessage(
            content=self._parse_content(message.content),
            tool_calls=self._convert_tool_calls(message),
            response_metadata={
                "finish_reason": getattr(
                    choice,
                    "finish_reason",
                    None,
                )
            },
        )
        return ChatResult(generations=[ChatGeneration(message=ai_message)])


chat_model = AzureFoundryChatModel()
