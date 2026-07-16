"""
FastAPI application.

Endpoints:

GET  /health
POST /chat
"""

import logging

from fastapi import FastAPI
from pydantic import BaseModel

from agent.deep_agent import agent
from config.settings import settings

logger = logging.getLogger(__name__)


app = FastAPI(
    title=settings.APP_NAME,
    version="1.0.0",
    description=("Azure AI Foundry Deep Agent RAG API"),
)


class ChatRequest(BaseModel):

    message: str


class ChatResponse(BaseModel):

    answer: str


@app.get("/health")
async def health():

    return {
        "status": "healthy",
        "application": (settings.APP_NAME),
        "environment": (settings.APP_ENV),
    }


@app.post(
    "/chat",
    response_model=ChatResponse,
)
async def chat(
    request: ChatRequest,
):

    try:

        result = agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": (request.message),
                    }
                ]
            }
        )

        messages = result.get("messages", [])
        if not messages:
            return ChatResponse(answer="No response generated.")

        for message in reversed(messages):
            if getattr(message, "type", None) == "ai":
                content = message.content
                if isinstance(content, str) and content.strip():
                    return ChatResponse(answer=content)

                if isinstance(content, list):
                    text_parts = []
                    for item in content:
                        if isinstance(item, dict):
                            if item.get("type") == "text":
                                text_parts.append(item.get("text", ""))

                    answer = "\n".join(text_parts)
                    if answer.strip():
                        return ChatResponse(answer=answer)

        return ChatResponse(answer="Agent completed without a text response.")

    except Exception as exc:

        logger.exception("Chat failed")

        return ChatResponse(answer=(f"Error: {exc}"))
