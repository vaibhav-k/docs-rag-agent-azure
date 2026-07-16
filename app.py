"""
CLI application entry point.

Runs the Azure DeepAgent RAG assistant locally.
"""

import logging

from agent.deep_agent import agent
from config.settings import settings

logging.basicConfig(
    level=settings.LOG_LEVEL,
    format=("%(asctime)s | " "%(levelname)s | " "%(name)s | " "%(message)s"),
)

logger = logging.getLogger(__name__)


def invoke_agent(
    question: str,
) -> str:
    """
    Send a question to the Deep Agent.
    """
    response = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": question,
                }
            ]
        }
    )
    messages = response.get(
        "messages",
        [],
    )
    if not messages:
        return "No response received."

    return messages[-1].content


def main():
    """
    Interactive CLI loop.
    """
    print(f"""
========================================
{settings.APP_NAME}

Environment:
{settings.APP_ENV}

Type 'exit' to quit.
========================================
""")

    while True:
        try:
            question = input("\nYou: ").strip()
            if not question:
                continue
            if question.lower() in {
                "exit",
                "quit",
            }:
                print("Goodbye!")
                break
            answer = invoke_agent(question)
            print("\nAssistant:\n")
            print(answer)

        except KeyboardInterrupt:
            print("\nExiting...")
            break

        except Exception as exc:
            logger.exception("Agent execution failed")
            print(f"\nError: {exc}")


if __name__ == "__main__":
    main()
