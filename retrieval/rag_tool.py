"""
RAG retrieval tool for DeepAgent.
"""

import logging
from typing import List

from langchain.tools import tool
from langchain_core.documents import Document

from retrieval.search import get_retriever

logger = logging.getLogger(__name__)


def format_documents(documents: List[Document]) -> str:
    if not documents:
        return "No relevant documents were found."

    parts = []

    for i, doc in enumerate(documents, start=1):
        metadata = doc.metadata or {}

        parts.append(f"""Document {i}

Source:
{metadata.get("source", "unknown")}

Content:
{doc.page_content}
""")

    return "\n\n".join(parts)


@tool
def enterprise_search(query: str) -> str:
    """
    Search enterprise documentation.
    """

    logger.info("Enterprise search: %s", query)

    retriever = get_retriever()

    documents = retriever.invoke(query)

    logger.info("Retrieved %d documents", len(documents))

    return format_documents(documents)
