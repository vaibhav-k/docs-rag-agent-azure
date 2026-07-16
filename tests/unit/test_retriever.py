"""
Smoke test for the LangChain Azure AI Search retriever.
"""

from __future__ import annotations

from retrieval.search import create_retriever

TEST_QUESTIONS = [
    "How do I enroll in MFA?",
    "What does mobile access require?",
    "How do I connect to the company VPN?",
    "What are the password requirements?",
    "How do I configure Outlook?",
    "How do I install approved software?",
    "How do I report a security incident?",
]


def print_documents(question: str, docs) -> None:
    print("\n" + "=" * 80)
    print(f"QUESTION: {question}")
    print("=" * 80)

    if not docs:
        print("No documents returned.")
        return

    for index, doc in enumerate(docs, start=1):
        print(f"\nDocument {index}")
        print("-" * 80)
        print(f"Source : {doc.metadata.get('source')}")
        print(f"Chunk  : {doc.metadata.get('chunk_id')}")
        print()
        print(doc.page_content)


def main() -> None:
    retriever = create_retriever()

    for question in TEST_QUESTIONS:
        try:
            docs = retriever.invoke(question)
            print_documents(question, docs)

        except Exception as exc:
            print(f"\nERROR processing '{question}'")
            print(exc)


if __name__ == "__main__":
    main()
