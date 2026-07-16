from retrieval.search import create_retriever

docs = create_retriever().invoke("How do I reset password?")

for doc in docs:
    print("=" * 50)
    print(doc.page_content[:500])
    print(doc.metadata)
