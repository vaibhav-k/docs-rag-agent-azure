"""
Azure AI Search integration.
"""

from functools import lru_cache

from azure.search.documents.models import VectorizedQuery
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import Field

from langchain_community.vectorstores.azuresearch import AzureSearch

from config.settings import settings
from retrieval.embeddings import embeddings


def create_vector_store() -> AzureSearch:
    return AzureSearch(
        azure_search_endpoint=settings.search_endpoint,
        azure_search_key=settings.AZURE_SEARCH_KEY,
        index_name=settings.AZURE_SEARCH_INDEX,
        embedding_function=embeddings.embed_query,
        fields=[
            {
                "name": "chunk_id",
                "type": "Edm.String",
                "key": True,
            },
            {
                "name": "source",
                "type": "Edm.String",
                "filterable": True,
            },
            {
                "name": "content",
                "type": "Edm.String",
                "searchable": True,
            },
            {
                "name": "embedding",
                "type": "Collection(Edm.Single)",
                "searchable": True,
                "dimensions": 1536,
                "vectorSearchProfile": "vector-profile",
            },
        ],
    )


class AzureSearchRetriever(BaseRetriever):
    vector_store: AzureSearch = Field(exclude=True)
    k: int = 3

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager=None,
    ) -> list[Document]:

        vector = self.vector_store.embed_query(query)

        vector_query = VectorizedQuery(
            vector=vector,
            k_nearest_neighbors=self.k,
            fields="embedding",
        )

        results = self.vector_store.client.search(
            search_text=query,
            vector_queries=[vector_query],
            top=self.k,
        )

        return [
            Document(
                page_content=result["content"],
                metadata={
                    "source": result.get("source"),
                    "chunk_id": result.get("chunk_id"),
                },
            )
            for result in results
        ]


def create_retriever() -> AzureSearchRetriever:
    return AzureSearchRetriever(
        vector_store=create_vector_store(),
        k=3,
    )


@lru_cache(maxsize=1)
def get_retriever() -> AzureSearchRetriever:
    return create_retriever()
