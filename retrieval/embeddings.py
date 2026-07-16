"""
Azure AI Foundry embedding configuration.

Uses Azure AI Inference SDK for model deployments.
"""

from azure.ai.inference import EmbeddingsClient
from azure.core.credentials import AzureKeyCredential

from config.settings import settings


class AzureFoundryEmbeddings:
    """
    LangChain-compatible embedding wrapper
    for Azure AI Foundry embeddings.
    """

    def __init__(self):

        self.client = EmbeddingsClient(
            endpoint=settings.inference_endpoint,
            credential=AzureKeyCredential(settings.inference_key),
        )

        self.model = settings.AZURE_OPENAI_EMBEDDING_DEPLOYMENT

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:

        response = self.client.embed(
            input=texts,
            model=self.model,
        )

        return [item.embedding for item in response.data]

    def embed_query(
        self,
        text: str,
    ) -> list[float]:

        return self.embed_documents([text])[0]


embeddings = AzureFoundryEmbeddings()
