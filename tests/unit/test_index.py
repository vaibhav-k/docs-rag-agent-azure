from azure.search.documents.indexes import SearchIndexClient
from azure.core.credentials import AzureKeyCredential

from config.settings import settings

client = SearchIndexClient(
    endpoint=settings.AZURE_SEARCH_ENDPOINT,
    credential=AzureKeyCredential(settings.AZURE_SEARCH_KEY),
)


index = client.get_index(settings.AZURE_SEARCH_INDEX)


for field in index.fields:
    print(field.name, field.type)
