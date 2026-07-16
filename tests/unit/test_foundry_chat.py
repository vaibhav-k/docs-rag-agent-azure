from azure.ai.inference import ChatCompletionsClient
from azure.core.credentials import AzureKeyCredential

from config.settings import settings

client = ChatCompletionsClient(
    endpoint=settings.inference_endpoint,
    credential=AzureKeyCredential(settings.inference_key),
)


response = client.complete(
    model=settings.AZURE_OPENAI_CHAT_DEPLOYMENT,
    messages=[{"role": "user", "content": "Hello, introduce yourself"}],
)


print(response.choices[0].message.content)
