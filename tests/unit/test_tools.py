from llm.azure_llm import chat_model
from retrieval.rag_tool import enterprise_search

model = chat_model.bind_tools([enterprise_search])
response = model.invoke("How do I reset my password?")

print(response)
