from llm.azure_llm import chat_model

response = chat_model.invoke("Hello, introduce yourself")

print(response.content)
