# Azure DeepAgents RAG

A production-ready Retrieval-Augmented Generation (RAG) application built using:

* LangChain Deep Agents
* Azure AI Foundry
* Azure AI Search
* Azure OpenAI GPT-5
* FastAPI
* Docker

---

## Features

* GPT-5 Chat deployment
* Azure AI Search Hybrid Retrieval
* Semantic Search
* Vector Search
* Deep Agent Tool Calling
* FastAPI REST API
* CLI Chat Interface
* Environment-based configuration
* Production logging
* Unit tests
* Docker support
* GitHub Actions CI

---

## Architecture

```
                User
                   │
                   ▼
             FastAPI / CLI
                   │
                   ▼
          LangChain Deep Agent
                   │
        ┌──────────┴──────────┐
        │                     │
        ▼                     ▼
 Enterprise Search      Future Tools
        │
        ▼
 Azure AI Search
        │
        ▼
 Retrieved Documents
        │
        ▼
 Azure OpenAI GPT-5
```

---

## Repository Structure

```
azure-deepagent-rag
│
├── agent
├── api
├── config
├── llm
├── prompts
├── retrieval
├── tests
├── app.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## Prerequisites

* Python 3.12+
* Azure AI Foundry Project
* Azure AI Search
* Azure OpenAI GPT-5 deployment
* text-embedding-3-small deployment

---

## Installation

Clone the repository.

```bash
git clone https://github.com/vaibhav-k/docs-rag-agent-azure.git

cd azure-deepagent-rag
```

Create a virtual environment.

```bash
python -m venv .venv
```

Activate it.

Linux/macOS

```bash
source .venv/bin/activate
```

Windows

```powershell
.venv\Scripts\activate
```

Install dependencies.

```bash
pip install -r requirements.txt
```

Copy the environment template.

```bash
cp .env.example .env
```

Fill in your Azure credentials.

---

## Run

CLI

```bash
python app.py
```

REST API

```bash
uvicorn api.main:app --reload
```

---

## Docker

```bash
docker compose up --build
```

---

## Running Tests

```bash
pytest
```

---

## Environment Variables

```
AZURE_AI_PROJECT_ENDPOINT

AZURE_OPENAI_CHAT_DEPLOYMENT

AZURE_OPENAI_EMBEDDING_DEPLOYMENT

AZURE_INFERENCE_ENDPOINT

AZURE_INFERENCE_KEY

AZURE_SEARCH_ENDPOINT

AZURE_SEARCH_KEY

AZURE_SEARCH_INDEX
```

---

## Future Improvements

* Conversation memory
* Multi-agent workflows
* Citation generation
* Document upload pipeline
* Azure Blob indexing
* Cosmos DB vector search
* Observability with LangSmith
* Microsoft Entra ID authentication

---

## License

MIT
