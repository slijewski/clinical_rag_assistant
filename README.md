# 🏥 Clinical AI Assistant: Hybrid RAG with DuckDB & LangChain

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![LangChain](https://img.shields.io/badge/LangChain-Framework-green.svg)](https://langchain.com/)
[![DuckDB](https://img.shields.io/badge/DuckDB-VSS-yellow.svg)](https://duckdb.org/)
[![Ollama](https://img.shields.io/badge/Ollama-Local_LLM-orange.svg)](https://ollama.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-UI-red.svg)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Docker-Orchestrated-blue.svg)](https://www.docker.com/)

## 📖 Introduction

This project is a privacy-first, fully containerized **Agentic RAG** (Retrieval-Augmented Generation) assistant designed for clinical decision support. Unlike standard RAG pipelines, it uses an **Agentic Orchestrator (LangGraph)** to dynamically choose between querying structured patient data (SQL) and unstructured medical literature (Vector Search).

This project is designed for **Zero-Trust environments**: both the application and the Large Language Model (best expierence with gemma4:e2b) run entirely within a localized Docker network. No data ever leaves the containerized environment.

## 🛠️ Architecture and Technologies

1. **Hybrid Data Storage (DuckDB)**: Uses standard SQL for tabular clinical records, and the DuckDB `vss` extension (Vector Similarity Search) for natively querying document embeddings.
2. **Multi-Agent Orchestrator (LangChain)**: Implements specialized tools (SQL tool and RAG tool). The Agent dynamically decides whether to query strict statistics or fetch knowledge from medical literature.
3.  **Local LLM Orchestration**: Integrated **Ollama** service within the Docker stack, pre-configured to serve `gemma4:e2b`.
4. **Local Embeddings (Sentence Transformers)**: Utlizes CPU-friendly HuggingFace embeddings (`all-MiniLM-L6-v2`) to chunk and process text into latent vectors.
5. **Frontend UI (Streamlit)**: Interactive medical chat interface for the physician/diagnostician.
6. **Containerization & Build**: Built securely using the blazingly fast `uv` package manager and Docker.

---

## 🚀 One-Command Deployment

The entire stack (Application + AI Engine + Database) is orchestrated via Docker Compose. 

### Prerequisites
*   [Docker](https://www.docker.com/) & Docker Compose.
*   *Note: No local Python or Ollama installation is required on the host machine.*

### Quick Start
```bash
cd clinical_rag_assistant
docker-compose up --build
```

### ⚙️ What happens under the hood?

1. **Ollama Service** starts in a dedicated container and initializes the AI engine.
2. **Healthcheck Logic** in the entrypoint script waits until the Ollama API is fully responsive.
3. **Automated Model Provisioning**: The system automatically pulls the gemma4:e2b model directly into the containerized volume.

4. **Data Ingestion**: The ingestion.py pipeline runs to populate DuckDB with clinical data and vector embeddings.
5. **Streamlit UI** launches and becomes available at http://localhost:8501.

### 🧪 Clinical Use Cases
Data Analysis: "Analyze patient ID 12. Compare their current cholesterol levels with the latest cardiovascular guidelines."

Guideline Retrieval: "What are the recommended interventions for a 50-year-old smoker with blood pressure above 140/90?"

Synthesis: The agent will cross-reference internal SQL data with external clinical knowledge to provide a unified, evidence-based recommendation.

## 📁 Repository Structure
```text
├── Dockerfile           # Multi-stage build using 'uv'
├── docker-compose.yml   # Orchestrates App and Ollama services
├── entrypoint.sh        # Startup logic (Wait-for-Ollama, Model Pull, Ingestion)
├── pyproject.toml       # Project configuration and metadata
├── requirements.txt     # Python dependencies
├── data/                # Clinical database, CSV records, and guidelines
├── ollama_data/         # Persistent volume for local LLM models
├── src/
│   ├── agent.py         # LangGraph state machine and tool definitions
│   ├── ingestion.py     # ETL: SQL data mocking & Vector Embeddings
│   ├── logger_utils.py  # Logging configuration and helpers
│   └── tools.py         # Specialized SQL/RAG tool implementations
└── app.py               # Streamlit medical chat interface
```

## 🛡️ Security & Privacy
    Local Inference: No API calls to OpenAI/Anthropic.

    Isolated Network: The Ollama API is not exposed to the host's public ports, preventing unauthorized external access to the LLM.

    Disclaimer: This project is for educational and portfolio purposes only. It is not intended for real-world clinical diagnosis.

---

## 👨‍🔬 Author

**Sebastian Lijewski, PhD**
Machine Learning Engineer & Data Scientist
