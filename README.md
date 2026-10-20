# Local RAG with DuckDB and Ollama

A small assistant that combines SQL queries over synthetic patient records with text retrieval. One LangGraph agent chooses between two tools: querying the `patients` table and searching document chunks by cosine similarity.

DuckDB stores both tables and embeddings. Ollama runs `gemma4:e2b`, and `all-MiniLM-L6-v2` produces the embeddings. Streamlit provides the chat interface.

## Run

From this directory, with Docker and Docker Compose installed:

```bash
docker compose up --build
```

Open [localhost:8501](http://localhost:8501). Startup waits for Ollama, requests the model, runs ingestion and starts Streamlit. The first run downloads container images, dependencies, model weights and a DuckDB extension, so it needs internet access.

Try: `Show the record for patient 12 and retrieve related passages from the example document.`

## Data and retrieval

`src/ingestion.py` generates 100 synthetic patients and a short example document. It splits the document into 300-character chunks with 50-character overlap. Retrieval returns the two closest chunks.

The example document is a hand-written fixture, not an imported guideline or a reviewed medical source. The current loader reads text files; it does not ingest PDFs.

Each startup recreates the example data and database tables. Ollama models persist in `ollama_data/`; the database is stored in `data/`.

## Limits

Inference runs through the local Ollama service. This is not a security audit or a guarantee of network isolation. The app has no authentication and should be used with the supplied synthetic data.

The agent can generate incorrect SQL, select irrelevant passages or produce unsupported answers. There is no retrieval evaluation or citation verification. The UI displays earlier messages, but each request currently sends only the latest user message to the agent.

The next useful step is a small set of questions with expected SQL results and relevant passages. This project demonstrates retrieval and tool calling, not clinical decision support.
