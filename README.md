# Agentic RAG Analytics Pipeline

This repository contains a unified data pipeline that uses LangGraph to orchestrate a state graph agent, LangChain and ChromaDB for semantic search over a data/data.csv file, and a Dockerfile for deployment.

## Key Features

### Data Science
*   **CSV Ingestion:** Loads and parses structured data using LangChain's CSVLoader.
*   **Text Splitting:** Splits documents into chunks using RecursiveCharacterTextSplitter to preserve context.
*   **Vector Storage:** Stores and retrieves document chunks locally using ChromaDB.

### Artificial Intelligence
*   **Workflow Orchestration:** Models query execution as a state graph using LangGraph.
*   **Google GenAI Embeddings:** Generates embeddings using the models/gemini-embedding-001 model.
*   **Google GenAI Client:** Invokes the gemini-2.5-flash model via the official google-genai library.

### Deployment
*   **Docker Integration:** Dockerfile configured for deployment.
*   **Environment Isolation:** Python dependencies managed through requirements.txt.
*   **Configuration:** Configured using standard environment variables.

## Project Structure

```text
agentic-rag-analytics-pipeline/
├── data/
│   ├── data.csv            # Target dataset for ingestion and queries
│   ├── document.pdf        # Unstructured data placeholder
│   └── chroma_db/          # Local vector database storage
├── appy.py                 # Ingestion and agent entrypoint
├── Dockerfile              # Container configuration
├── requirements.txt        # Project dependencies
└── README.md               # Documentation
```

## Quick Start

### 1. Set Up Virtual Environment
Create and activate a python virtual environment:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies
Install the required packages:
```bash
pip install -r requirements.txt
```

### 3. Set API Credentials
Export the API key to your environment:
```bash
export GOOGLE_API_KEY="your-api-key-here"
```

### 4. Run the Pipeline
Run the script to ingest data and start the agent:
```bash
python appy.py
```
