# SHL Assessment Advisor

A robust, stateless Conversational AI agent designed to help hiring managers seamlessly navigate the SHL Assessment Catalog (377+ tests) and find the most relevant assessments for their open roles through natural dialogue.

## 🚀 Features

- **Conversational Retrieval-Augmented Generation (RAG):** Uses a hybrid BM25 + FAISS (all-MiniLM-L6-v2) retrieval pipeline with Reciprocal Rank Fusion (RRF) and metadata boosting.
- **Zero Hallucination:** Employs strict Pydantic parsing and deterministic catalog-ID validation on all LLM outputs to guarantee that *only* real SHL products are recommended.
- **FastAPI Backend:** Fully asynchronous, lightweight API backend optimized for serverless deployments.
- **Evaluation Suite:** Includes automated test runners to evaluate public traces (`tests/test_agent.py`) and API tests (`tests/test_api.py`).

## 🛠️ Architecture

- **Language Model**: Google Gemini 2.5 Flash
- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2` (Local, CPU-optimized)
- **Vector Search**: `faiss-cpu` (IndexFlatIP)
- **Keyword Search**: `rank-bm25` (Okapi BM25)
- **Framework**: `FastAPI`, `Pydantic v2`

## 📦 Quick Start (Local Development)

### 1. Install Dependencies
```bash
# Clone the repository
git clone <your-repo-url>
cd shl-assessment-advisor

# Install dependencies (CPU optimized torch)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### 2. Configure Environment
You must provide a Gemini API Key.
```bash
# Linux/Mac
export GEMINI_API_KEY="your_api_key_here"

# Windows (PowerShell)
$env:GEMINI_API_KEY="your_api_key_here"
```

### 3. Run the Server
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
The API will be available at `http://127.0.0.1:8000`.

## 🧪 Testing and Evaluation

Run the automated API test suite:
```bash
python -m pytest tests/test_api.py -v
```

Run the end-to-end SHL trace evaluation tool (Requires running API):
```bash
python -m tests.test_agent
```
This generates `evaluation_report.json` with Recall@10, schema validation, and behavior probe metrics.

## 🌐 API Reference

### `GET /health`
Verifies that the service is running and indexes are loaded.
```json
{"status": "ok"}
```

### `POST /chat`
Process a conversational turn.
**Request:**
```json
{
  "messages": [
    {"role": "user", "content": "I am hiring a mid-level Java developer."},
    {"role": "assistant", "content": "Does this role require spring boot experience?"},
    {"role": "user", "content": "Yes, heavy spring boot."}
  ]
}
```
**Response:**
```json
{
  "reply": "Based on your requirement for Spring Boot, I recommend the following assessments.",
  "recommendations": [
    {
      "name": "Core Java (Advanced Level) (New)",
      "url": "https://www.shl.com/...",
      "test_type": "K"
    }
  ],
  "end_of_conversation": false
}
```

## ☁️ Deployment

This project is fully containerized and configured for zero-configuration deployment to **Render.com** (Free Tier).

1. Connect your GitHub repository to Render.
2. Select **Blueprint** and point it to the provided `render.yaml`.
3. Add your `GEMINI_API_KEY` under the Render Environment Variables tab.

*Note: The `Dockerfile` pre-downloads the embedding model and builds the FAISS indexes during the build phase to ensure lightning-fast cold starts.*
