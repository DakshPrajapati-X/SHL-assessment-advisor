FROM python:3.11-slim

WORKDIR /app

# Install CPU-only torch first (avoids pulling 2GB CUDA torch)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Install remaining dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Pre-download embedding model at build time (not at cold start)
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Pre-build FAISS + BM25 indexes at build time
RUN python -c "\
from app.catalog import CatalogStore; \
from app.retriever import HybridRetriever; \
c = CatalogStore('data/shl_product_catalog.json'); \
HybridRetriever(c.products, 'data/indexes')"

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
