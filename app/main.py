"""
FastAPI application — two endpoints, startup index loading.

GET  /health  →  {"status": "ok"}
POST /chat    →  ChatResponse (reply, recommendations, end_of_conversation)
"""

import os
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.models import ChatRequest, ChatResponse
from app.catalog import CatalogStore
from app.retriever import HybridRetriever
from app.agent import Agent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# Global agent instance — initialized at startup
agent: Agent = None


def _resolve_path(*parts) -> str:
    """Resolve a path relative to this file's parent (project root)."""
    base = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(base, "..", *parts))


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load catalog and build/load indexes at startup."""
    global agent

    catalog_path = _resolve_path("data", "shl_product_catalog.json")
    persist_dir = _resolve_path("data", "indexes")

    logger.info(f"Loading catalog from {catalog_path}")
    catalog = CatalogStore(catalog_path)
    logger.info(f"Loaded {len(catalog.products)} products")

    logger.info("Initializing retriever (this may take a moment on first run)...")
    retriever = HybridRetriever(catalog.products, persist_dir=persist_dir)
    logger.info("Retriever ready")

    agent = Agent(catalog, retriever)
    logger.info("Agent ready — service is live")

    yield


app = FastAPI(
    title="SHL Assessment Advisor",
    description="Conversational agent for SHL assessment recommendations",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    """Readiness check. Returns 200 with {"status": "ok"}."""
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Stateless chat endpoint. Receives full conversation history,
    returns the next agent reply with optional recommendations.
    """
    return agent.chat(request)
