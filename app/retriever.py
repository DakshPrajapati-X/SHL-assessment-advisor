"""
Hybrid retrieval engine: BM25 + FAISS + RRF + Metadata Boosting.

- BM25 handles keyword/exact-name matches (critical for tech assessments like "Java", "SQL")
- FAISS handles semantic similarity (critical for vague queries like "safety-focused role")
- RRF fuses both ranking lists without needing score calibration
- Metadata boosting rewards matching job levels and assessment types (never eliminates)
- Indexes are persisted to disk and reloaded on restart for fast cold starts
"""

import os
import pickle
import logging
import numpy as np
from typing import List, Dict, Optional

from rank_bm25 import BM25Okapi
import faiss
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

# Keyword → catalog job_levels mapping for metadata boosting
SENIORITY_MAP: Dict[str, List[str]] = {
    "entry": ["Entry-Level", "Graduate"],
    "junior": ["Entry-Level", "Graduate"],
    "graduate": ["Graduate", "Entry-Level"],
    "intern": ["Entry-Level", "Graduate"],
    "mid": ["Mid-Professional", "Professional Individual Contributor"],
    "mid-level": ["Mid-Professional", "Professional Individual Contributor"],
    "senior": ["Mid-Professional", "Professional Individual Contributor", "Manager"],
    "lead": ["Manager", "Front Line Manager", "Supervisor"],
    "manager": ["Manager", "Front Line Manager", "Supervisor"],
    "supervisor": ["Supervisor", "Front Line Manager"],
    "director": ["Director", "Executive"],
    "executive": ["Director", "Executive"],
    "vp": ["Director", "Executive"],
    "cxo": ["Director", "Executive"],
    "c-level": ["Director", "Executive"],
}

# Keyword → catalog keys mapping for metadata boosting
ASSESSMENT_TYPE_MAP: Dict[str, List[str]] = {
    "personality": ["Personality & Behavior"],
    "behavior": ["Personality & Behavior"],
    "behavioural": ["Personality & Behavior"],
    "cognitive": ["Ability & Aptitude"],
    "reasoning": ["Ability & Aptitude"],
    "aptitude": ["Ability & Aptitude"],
    "numerical": ["Ability & Aptitude"],
    "verbal": ["Ability & Aptitude"],
    "knowledge": ["Knowledge & Skills"],
    "technical": ["Knowledge & Skills"],
    "coding": ["Knowledge & Skills"],
    "programming": ["Knowledge & Skills"],
    "simulation": ["Simulations"],
    "situational": ["Biodata & Situational Judgment"],
    "judgement": ["Biodata & Situational Judgment"],
    "judgment": ["Biodata & Situational Judgment"],
    "sjt": ["Biodata & Situational Judgment"],
    "competency": ["Competencies"],
    "competencies": ["Competencies"],
    "development": ["Development & 360"],
    "safety": ["Personality & Behavior"],
}


class HybridRetriever:
    """
    Hybrid BM25 + FAISS retriever with RRF fusion and metadata boosting.
    Persists indexes to disk for fast cold starts.
    """

    def __init__(self, products: List[dict], persist_dir: str = "data/indexes"):
        self.products = products
        self.persist_dir = persist_dir
        self.enriched_texts = self._build_enriched_texts()

        # Load embedding model
        logger.info("Loading embedding model all-MiniLM-L6-v2...")
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

        # Load or build indexes
        if self._load_indexes():
            logger.info("Loaded existing indexes from disk")
        else:
            logger.info("Building new indexes...")
            self._build_indexes()
            self._save_indexes()
            logger.info("Indexes built and saved")

    def _build_enriched_texts(self) -> List[str]:
        """Build enriched text per product for indexing."""
        texts = []
        for p in self.products:
            keys_str = ", ".join(p.get("keys", []))
            levels_str = ", ".join(p.get("job_levels", []))
            langs = p.get("languages", [])[:5]
            langs_str = ", ".join(langs) if langs else "N/A"
            duration = p.get("duration", "N/A")

            text = (
                f"{p['name']}. {p['description']}. "
                f"Categories: {keys_str}. "
                f"Levels: {levels_str}. "
                f"Languages: {langs_str}. "
                f"Duration: {duration}."
            )
            texts.append(text)
        return texts

    def _build_indexes(self):
        """Build BM25 and FAISS indexes from scratch."""
        # BM25
        tokenized = [text.lower().split() for text in self.enriched_texts]
        self.bm25 = BM25Okapi(tokenized)

        # FAISS
        embeddings = self.model.encode(
            self.enriched_texts,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        self.embeddings = np.array(embeddings, dtype=np.float32)
        dim = self.embeddings.shape[1]
        self.faiss_index = faiss.IndexFlatIP(dim)  # Inner product = cosine for normalized vectors
        self.faiss_index.add(self.embeddings)

    def _save_indexes(self):
        """Persist BM25 and FAISS indexes to disk."""
        os.makedirs(self.persist_dir, exist_ok=True)
        with open(os.path.join(self.persist_dir, "bm25.pkl"), "wb") as f:
            pickle.dump(self.bm25, f)
        faiss.write_index(
            self.faiss_index, os.path.join(self.persist_dir, "faiss.index")
        )
        np.save(os.path.join(self.persist_dir, "embeddings.npy"), self.embeddings)
        # Save product count for staleness check
        with open(os.path.join(self.persist_dir, "meta.pkl"), "wb") as f:
            pickle.dump({"product_count": len(self.products)}, f)

    def _load_indexes(self) -> bool:
        """Load persisted indexes from disk. Returns False if unavailable or stale."""
        paths = {
            "bm25": os.path.join(self.persist_dir, "bm25.pkl"),
            "faiss": os.path.join(self.persist_dir, "faiss.index"),
            "emb": os.path.join(self.persist_dir, "embeddings.npy"),
            "meta": os.path.join(self.persist_dir, "meta.pkl"),
        }
        if not all(os.path.exists(p) for p in paths.values()):
            return False
        try:
            # Check staleness
            with open(paths["meta"], "rb") as f:
                meta = pickle.load(f)
            if meta.get("product_count") != len(self.products):
                logger.info("Index stale (product count changed), rebuilding")
                return False

            with open(paths["bm25"], "rb") as f:
                self.bm25 = pickle.load(f)
            self.faiss_index = faiss.read_index(paths["faiss"])
            self.embeddings = np.load(paths["emb"])
            return True
        except Exception as e:
            logger.warning(f"Failed to load indexes: {e}")
            return False

    def extract_metadata_context(self, messages: List[dict]) -> Dict[str, List[str]]:
        """
        Extract metadata context from conversation using keyword matching.
        Used for metadata boosting (never filtering).
        """
        all_text = " ".join(
            m.get("content", "").lower()
            for m in messages
            if m.get("role") == "user"
        )

        context: Dict[str, List[str]] = {"job_levels": [], "keys": []}

        for keyword, levels in SENIORITY_MAP.items():
            if keyword in all_text:
                context["job_levels"].extend(levels)

        for keyword, keys in ASSESSMENT_TYPE_MAP.items():
            if keyword in all_text:
                context["keys"].extend(keys)

        # Deduplicate
        context["job_levels"] = list(set(context["job_levels"]))
        context["keys"] = list(set(context["keys"]))
        return context

    def search(
        self,
        query: str,
        metadata_context: Optional[Dict[str, List[str]]] = None,
        top_k: int = 15,
    ) -> List[dict]:
        """
        Hybrid search: BM25 top-20 + FAISS top-20 → RRF merge → metadata boost → top-k.
        """
        n_retrieve = 20

        # --- BM25 ---
        tokenized_query = query.lower().split()
        bm25_scores = self.bm25.get_scores(tokenized_query)
        bm25_top = np.argsort(bm25_scores)[::-1][:n_retrieve]

        # --- FAISS ---
        query_emb = self.model.encode(
            [query], normalize_embeddings=True
        ).astype(np.float32)
        faiss_scores, faiss_indices = self.faiss_index.search(query_emb, n_retrieve)
        faiss_top = faiss_indices[0]

        # --- RRF fusion ---
        k = 60  # Standard RRF constant
        rrf_scores: Dict[int, float] = {}

        for rank, idx in enumerate(bm25_top):
            idx = int(idx)
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k + rank + 1)

        for rank, idx in enumerate(faiss_top):
            idx = int(idx)
            if idx >= 0:  # FAISS returns -1 for empty slots
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (k + rank + 1)

        # --- Metadata boosting (multiply, never filter) ---
        if metadata_context:
            for idx in rrf_scores:
                product = self.products[idx]

                if metadata_context.get("job_levels"):
                    if any(
                        jl in product.get("job_levels", [])
                        for jl in metadata_context["job_levels"]
                    ):
                        rrf_scores[idx] *= 1.3

                if metadata_context.get("keys"):
                    if any(
                        key in product.get("keys", [])
                        for key in metadata_context["keys"]
                    ):
                        rrf_scores[idx] *= 1.2

        # --- Sort and return top-k products ---
        ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [self.products[idx] for idx, _score in ranked]
