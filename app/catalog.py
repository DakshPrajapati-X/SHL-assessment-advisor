"""
Catalog loader, cleaner, normalizer, and lookup index.

Handles:
- Loading JSON with control character tolerance
- Fixing known data corruptions (e.g., newline in product names)
- Deriving test_type codes from catalog 'keys' field
- Building name/URL/abbreviation indexes for fast lookup
- Fuzzy matching for comparison and refinement requests
"""

import json
import re
import os
from typing import Dict, List, Optional
from difflib import SequenceMatcher


# Catalog 'keys' → single-letter test_type codes (derived from conversation traces)
KEYS_TO_CODE: Dict[str, str] = {
    "Knowledge & Skills": "K",
    "Personality & Behavior": "P",
    "Ability & Aptitude": "A",
    "Biodata & Situational Judgment": "B",
    "Simulations": "S",
    "Competencies": "C",
    "Development & 360": "D",
    "Assessment Exercises": "E",
}


def clean_text(text: str) -> str:
    """Remove control characters and normalize whitespace."""
    text = re.sub(r"[\n\r\t]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def derive_test_type(keys: List[str]) -> str:
    """Derive comma-separated test_type code from catalog keys list."""
    codes = [KEYS_TO_CODE[k] for k in keys if k in KEYS_TO_CODE]
    return ",".join(codes) if codes else "K"


def normalize_name(name: str) -> str:
    """Normalize a product name for matching: lowercase, collapse whitespace."""
    name = name.lower().strip()
    # Normalize dashes and en-dashes to regular hyphen
    name = name.replace("\u2013", "-").replace("\u2014", "-")
    name = re.sub(r"\s+", " ", name)
    return name


class CatalogStore:
    """
    In-memory catalog index. Loads once at startup, provides:
    - Fast exact/fuzzy name lookup
    - URL validation
    - test_type derivation
    - Recommendation validation
    """

    def __init__(self, catalog_path: str):
        self.products: List[dict] = []
        self.name_to_product: Dict[str, dict] = {}
        self.url_to_product: Dict[str, dict] = {}
        self.normalized_names: Dict[str, dict] = {}
        self.abbreviations: Dict[str, dict] = {}
        self._load(catalog_path)

    def _load(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            raw = json.loads(f.read(), strict=False)

        for item in raw:
            product = self._clean_product(item)
            self.products.append(product)
            self.name_to_product[product["name"]] = product
            self.url_to_product[product["url"]] = product

            # Normalized name index
            norm = normalize_name(product["name"])
            self.normalized_names[norm] = product

            # Abbreviation index — extract uppercase acronyms from name
            # Matches: OPQ32r, DSI, GSA, G+, SVAR, HIPAA, etc.
            abbrevs = re.findall(r"\b[A-Z][A-Z0-9+]+r?\b", product["name"])
            for abbr in abbrevs:
                self.abbreviations[abbr.lower()] = product

    def _clean_product(self, item: dict) -> dict:
        """Clean a raw catalog product and derive computed fields."""
        name = clean_text(item.get("name", ""))

        # Fix known corruption: "Microsoft \n 365 (New)" → "Microsoft Excel 365 (New)"
        if "Microsoft" in name and "365" in name and "excel" in item.get("link", "").lower():
            if "Excel" not in name:
                name = re.sub(r"Microsoft\s+365", "Microsoft Excel 365", name)

        return {
            "name": name,
            "url": item.get("link", ""),
            "description": clean_text(item.get("description", "")),
            "keys": item.get("keys", []),
            "test_type": derive_test_type(item.get("keys", [])),
            "job_levels": item.get("job_levels", []),
            "languages": item.get("languages", []),
            "duration": clean_text(item.get("duration", "")) or "N/A",
            "adaptive": item.get("adaptive", "no"),
        }

    def lookup(self, query: str) -> Optional[dict]:
        """
        Look up a product by name with multi-strategy matching.
        Priority: exact → normalized → abbreviation → fuzzy → substring
        """
        if not query:
            return None

        # 1. Exact match
        if query in self.name_to_product:
            return self.name_to_product[query]

        # 2. Normalized match
        norm = normalize_name(query)
        if norm in self.normalized_names:
            return self.normalized_names[norm]

        # 3. Abbreviation match
        query_lower = query.lower().strip()
        if query_lower in self.abbreviations:
            return self.abbreviations[query_lower]

        # 4. Fuzzy match (SequenceMatcher, threshold ≥ 0.75)
        best_match = None
        best_score = 0.0
        for name, product in self.name_to_product.items():
            score = SequenceMatcher(None, query.lower(), name.lower()).ratio()
            if score > best_score:
                best_score = score
                best_match = product
        if best_score >= 0.75:
            return best_match

        # 5. Substring match
        for name, product in self.name_to_product.items():
            if query_lower in name.lower() or name.lower() in query_lower:
                return product

        return None

    def validate_recommendation(self, rec: dict) -> Optional[dict]:
        """
        Validate a recommendation dict against the catalog.
        Returns canonical catalog data if found, None if hallucinated.
        """
        product = self.lookup(rec.get("name", ""))
        if product:
            return {
                "name": product["name"],
                "url": product["url"],
                "test_type": product["test_type"],
            }

        # Fallback: try matching by URL
        url = rec.get("url", "")
        if url in self.url_to_product:
            product = self.url_to_product[url]
            return {
                "name": product["name"],
                "url": product["url"],
                "test_type": product["test_type"],
            }

        return None
