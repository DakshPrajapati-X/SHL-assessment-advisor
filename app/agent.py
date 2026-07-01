"""
Agent: Single LLM call per request.

Pipeline: validate → retrieve → prompt → Gemini → parse → validate → respond.

No intent classification. No engine routing. No branching.
The LLM handles all behaviors (clarify, recommend, refine, compare, refuse)
through the system prompt instructions.
"""

import os
import json
import re
import logging
from typing import List, Optional

from google import genai
from google.genai import types as genai_types

from app.models import ChatRequest, ChatResponse, Recommendation
from app.catalog import CatalogStore
from app.retriever import HybridRetriever
from app.prompts import build_system_prompt

logger = logging.getLogger(__name__)

MAX_TURNS = 8


class Agent:
    """
    Stateless conversational agent.
    Each call receives full conversation history and returns the next response.
    """

    def __init__(self, catalog: CatalogStore, retriever: HybridRetriever):
        self.catalog = catalog
        self.retriever = retriever
        api_key = os.environ.get("GEMINI_API_KEY", "")
        if not api_key:
            logger.warning("GEMINI_API_KEY not set — using dummy key for testing")
            api_key = "dummy_key_for_testing"
        self.client = genai.Client(api_key=api_key)
        self.model_name = "gemini-2.5-flash"

    def chat(self, request: ChatRequest) -> ChatResponse:
        """Process a chat request through the full pipeline."""
        messages = [m.model_dump() for m in request.messages]
        turn_number = (
            sum(
                1
                for m in messages
                if m.get("role") == "user"
            ) + 1
        )

        # --- Turn cap ---
        user_msg_count = turn_number - 1
        if user_msg_count >= MAX_TURNS:
            return ChatResponse(
                reply="This conversation has reached its maximum length. Thank you for using the SHL Assessment Advisor.",
                recommendations=[],
                end_of_conversation=True,
            )

        # --- Retrieve (always, every turn) ---
        query = self._build_query(messages)
        metadata_ctx = self.retriever.extract_metadata_context(messages)
        candidates = self.retriever.search(query, metadata_ctx, top_k=15)

        # --- Build prompt ---
        system_prompt = build_system_prompt(candidates, messages, turn_number)
        user_prompt = self._format_conversation(messages)

        # --- Call Gemini ---
        raw_response = self._call_llm(system_prompt, user_prompt)

        # --- Parse and validate ---
        return self._parse_and_validate(raw_response)

    def _build_query(self, messages: list) -> str:
        """
        Build a retrieval query from conversation history.
        Concatenates all user messages, with the latest repeated for emphasis.
        """
        user_msgs = [m["content"] for m in messages if m["role"] == "user"]
        if not user_msgs:
            return ""
        if len(user_msgs) > 1:
            # Weight the latest message more heavily
            return " ".join(user_msgs[:-1]) + " " + user_msgs[-1] + " " + user_msgs[-1]
        return user_msgs[0]

    def _format_conversation(self, messages: list) -> str:
        """Format conversation history as a single text block for the LLM."""
        parts = []
        for msg in messages:
            role_label = "User" if msg["role"] == "user" else "Assistant"
            parts.append(f"{role_label}: {msg['content']}")
        return "\n\n".join(parts)

    def _call_llm(self, system_prompt: str, user_prompt: str) -> str:
        """Call Gemini 2.5 Flash with JSON output mode."""
        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=user_prompt,
                config=genai_types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    response_mime_type="application/json",
                    temperature=0.3,
                    max_output_tokens=2048,
                ),
            )
            return response.text or ""
        except Exception as e:
            logger.error(f"Gemini API error: {e}")
            # Return a safe fallback JSON
            return json.dumps({
                "reply": "I apologize, but I'm experiencing a temporary issue. Could you please try again?",
                "recommendations": [],
                "end_of_conversation": False,
            })

    def _parse_and_validate(self, raw: str) -> ChatResponse:
        """
        Parse LLM JSON output and validate every recommendation against the catalog.
        Strips any hallucinated products. Fixes test_type from catalog data.
        """
        # --- Parse JSON ---
        data = self._extract_json(raw)

        reply = str(data.get("reply", "Could you please rephrase your question?"))
        raw_recs = data.get("recommendations", [])
        end_of_conv = bool(data.get("end_of_conversation", False))

        # --- Validate each recommendation against catalog ---
        validated_recs: List[dict] = []
        seen_names: set = set()

        if isinstance(raw_recs, list):
            for rec in raw_recs:
                if not isinstance(rec, dict):
                    continue
                validated = self.catalog.validate_recommendation(rec)
                if validated and validated["name"] not in seen_names:
                    validated_recs.append(validated)
                    seen_names.add(validated["name"])

        # Cap at 10
        validated_recs = validated_recs[:10]

        recommendations = [Recommendation(**r) for r in validated_recs]

        return ChatResponse(
            reply=reply,
            recommendations=recommendations,
            end_of_conversation=end_of_conv,
        )

    def _extract_json(self, raw: str) -> dict:
        """Extract JSON from LLM output, handling potential formatting issues."""
        if not raw:
            return {}

        # Try direct parse first
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            pass

        # Try extracting JSON object from surrounding text
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass

        # Last resort: return raw text as reply
        logger.warning(f"Could not parse LLM response as JSON: {raw[:200]}")
        return {"reply": raw[:500], "recommendations": [], "end_of_conversation": False}
