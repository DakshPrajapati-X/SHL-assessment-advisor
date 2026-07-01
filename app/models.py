"""Pydantic schemas for the SHL Assessment Advisor API."""

from pydantic import BaseModel, Field
from typing import List


class Message(BaseModel):
    """A single message in the conversation history."""
    role: str
    content: str


class ChatRequest(BaseModel):
    """Request body for POST /chat."""
    messages: List[Message]


class Recommendation(BaseModel):
    """A single assessment recommendation."""
    name: str
    url: str
    test_type: str


class ChatResponse(BaseModel):
    """Response body for POST /chat. Schema is non-negotiable."""
    reply: str
    recommendations: List[Recommendation] = Field(default_factory=list)
    end_of_conversation: bool = False
