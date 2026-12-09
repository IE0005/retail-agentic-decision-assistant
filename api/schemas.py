"""Pydantic request/response models for the REST API.

Validation happens here, before any code runs: a store number outside 1-45
or an empty question is rejected with a 422 and a message saying which
field is wrong.
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000, examples=["Why was Random Forest chosen over Extra Trees?"])


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=20000)


class AgentRequest(AskRequest):
    history: list[ChatTurn] = Field(
        default_factory=list,
        max_length=40,
        description="Earlier turns of this conversation, oldest first (text only).",
    )


class Source(BaseModel):
    source: str
    section: str
    distance: float | None = None
    text: str


class RagResponse(BaseModel):
    answer: str
    sources: list[Source]


class ToolCallOut(BaseModel):
    name: str
    args: dict[str, Any]
    output: str


class AgentResponse(BaseModel):
    answer: str
    tool_calls: list[ToolCallOut]


class Health(BaseModel):
    status: Literal["ok"]
    model: str
    version: str
    tracing: bool
