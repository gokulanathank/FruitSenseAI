"""
FruitSense AI - LLM Module

This package provides LLM (Large Language Model) integration for the
FruitSense AI system, including Google Gemini API client,
prompt management, and response parsing.
"""

from app.llm.gemini_client import (
    GeminiClient,
    GeminiConfig,
    GeminiModel,
)

from app.llm.prompts import (
    PromptManager,
    PromptTemplate,
    PromptType,
)

from app.llm.response_parser import (
    ResponseParser,
)

__all__ = [
    "GeminiClient",
    "GeminiConfig",
    "GeminiModel",
    "PromptManager",
    "PromptTemplate",
    "PromptType",
    "ResponseParser",
]

__version__ = "1.0.0"



