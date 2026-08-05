"""
FruitSense AI - RAG Package

This package provides Retrieval-Augmented Generation capabilities
for the FruitSense AI system, including embeddings, retrieval, and database building.
"""

from app.rag.embeddings import EmbeddingManager, EmbeddingModel
from app.rag.retriever import DocumentRetriever, RetrievalResult
from app.rag.build_db import DatabaseBuilder, KnowledgeDocument

__all__ = [
    "EmbeddingManager",
    "EmbeddingModel",
    "DocumentRetriever",
    "RetrievalResult",
    "DatabaseBuilder",
    "KnowledgeDocument",
]

__version__ = "1.0.0"



