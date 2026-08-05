"""
FruitSense AI - RAG Schemas Module

This module defines Pydantic schemas for RAG (Retrieval-Augmented Generation) operations.
"""

from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field
from datetime import datetime


class DocumentChunk(BaseModel):
    """
    Schema for a document chunk.
    
    Attributes:
        id: Document chunk ID
        text: Document text
        metadata: Document metadata
        embedding: Optional embedding vector
        chunk_index: Index of this chunk
        total_chunks: Total number of chunks
    """
    
    id: Optional[str] = Field(None, description="Document chunk ID")
    text: str = Field(..., description="Document text")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Document metadata")
    embedding: Optional[List[float]] = Field(None, description="Embedding vector")
    chunk_index: Optional[int] = Field(None, description="Index of this chunk")
    total_chunks: Optional[int] = Field(None, description="Total number of chunks")
    
    class Config:
        json_schema_extra = {
            "example": {
                "id": "doc_123_chunk_0",
                "text": "Apples are a type of fruit that grow on trees. They are one of the most widely cultivated fruits in the world.",
                "metadata": {
                    "fruit_name": "apple",
                    "source": "wikipedia",
                    "category": "pome_fruit"
                },
                "chunk_index": 0,
                "total_chunks": 3
            }
        }


class SearchResult(BaseModel):
    """
    Schema for a search result.
    
    Attributes:
        document: Document text
        metadata: Document metadata
        score: Relevance score (0-1)
        relevance: Relevance score alias (for backward compatibility)
        index: Index in results
    """
    
    document: str = Field(..., description="Document text")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Document metadata")
    score: float = Field(..., ge=0.0, le=1.0, description="Relevance score (0-1)")
    relevance: Optional[float] = Field(None, ge=0.0, le=1.0, description="Relevance score alias")
    index: int = Field(0, description="Index in results")
    
    class Config:
        json_schema_extra = {
            "example": {
                "document": "Apples should be stored in a cool, dark place with good air circulation. They can be kept for up to 30 days under optimal conditions.",
                "metadata": {
                    "fruit_name": "apple",
                    "source": "storage_guide",
                    "category": "pome_fruit"
                },
                "score": 0.95,
                "relevance": 0.95,
                "index": 0
            }
        }


class RAGResult(BaseModel):
    """
    Schema for RAG operation results.
    
    Attributes:
        operation: Operation performed
        results: Search results
        count: Number of results
        total_documents: Total documents in collection
        message: Status message
        query: Original query
        confidence: Confidence score (0-1)
        timestamp: Operation timestamp
    """
    
    operation: str = Field(..., description="Operation performed")
    results: Optional[List[SearchResult]] = Field(None, description="Search results")
    count: int = Field(0, description="Number of results")
    total_documents: Optional[int] = Field(None, description="Total documents in collection")
    message: Optional[str] = Field(None, description="Status message")
    query: Optional[str] = Field(None, description="Original query")
    confidence: float = Field(0.0, ge=0.0, le=1.0, description="Confidence score (0-1)")
    timestamp: datetime = Field(default_factory=datetime.now, description="Operation timestamp")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    
    class Config:
        json_schema_extra = {
            "example": {
                "operation": "search",
                "results": [
                    {
                        "document": "Apple storage tips: Store at 4°C with 85% humidity...",
                        "metadata": {"fruit_name": "apple", "source": "storage_guide"},
                        "score": 0.95,
                        "relevance": 0.95,
                        "index": 0
                    },
                    {
                        "document": "Apples are rich in fiber and vitamin C...",
                        "metadata": {"fruit_name": "apple", "source": "nutrition_guide"},
                        "score": 0.87,
                        "relevance": 0.87,
                        "index": 1
                    }
                ],
                "count": 2,
                "total_documents": 100,
                "message": "Search completed successfully",
                "query": "How to store apples?",
                "confidence": 0.85,
                "timestamp": "2024-01-01T12:00:00",
                "metadata": {
                    "search_time_ms": 45.2,
                    "collection": "fruit_knowledge"
                }
            }
        }



