"""
FruitSense AI - Request Schemas Module

This module defines Pydantic schemas for validating API requests.
"""

from typing import Optional, List, Dict, Any, Literal
from pydantic import BaseModel, Field, validator, HttpUrl
from datetime import datetime
import base64


class BaseRequest(BaseModel):
    """Base request model with common fields."""
    
    request_id: Optional[str] = Field(None, description="Client-provided request ID")
    timestamp: Optional[datetime] = Field(default_factory=datetime.now, description="Request timestamp")
    
    class Config:
        json_schema_extra = {
            "example": {
                "request_id": "req_123456",
                "timestamp": "2024-01-01T12:00:00",
            }
        }


class AnalysisRequest(BaseRequest):
    """Request model for fruit analysis."""
    
    fruit_name: Optional[str] = Field(None, description="Expected fruit name", max_length=100)
    include_quality: bool = Field(True, description="Include quality assessment")
    include_shelf_life: bool = Field(True, description="Include shelf life prediction")
    include_recommendations: bool = Field(True, description="Include recommendations")
    include_explanations: bool = Field(True, description="Include decision explanations")
    format: Literal["json", "html", "markdown"] = Field("json", description="Response format")
    
    # Image can be provided as URL or base64
    image_url: Optional[HttpUrl] = Field(None, description="URL of the image")
    image_base64: Optional[str] = Field(None, description="Base64 encoded image")
    
    # Additional parameters
    storage_temperature: Optional[float] = Field(None, description="Storage temperature in Celsius")
    storage_humidity: Optional[float] = Field(None, description="Storage humidity percentage")
    market_conditions: Optional[Dict[str, Any]] = Field(None, description="Market conditions")
    
    @validator("image_base64")
    def validate_image_base64(cls, v: Optional[str]) -> Optional[str]:
        """Validate base64 image data."""
        if v:
            # Check if it's valid base64
            try:
                # Remove data URL prefix if present
                if v.startswith("data:image"):
                    v = v.split(",")[1]
                base64.b64decode(v)
                return v
            except Exception:
                raise ValueError("Invalid base64 image data")
        return v
    
    @validator("fruit_name")
    def validate_fruit_name(cls, v: Optional[str]) -> Optional[str]:
        """Validate fruit name."""
        if v:
            v = v.strip().lower()
            if len(v) < 2:
                raise ValueError("Fruit name must be at least 2 characters")
            return v
        return v
    
    class Config:
        json_schema_extra = {
            "example": {
                "fruit_name": "apple",
                "include_quality": True,
                "include_shelf_life": True,
                "include_recommendations": True,
                "include_explanations": True,
                "format": "json",
                "image_url": "https://example.com/apple.jpg",
                "storage_temperature": 4.0,
                "storage_humidity": 85.0,
            }
        }


class ReportRequest(BaseRequest):
    """Request model for report generation."""
    
    fruit_name: str = Field(..., description="Fruit name", min_length=2, max_length=100)
    analysis_data: Optional[Dict[str, Any]] = Field(None, description="Pre-existing analysis data")
    format: Literal["json", "html", "markdown", "pdf"] = Field("json", description="Report format")
    include_explanations: bool = Field(True, description="Include decision explanations")
    include_visualizations: bool = Field(True, description="Include visualizations")
    include_raw_data: bool = Field(False, description="Include raw analysis data")
    
    # Optional image for fresh analysis
    image_url: Optional[HttpUrl] = Field(None, description="URL of the image")
    image_base64: Optional[str] = Field(None, description="Base64 encoded image")
    
    @validator("fruit_name")
    def validate_fruit_name(cls, v: str) -> str:
        """Validate fruit name."""
        v = v.strip().lower()
        if len(v) < 2:
            raise ValueError("Fruit name must be at least 2 characters")
        return v
    
    class Config:
        json_schema_extra = {
            "example": {
                "fruit_name": "banana",
                "format": "html",
                "include_explanations": True,
                "include_visualizations": True,
            }
        }


class RAGRequest(BaseRequest):
    """Request model for RAG operations."""
    
    operation: Literal["search", "add", "delete", "get_knowledge", "clear"] = Field(
        ..., description="RAG operation to perform"
    )
    query: Optional[str] = Field(None, description="Search query", max_length=1000)
    fruit_name: Optional[str] = Field(None, description="Fruit name for knowledge retrieval")
    documents: Optional[List[str]] = Field(None, description="Documents to add")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Document metadata")
    ids: Optional[List[str]] = Field(None, description="Document IDs to delete")
    top_k: int = Field(5, description="Number of results to return", ge=1, le=50)
    
    @validator("query")
    def validate_query(cls, v: Optional[str]) -> Optional[str]:
        """Validate query."""
        if v:
            v = v.strip()
            if len(v) < 1:
                raise ValueError("Query cannot be empty")
        return v
    
    class Config:
        json_schema_extra = {
            "example": {
                "operation": "search",
                "query": "How to store apples?",
                "top_k": 5,
            }
        }


class HealthRequest(BaseRequest):
    """Request model for health checks."""
    
    include_metrics: bool = Field(False, description="Include system metrics")
    include_dependencies: bool = Field(False, description="Include dependency status")
    
    class Config:
        json_schema_extra = {
            "example": {
                "include_metrics": True,
                "include_dependencies": True,
            }
        }


class PaginationRequest(BaseRequest):
    """Request model for paginated endpoints."""
    
    page: int = Field(1, description="Page number", ge=1)
    per_page: int = Field(20, description="Items per page", ge=1, le=100)
    sort_by: Optional[str] = Field(None, description="Sort field")
    sort_desc: bool = Field(False, description="Sort descending")
    
    class Config:
        json_schema_extra = {
            "example": {
                "page": 1,
                "per_page": 20,
                "sort_by": "created_at",
                "sort_desc": True,
            }
        }


class SearchRequest(PaginationRequest):
    """Request model for search endpoints."""
    
    query: str = Field(..., description="Search query", min_length=1, max_length=500)
    filters: Optional[Dict[str, Any]] = Field(None, description="Search filters")
    
    class Config:
        json_schema_extra = {
            "example": {
                "query": "apple quality",
                "page": 1,
                "per_page": 20,
                "filters": {"category": "pome_fruit"},
            }
        }


class FeedbackRequest(BaseRequest):
    """Request model for user feedback."""
    
    execution_id: str = Field(..., description="Execution ID")
    rating: int = Field(..., description="Rating (1-5)", ge=1, le=5)
    comment: Optional[str] = Field(None, description="Feedback comment", max_length=1000)
    category: Optional[str] = Field(None, description="Feedback category")
    
    class Config:
        json_schema_extra = {
            "example": {
                "execution_id": "exec_123456",
                "rating": 5,
                "comment": "Excellent analysis!",
                "category": "accuracy",
            }
        }


class WebSocketRequest(BaseRequest):
    """Request model for WebSocket connections."""
    
    action: Literal["subscribe", "unsubscribe", "analysis"] = Field(
        ..., description="WebSocket action"
    )
    channel: str = Field(..., description="Channel name")
    data: Optional[Dict[str, Any]] = Field(None, description="Action data")
    
    class Config:
        json_schema_extra = {
            "example": {
                "action": "analysis",
                "channel": "analysis_123",
                "data": {
                    "fruit_name": "apple",
                    "image_url": "https://example.com/apple.jpg",
                },
            }
        }


class BatchRequest(BaseRequest):
    """Request model for batch operations."""
    
    requests: List[Dict[str, Any]] = Field(..., description="List of requests", min_items=1, max_items=100)
    parallel: bool = Field(True, description="Process requests in parallel")
    
    class Config:
        json_schema_extra = {
            "example": {
                "requests": [
                    {"fruit_name": "apple", "image_url": "https://example.com/apple1.jpg"},
                    {"fruit_name": "banana", "image_url": "https://example.com/banana1.jpg"},
                ],
                "parallel": True,
            }
        }



