"""
FruitSense AI - Response Schemas Module

This module defines Pydantic schemas for serializing API responses.
"""

from typing import Optional, List, Dict, Any, Union, Literal
from pydantic import BaseModel, Field, validator
from datetime import datetime
from enum import Enum


class BaseResponse(BaseModel):
    """Base response model with common fields."""
    
    success: bool = Field(..., description="Whether the request succeeded")
    request_id: Optional[str] = Field(None, description="Request ID")
    timestamp: datetime = Field(default_factory=datetime.now, description="Response timestamp")
    version: str = Field("1.0.0", description="API version")
    
    class Config:
        json_schema_extra = {
            "example": {
                "success": True,
                "request_id": "req_123456",
                "timestamp": "2024-01-01T12:00:00",
                "version": "1.0.0",
            }
        }


class ErrorResponse(BaseResponse):
    """Error response model."""
    
    success: bool = Field(False, description="Always False for errors")
    error_code: str = Field(..., description="Error code")
    error_message: str = Field(..., description="Error message")
    error_details: Optional[Dict[str, Any]] = Field(None, description="Error details")
    
    class Config:
        json_schema_extra = {
            "example": {
                "success": False,
                "request_id": "req_123456",
                "timestamp": "2024-01-01T12:00:00",
                "version": "1.0.0",
                "error_code": "VALIDATION_ERROR",
                "error_message": "Invalid fruit name",
                "error_details": {"field": "fruit_name", "reason": "Name too short"},
            }
        }


class PaginatedResponse(BaseResponse):
    """Paginated response model."""
    
    data: List[Dict[str, Any]] = Field(..., description="Data items")
    total: int = Field(..., description="Total number of items")
    page: int = Field(..., description="Current page")
    per_page: int = Field(..., description="Items per page")
    total_pages: int = Field(..., description="Total number of pages")
    has_next: bool = Field(..., description="Whether there is a next page")
    has_previous: bool = Field(..., description="Whether there is a previous page")
    
    class Config:
        json_schema_extra = {
            "example": {
                "success": True,
                "request_id": "req_123456",
                "timestamp": "2024-01-01T12:00:00",
                "version": "1.0.0",
                "data": [{"id": 1, "name": "Apple"}],
                "total": 100,
                "page": 1,
                "per_page": 20,
                "total_pages": 5,
                "has_next": True,
                "has_previous": False,
            }
        }


class HealthResponse(BaseResponse):
    """Health check response."""
    
    status: Literal["healthy", "degraded", "unhealthy"] = Field(..., description="Service status")
    service: str = Field("FruitSense AI", description="Service name")
    uptime_seconds: Optional[float] = Field(None, description="Service uptime in seconds")
    dependencies: Optional[Dict[str, bool]] = Field(None, description="Dependency status")
    metrics: Optional[Dict[str, Any]] = Field(None, description="System metrics")
    version: str = Field("1.0.0", description="Service version")
    
    class Config:
        json_schema_extra = {
            "example": {
                "success": True,
                "request_id": "req_123456",
                "timestamp": "2024-01-01T12:00:00",
                "version": "1.0.0",
                "status": "healthy",
                "service": "FruitSense AI",
                "uptime_seconds": 3600.0,
                "dependencies": {
                    "database": True,
                    "chromadb": True,
                    "model": True,
                },
            }
        }


class AnalysisResponse(BaseResponse):
    """Fruit analysis response."""
    
    fruit_name: str = Field(..., description="Detected fruit name")
    confidence: float = Field(..., description="Overall confidence score", ge=0, le=1)
    summary: str = Field(..., description="Analysis summary")
    
    # Analysis results
    detection: Optional[Dict[str, Any]] = Field(None, description="Detection results")
    quality: Optional[Dict[str, Any]] = Field(None, description="Quality assessment")
    shelf_life: Optional[Dict[str, Any]] = Field(None, description="Shelf life prediction")
    recommendations: Optional[Dict[str, Any]] = Field(None, description="Recommendations")
    explanations: Optional[List[Dict[str, Any]]] = Field(None, description="Decision explanations")
    
    # Report data
    report: Optional[Dict[str, Any]] = Field(None, description="Generated report")
    report_url: Optional[str] = Field(None, description="Report download URL")
    
    # Metadata
    execution_time_ms: float = Field(..., description="Execution time in milliseconds")
    execution_id: str = Field(..., description="Execution ID")
    
    class Config:
        json_schema_extra = {
            "example": {
                "success": True,
                "request_id": "req_123456",
                "timestamp": "2024-01-01T12:00:00",
                "version": "1.0.0",
                "fruit_name": "apple",
                "confidence": 0.95,
                "summary": "Fresh, high-quality apple with good shelf life",
                "detection": {"num_fruits": 1, "detected_fruits": ["apple"]},
                "quality": {"grade": "excellent", "score": 0.95},
                "shelf_life": {"estimated_days": 14, "confidence": 0.85},
                "recommendations": {"storage": "Refrigerate at 4°C"},
                "execution_time_ms": 234.5,
                "execution_id": "exec_123456",
            }
        }


class ReportResponse(BaseResponse):
    """Report generation response."""
    
    report_id: str = Field(..., description="Report ID")
    fruit_name: str = Field(..., description="Fruit name")
    format: str = Field(..., description="Report format")
    size_bytes: int = Field(..., description="Report size in bytes")
    content: Optional[Any] = Field(None, description="Report content")
    download_url: str = Field(..., description="Report download URL")
    expires_at: Optional[datetime] = Field(None, description="URL expiration time")
    
    class Config:
        json_schema_extra = {
            "example": {
                "success": True,
                "request_id": "req_123456",
                "timestamp": "2024-01-01T12:00:00",
                "version": "1.0.0",
                "report_id": "report_123456",
                "fruit_name": "apple",
                "format": "json",
                "size_bytes": 4096,
                "download_url": "/api/v1/reports/report_123456/download",
            }
        }


class RAGResponse(BaseResponse):
    """RAG operation response."""
    
    operation: str = Field(..., description="Operation performed")
    results: Optional[List[Dict[str, Any]]] = Field(None, description="Search results")
    count: int = Field(0, description="Number of results")
    total_documents: Optional[int] = Field(None, description="Total documents in collection")
    message: Optional[str] = Field(None, description="Status message")
    
    class Config:
        json_schema_extra = {
            "example": {
                "success": True,
                "request_id": "req_123456",
                "timestamp": "2024-01-01T12:00:00",
                "version": "1.0.0",
                "operation": "search",
                "results": [
                    {"document": "Apple storage tips", "score": 0.95},
                    {"document": "Apple quality indicators", "score": 0.87},
                ],
                "count": 2,
                "total_documents": 100,
            }
        }


class DetectionResponse(BaseResponse):
    """Fruit detection response."""
    
    detections: List[Dict[str, Any]] = Field(..., description="Detected fruits")
    num_detections: int = Field(..., description="Number of detections")
    inference_time_ms: float = Field(..., description="Inference time in milliseconds")
    
    class Config:
        json_schema_extra = {
            "example": {
                "success": True,
                "request_id": "req_123456",
                "timestamp": "2024-01-01T12:00:00",
                "version": "1.0.0",
                "detections": [
                    {
                        "fruit_name": "apple",
                        "confidence": 0.95,
                        "bounding_box": [100, 100, 200, 200],
                    }
                ],
                "num_detections": 1,
                "inference_time_ms": 45.2,
            }
        }


class QualityResponse(BaseResponse):
    """Quality assessment response."""
    
    fruit_name: str = Field(..., description="Fruit name")
    quality_grade: str = Field(..., description="Quality grade")
    freshness_level: str = Field(..., description="Freshness level")
    quality_score: float = Field(..., description="Quality score", ge=0, le=1)
    defects: List[Dict[str, Any]] = Field(default_factory=list, description="Detected defects")
    confidence: float = Field(..., description="Confidence score", ge=0, le=1)
    
    class Config:
        json_schema_extra = {
            "example": {
                "success": True,
                "request_id": "req_123456",
                "timestamp": "2024-01-01T12:00:00",
                "version": "1.0.0",
                "fruit_name": "apple",
                "quality_grade": "excellent",
                "freshness_level": "fresh",
                "quality_score": 0.95,
                "defects": [],
                "confidence": 0.92,
            }
        }


class ShelfLifeResponse(BaseResponse):
    """Shelf life prediction response."""
    
    fruit_name: str = Field(..., description="Fruit name")
    estimated_days: float = Field(..., description="Estimated shelf life in days")
    min_days: float = Field(..., description="Minimum shelf life in days")
    max_days: float = Field(..., description="Maximum shelf life in days")
    confidence: float = Field(..., description="Confidence score", ge=0, le=1)
    storage_recommendation: str = Field(..., description="Storage recommendation")
    factors: Dict[str, Any] = Field(default_factory=dict, description="Influencing factors")
    
    class Config:
        json_schema_extra = {
            "example": {
                "success": True,
                "request_id": "req_123456",
                "timestamp": "2024-01-01T12:00:00",
                "version": "1.0.0",
                "fruit_name": "apple",
                "estimated_days": 14.0,
                "min_days": 10.0,
                "max_days": 18.0,
                "confidence": 0.85,
                "storage_recommendation": "Refrigerate at 4°C with 85% humidity",
                "factors": {"temperature": 4.0, "humidity": 85.0},
            }
        }


class RecommendationResponse(BaseResponse):
    """Recommendation response."""
    
    fruit_name: str = Field(..., description="Fruit name")
    storage: Dict[str, Any] = Field(..., description="Storage recommendations")
    selling: Dict[str, Any] = Field(..., description="Selling recommendations")
    priority: str = Field(..., description="Priority level")
    summary: str = Field(..., description="Recommendation summary")
    confidence: float = Field(..., description="Confidence score", ge=0, le=1)
    
    class Config:
        json_schema_extra = {
            "example": {
                "success": True,
                "request_id": "req_123456",
                "timestamp": "2024-01-01T12:00:00",
                "version": "1.0.0",
                "fruit_name": "apple",
                "storage": {
                    "temperature": 4.0,
                    "humidity": 85.0,
                    "duration_days": 14,
                },
                "selling": {
                    "price": 1.99,
                    "urgency": "low",
                    "strategy": "Standard pricing",
                },
                "priority": "medium",
                "summary": "Store refrigerated, sell within 14 days",
                "confidence": 0.85,
            }
        }


class FeedbackResponse(BaseResponse):
    """User feedback response."""
    
    feedback_id: str = Field(..., description="Feedback ID")
    execution_id: str = Field(..., description="Execution ID")
    rating: int = Field(..., description="Rating", ge=1, le=5)
    comment: Optional[str] = Field(None, description="Feedback comment")
    received_at: datetime = Field(default_factory=datetime.now, description="Received timestamp")
    
    class Config:
        json_schema_extra = {
            "example": {
                "success": True,
                "request_id": "req_123456",
                "timestamp": "2024-01-01T12:00:00",
                "version": "1.0.0",
                "feedback_id": "fb_123456",
                "execution_id": "exec_123456",
                "rating": 5,
                "comment": "Excellent analysis!",
                "received_at": "2024-01-01T12:00:00",
            }
        }


class BatchResponse(BaseResponse):
    """Batch operation response."""
    
    results: List[Dict[str, Any]] = Field(..., description="Individual results")
    total: int = Field(..., description="Total operations")
    successful: int = Field(..., description="Successful operations")
    failed: int = Field(..., description="Failed operations")
    
    class Config:
        json_schema_extra = {
            "example": {
                "success": True,
                "request_id": "req_123456",
                "timestamp": "2024-01-01T12:00:00",
                "version": "1.0.0",
                "results": [
                    {"fruit_name": "apple", "success": True},
                    {"fruit_name": "banana", "success": True},
                ],
                "total": 2,
                "successful": 2,
                "failed": 0,
            }
        }


class WebSocketResponse(BaseResponse):
    """WebSocket message response."""
    
    channel: str = Field(..., description="Channel name")
    message_type: str = Field(..., description="Message type")
    data: Dict[str, Any] = Field(..., description="Message data")
    
    class Config:
        json_schema_extra = {
            "example": {
                "success": True,
                "request_id": "req_123456",
                "timestamp": "2024-01-01T12:00:00",
                "version": "1.0.0",
                "channel": "analysis_123",
                "message_type": "progress",
                "data": {
                    "step": "detection",
                    "progress": 0.5,
                },
            }
        }


class SupportedFruitsResponse(BaseResponse):
    """Supported fruits response."""
    
    fruits: List[str] = Field(..., description="List of supported fruits")
    count: int = Field(..., description="Number of supported fruits")
    categories: Optional[Dict[str, List[str]]] = Field(None, description="Fruits by category")
    
    class Config:
        json_schema_extra = {
            "example": {
                "success": True,
                "request_id": "req_123456",
                "timestamp": "2024-01-01T12:00:00",
                "version": "1.0.0",
                "fruits": ["apple", "banana", "orange", "strawberry"],
                "count": 4,
                "categories": {
                    "pome_fruit": ["apple"],
                    "tropical": ["banana"],
                    "citrus": ["orange"],
                    "berry": ["strawberry"],
                },
            }
        }


class MetricsResponse(BaseResponse):
    """System metrics response."""
    
    timestamp: datetime = Field(..., description="Metrics timestamp")
    system: Dict[str, Any] = Field(..., description="System metrics")
    application: Dict[str, Any] = Field(..., description="Application metrics")
    
    class Config:
        json_schema_extra = {
            "example": {
                "success": True,
                "request_id": "req_123456",
                "timestamp": "2024-01-01T12:00:00",
                "version": "1.0.0",
                "system": {
                    "cpu_percent": 25.5,
                    "memory_percent": 60.2,
                    "disk_percent": 45.8,
                },
                "application": {
                    "total_executions": 1000,
                    "success_rate": 95.5,
                    "avg_response_time_ms": 234.5,
                },
            }
        }



