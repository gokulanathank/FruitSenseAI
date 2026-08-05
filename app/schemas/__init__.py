"""
FruitSense AI - Schemas Package

This package provides Pydantic schemas for request/response validation
and serialization throughout the FruitSense AI system.
"""

# Detection schemas
from app.schemas.detection import (
    DetectionResult,
    DetectedFruit,
)

# Quality schemas
from app.schemas.quality import (
    QualityGrade,
    FreshnessLevel,
    DefectType,
    QualityResult,
    DefectInfo,
)

# Shelf life schemas
from app.schemas.shelf_life import (
    ShelfLifeResult,
    StorageCondition,
    ShelfLifeFactors,
)

# Recommendation schemas
from app.schemas.recommendation import (
    RecommendationResult,
    StorageRecommendation,
    SellingRecommendation,
    PricingStrategy,
)

# Report schemas
from app.schemas.report import (
    ReportResult,
    ReportSection,
    AnalysisSummary,
    DecisionExplanation,
    VisualData,
    ReportFormat,
)

# RAG schemas
from app.schemas.rag import (
    RAGResult,
    DocumentChunk,
    SearchResult,
)

# Request schemas
from app.schemas.request import (
    AnalysisRequest,
    ReportRequest,
    RAGRequest,
    HealthRequest,
    BaseRequest,
)

# Response schemas
from app.schemas.response import (
    AnalysisResponse,
    ReportResponse,
    RAGResponse,
    HealthResponse,
    ErrorResponse,
    BaseResponse,
    PaginatedResponse,
)

__all__ = [
    # Detection
    "DetectionResult",
    "DetectedFruit",
    
    # Quality
    "QualityGrade",
    "FreshnessLevel",
    "DefectType",
    "QualityResult",
    "DefectInfo",
    
    # Shelf Life
    "ShelfLifeResult",
    "StorageCondition",
    "ShelfLifeFactors",
    
    # Recommendations
    "RecommendationResult",
    "StorageRecommendation",
    "SellingRecommendation",
    "PricingStrategy",
    
    # Report
    "ReportResult",
    "ReportSection",
    "AnalysisSummary",
    "DecisionExplanation",
    "VisualData",
    "ReportFormat",
    
    # RAG
    "RAGResult",
    "DocumentChunk",
    "SearchResult",
    
    # Request
    "AnalysisRequest",
    "ReportRequest",
    "RAGRequest",
    "HealthRequest",
    "BaseRequest",
    
    # Response
    "AnalysisResponse",
    "ReportResponse",
    "RAGResponse",
    "HealthResponse",
    "ErrorResponse",
    "BaseResponse",
    "PaginatedResponse",
]

__version__ = "1.0.0"



