"""
FruitSense AI - Quality Schemas Module

This module defines Pydantic schemas for fruit quality assessment.
"""

from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field
from datetime import datetime
from enum import Enum


class QualityGrade(str, Enum):
    """Quality grade levels."""
    EXCELLENT = "excellent"
    GOOD = "good"
    FAIR = "fair"
    POOR = "poor"
    ROTTEN = "rotten"
    UNKNOWN = "unknown"


class FreshnessLevel(str, Enum):
    """Freshness levels."""
    EXCELLENT = "excellent"
    FRESH = "fresh"
    PARTIALLY_FRESH = "partially_fresh"
    STALE = "stale"
    ROTTEN = "rotten"
    UNKNOWN = "unknown"


class DefectType(str, Enum):
    """Types of defects."""
    BRUISE = "bruise"
    SPOT = "spot"
    ROT = "rot"
    MOLD = "mold"
    FUNGUS = "fungus"
    BLEMISH = "blemish"
    SCAR = "scar"
    CRACK = "crack"
    SPLIT = "split"
    WRINKLE = "wrinkle"
    SHRIVELING = "shriveling"
    DECAY = "decay"
    SOFTENING = "softening"
    DISCOLORATION = "discoloration"
    UNKNOWN = "unknown"


class DefectInfo(BaseModel):
    """
    Schema for defect information.
    
    Attributes:
        type: Type of defect
        severity: Severity score (0-1)
        area: Area in pixels
        location: Bounding box [x1, y1, x2, y2]
        confidence: Confidence score (0-1)
        metadata: Additional metadata
    """
    
    type: DefectType = Field(..., description="Type of defect")
    severity: float = Field(..., ge=0.0, le=1.0, description="Severity score (0-1)")
    area: float = Field(..., ge=0.0, description="Area in pixels")
    location: Optional[List[int]] = Field(None, description="Bounding box [x1, y1, x2, y2]")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score (0-1)")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    
    class Config:
        json_schema_extra = {
            "example": {
                "type": "bruise",
                "severity": 0.7,
                "area": 450.5,
                "location": [100, 150, 200, 250],
                "confidence": 0.85,
                "metadata": {}
            }
        }


class QualityResult(BaseModel):
    """
    Schema for quality assessment results.
    
    Attributes:
        fruit_name: Name of the fruit
        quality_grade: Overall quality grade
        freshness_level: Freshness level
        quality_score: Quality score (0-1)
        defect_count: Number of defects
        defects: List of detected defects
        confidence: Confidence score (0-1)
        additional_metadata: Additional metadata
        timestamp: Assessment timestamp
    """
    
    fruit_name: Optional[str] = Field(None, description="Name of the fruit")
    quality_grade: QualityGrade = Field(QualityGrade.UNKNOWN, description="Overall quality grade")
    freshness_level: FreshnessLevel = Field(FreshnessLevel.UNKNOWN, description="Freshness level")
    quality_score: float = Field(0.0, ge=0.0, le=1.0, description="Quality score (0-1)")
    defect_count: int = Field(0, description="Number of defects")
    defects: List[DefectInfo] = Field(default_factory=list, description="Detected defects")
    confidence: float = Field(0.0, ge=0.0, le=1.0, description="Confidence score (0-1)")
    additional_metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    timestamp: datetime = Field(default_factory=datetime.now, description="Assessment timestamp")
    
    class Config:
        json_schema_extra = {
            "example": {
                "fruit_name": "apple",
                "quality_grade": "good",
                "freshness_level": "fresh",
                "quality_score": 0.85,
                "defect_count": 1,
                "defects": [
                    {
                        "type": "bruise",
                        "severity": 0.5,
                        "area": 200.0,
                        "confidence": 0.8
                    }
                ],
                "confidence": 0.9,
                "timestamp": "2024-01-01T12:00:00"
            }
        }



