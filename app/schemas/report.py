"""
FruitSense AI - Report Schemas Module

This module defines Pydantic schemas for report generation.
"""

from typing import Optional, List, Dict, Any, Union
from pydantic import BaseModel, Field
from datetime import datetime
from enum import Enum


class ReportFormat(str, Enum):
    """Report format options."""
    JSON = "json"
    HTML = "html"
    MARKDOWN = "markdown"
    PDF = "pdf"


class ReportSection(BaseModel):
    """
    Schema for a report section.
    
    Attributes:
        title: Section title
        content: Section content
        order: Section order
        section_type: Type of section
    """
    
    title: str = Field(..., description="Section title")
    content: Dict[str, Any] = Field(..., description="Section content")
    order: int = Field(0, description="Section order")
    section_type: str = Field("", description="Type of section")
    
    class Config:
        json_schema_extra = {
            "example": {
                "title": "Quality Assessment",
                "content": {"grade": "excellent", "score": 0.95},
                "order": 1,
                "section_type": "quality"
            }
        }


class AnalysisSummary(BaseModel):
    """
    Schema for analysis summary.
    
    Attributes:
        fruit_name: Name of the fruit
        quality_grade: Quality grade
        freshness_level: Freshness level
        quality_score: Quality score (0-1)
        estimated_shelf_life_days: Estimated shelf life in days
        confidence: Confidence score (0-1)
        status: Overall status
        key_findings: List of key findings
        key_recommendations: List of key recommendations
        summary_text: Summary text
    """
    
    fruit_name: str = Field(..., description="Name of the fruit")
    quality_grade: str = Field("unknown", description="Quality grade")
    freshness_level: str = Field("unknown", description="Freshness level")
    quality_score: float = Field(0.0, ge=0.0, le=1.0, description="Quality score (0-1)")
    estimated_shelf_life_days: float = Field(0.0, description="Estimated shelf life in days")
    confidence: float = Field(0.0, ge=0.0, le=1.0, description="Confidence score (0-1)")
    status: str = Field("unknown", description="Overall status")
    key_findings: List[str] = Field(default_factory=list, description="Key findings")
    key_recommendations: List[str] = Field(default_factory=list, description="Key recommendations")
    summary_text: str = Field("", description="Summary text")
    
    class Config:
        json_schema_extra = {
            "example": {
                "fruit_name": "apple",
                "quality_grade": "excellent",
                "freshness_level": "fresh",
                "quality_score": 0.95,
                "estimated_shelf_life_days": 14.0,
                "confidence": 0.85,
                "status": "excellent",
                "key_findings": [
                    "Fresh, high-quality apple",
                    "No visible defects detected",
                    "Good color and texture"
                ],
                "key_recommendations": [
                    "Store in refrigerator",
                    "Consume within 14 days"
                ],
                "summary_text": "The apple is fresh and high quality with good shelf life potential"
            }
        }


class DecisionExplanation(BaseModel):
    """
    Schema for AI decision explanations.
    
    Attributes:
        agent: Agent name
        decision: Decision made
        explanation: Explanation text
        confidence: Confidence score (0-1)
        factors: List of factors considered
    """
    
    agent: str = Field(..., description="Agent name")
    decision: str = Field(..., description="Decision made")
    explanation: str = Field(..., description="Explanation text")
    confidence: float = Field(0.0, ge=0.0, le=1.0, description="Confidence score (0-1)")
    factors: List[str] = Field(default_factory=list, description="Factors considered")
    
    class Config:
        json_schema_extra = {
            "example": {
                "agent": "quality",
                "decision": "Quality Grade: Excellent",
                "explanation": "The fruit shows no visible defects, has vibrant color, and appears fresh",
                "confidence": 0.95,
                "factors": [
                    "Color analysis",
                    "Texture analysis",
                    "Defect detection",
                    "Freshness indicators"
                ]
            }
        }


class VisualData(BaseModel):
    """
    Schema for visualization data.
    
    Attributes:
        type: Visualization type
        data: Visualization data
        description: Visualization description
    """
    
    type: str = Field(..., description="Visualization type")
    data: Dict[str, Any] = Field(..., description="Visualization data")
    description: str = Field("", description="Visualization description")
    
    class Config:
        json_schema_extra = {
            "example": {
                "type": "quality_score",
                "data": {"score": 0.95, "grade": "excellent"},
                "description": "Quality Score Visualization"
            }
        }


class ReportResult(BaseModel):
    """
    Schema for complete report results.
    
    Attributes:
        id: Report ID
        title: Report title
        fruit_name: Name of the fruit
        format: Report format
        content: Report content
        summary: Analysis summary
        sections: Report sections
        explanations: Decision explanations
        visualizations: Visualizations
        metadata: Report metadata
        size_bytes: Report size in bytes
        checksum: Report checksum
        is_archived: Whether report is archived
        download_count: Number of downloads
        created_at: Creation timestamp
        updated_at: Last update timestamp
    """
    
    id: Optional[str] = Field(None, description="Report ID")
    title: str = Field("", description="Report title")
    fruit_name: Optional[str] = Field(None, description="Name of the fruit")
    format: ReportFormat = Field(ReportFormat.JSON, description="Report format")
    content: Optional[Union[str, Dict[str, Any]]] = Field(None, description="Report content")
    summary: Optional[AnalysisSummary] = Field(None, description="Analysis summary")
    sections: List[ReportSection] = Field(default_factory=list, description="Report sections")
    explanations: List[DecisionExplanation] = Field(default_factory=list, description="Decision explanations")
    visualizations: List[VisualData] = Field(default_factory=list, description="Visualizations")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Report metadata")
    size_bytes: int = Field(0, description="Report size in bytes")
    checksum: Optional[str] = Field(None, description="Report checksum")
    is_archived: bool = Field(False, description="Whether report is archived")
    download_count: int = Field(0, description="Number of downloads")
    created_at: datetime = Field(default_factory=datetime.now, description="Creation timestamp")
    updated_at: datetime = Field(default_factory=datetime.now, description="Last update timestamp")
    
    class Config:
        json_schema_extra = {
            "example": {
                "id": "report_20240101_123456",
                "title": "Apple Analysis Report",
                "fruit_name": "apple",
                "format": "html",
                "content": "<html><body><h1>Apple Analysis Report</h1></body></html>",
                "summary": {
                    "fruit_name": "apple",
                    "quality_grade": "excellent",
                    "freshness_level": "fresh",
                    "quality_score": 0.95,
                    "estimated_shelf_life_days": 14.0,
                    "confidence": 0.85,
                    "status": "excellent",
                    "key_findings": ["Fresh, high-quality apple"],
                    "key_recommendations": ["Store in refrigerator"],
                    "summary_text": "The apple is fresh and high quality"
                },
                "sections": [
                    {
                        "title": "Quality Assessment",
                        "content": {"grade": "excellent", "score": 0.95},
                        "order": 1,
                        "section_type": "quality"
                    }
                ],
                "explanations": [
                    {
                        "agent": "quality",
                        "decision": "Quality Grade: Excellent",
                        "explanation": "No visible defects detected",
                        "confidence": 0.95,
                        "factors": ["Color", "Texture", "Defects"]
                    }
                ],
                "visualizations": [
                    {
                        "type": "quality_score",
                        "data": {"score": 0.95},
                        "description": "Quality Score"
                    }
                ],
                "metadata": {
                    "generated_by": "FruitSense AI",
                    "version": "1.0.0"
                },
                "size_bytes": 4096,
                "checksum": "abc123def456",
                "is_archived": False,
                "download_count": 0,
                "created_at": "2024-01-01T12:00:00",
                "updated_at": "2024-01-01T12:00:00"
            }
        }



