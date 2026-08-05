"""
FruitSense AI - Shelf Life Schemas Module

This module defines Pydantic schemas for shelf life prediction.
"""

from typing import Optional, Dict, Any, List, Tuple
from pydantic import BaseModel, Field
from datetime import datetime
from enum import Enum


class FruitCategory(str, Enum):
    """Fruit categories for shelf life modeling."""
    BERRIES = "berries"
    CITRUS = "citrus"
    STONE_FRUIT = "stone_fruit"
    POME_FRUIT = "pome_fruit"
    TROPICAL = "tropical"
    MELON = "melon"
    UNKNOWN = "unknown"


class StorageCondition(BaseModel):
    """
    Schema for storage conditions.
    
    Attributes:
        temperature: Temperature in Celsius
        humidity: Humidity percentage
        unit: Temperature unit
        location: Storage location
        time_stored_hours: Time already stored in hours
    """
    
    temperature: float = Field(22.0, description="Temperature in Celsius")
    humidity: float = Field(65.0, ge=0.0, le=100.0, description="Humidity percentage")
    unit: str = Field("celsius", description="Temperature unit")
    location: Optional[str] = Field(None, description="Storage location")
    time_stored_hours: float = Field(0.0, ge=0.0, description="Time already stored in hours")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    
    class Config:
        json_schema_extra = {
            "example": {
                "temperature": 4.0,
                "humidity": 85.0,
                "unit": "celsius",
                "location": "refrigerator",
                "time_stored_hours": 2.5
            }
        }


class ShelfLifeFactors(BaseModel):
    """
    Schema for shelf life factors.
    
    Attributes:
        quality_score: Quality score
        defect_severity: Defect severity
        freshness_score: Freshness score
        temperature_factor: Temperature factor
        humidity_factor: Humidity factor
        fruit_type_factor: Fruit type factor
        storage_factor: Storage factor
        metadata: Additional metadata
    """
    
    quality_score: float = Field(0.5, ge=0.0, le=1.0, description="Quality score")
    defect_severity: float = Field(0.0, ge=0.0, le=1.0, description="Defect severity")
    freshness_score: float = Field(0.5, ge=0.0, le=1.0, description="Freshness score")
    temperature_factor: float = Field(1.0, ge=0.0, le=1.0, description="Temperature factor")
    humidity_factor: float = Field(1.0, ge=0.0, le=1.0, description="Humidity factor")
    # Fixed: Allow fruit_type_factor to be up to 1.2 (some fruits have higher storage factor)
    fruit_type_factor: float = Field(1.0, ge=0.0, le=1.2, description="Fruit type factor")
    storage_factor: float = Field(1.0, ge=0.0, le=1.0, description="Storage factor")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    
    class Config:
        json_schema_extra = {
            "example": {
                "quality_score": 0.85,
                "defect_severity": 0.1,
                "freshness_score": 0.9,
                "temperature_factor": 0.95,
                "humidity_factor": 0.98,
                "fruit_type_factor": 1.0,
                "storage_factor": 0.9,
                "metadata": {}
            }
        }


class ShelfLifeResult(BaseModel):
    """
    Schema for shelf life prediction results.
    
    Attributes:
        fruit_name: Name of the fruit
        estimated_days: Estimated shelf life in days
        min_days: Minimum shelf life in days
        max_days: Maximum shelf life in days
        confidence: Confidence score (0-1)
        storage_condition: Storage conditions
        storage_recommendation: Storage recommendation text
        factors: Influencing factors
        degradation_curve: Quality degradation curve [(day, quality), ...]
        additional_metadata: Additional metadata
        timestamp: Prediction timestamp
    """
    
    fruit_name: str = Field(..., description="Name of the fruit")
    estimated_days: float = Field(..., ge=0.0, description="Estimated shelf life in days")
    min_days: float = Field(..., ge=0.0, description="Minimum shelf life in days")
    max_days: float = Field(..., ge=0.0, description="Maximum shelf life in days")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score (0-1)")
    storage_condition: Optional[StorageCondition] = Field(None, description="Storage conditions")
    storage_recommendation: str = Field("", description="Storage recommendation")
    factors: Optional[ShelfLifeFactors] = Field(None, description="Influencing factors")
    degradation_curve: Optional[List[Tuple[float, float]]] = Field(
        None,
        description="Quality over time [(day, quality), ...]"
    )
    additional_metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    timestamp: datetime = Field(default_factory=datetime.now, description="Prediction timestamp")
    
    class Config:
        json_schema_extra = {
            "example": {
                "fruit_name": "apple",
                "estimated_days": 14.0,
                "min_days": 10.0,
                "max_days": 18.0,
                "confidence": 0.85,
                "storage_condition": {
                    "temperature": 4.0,
                    "humidity": 85.0,
                    "unit": "celsius",
                    "location": "refrigerator"
                },
                "storage_recommendation": "Store in refrigerator at 4°C with 85% humidity",
                "factors": {
                    "quality_score": 0.85,
                    "defect_severity": 0.1,
                    "freshness_score": 0.9,
                    "temperature_factor": 0.95,
                    "humidity_factor": 0.98
                },
                "degradation_curve": [
                    [0.0, 0.95],
                    [5.0, 0.85],
                    [10.0, 0.70],
                    [14.0, 0.50]
                ],
                "timestamp": "2024-01-01T12:00:00"
            }
        }