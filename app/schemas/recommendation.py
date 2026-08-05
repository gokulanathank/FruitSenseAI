"""
FruitSense AI - Recommendation Schemas Module

This module defines Pydantic schemas for storage and selling recommendations.
"""

from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field
from datetime import datetime


class PricingStrategy(BaseModel):
    """
    Schema for pricing strategy.
    
    Attributes:
        recommended_price: Recommended price
        minimum_price: Minimum acceptable price
        maximum_price: Maximum possible price
        strategy_description: Strategy description
    """
    
    recommended_price: float = Field(..., ge=0.0, description="Recommended price")
    minimum_price: float = Field(..., ge=0.0, description="Minimum acceptable price")
    maximum_price: float = Field(..., ge=0.0, description="Maximum possible price")
    strategy_description: str = Field("", description="Strategy description")
    
    class Config:
        json_schema_extra = {
            "example": {
                "recommended_price": 2.99,
                "minimum_price": 2.49,
                "maximum_price": 3.49,
                "strategy_description": "Standard pricing for fresh produce"
            }
        }


class StorageRecommendation(BaseModel):
    """
    Schema for storage recommendations.
    
    Attributes:
        fruit_name: Name of the fruit
        recommendations: List of recommendation texts
        priority: Priority level
        estimated_shelf_life_days: Estimated shelf life in days
        optimal_temperature: Optimal temperature in Celsius
        optimal_humidity: Optimal humidity percentage
        confidence: Confidence score (0-1)
        priority_level: Priority level string
    """
    
    fruit_name: str = Field(..., description="Name of the fruit")
    recommendations: List[str] = Field(default_factory=list, description="Recommendation texts")
    priority: str = Field("medium", description="Priority level")
    estimated_shelf_life_days: float = Field(0.0, description="Estimated shelf life in days")
    optimal_temperature: Optional[float] = Field(None, description="Optimal temperature in Celsius")
    optimal_humidity: Optional[float] = Field(None, description="Optimal humidity percentage")
    confidence: float = Field(0.0, ge=0.0, le=1.0, description="Confidence score (0-1)")
    priority_level: str = Field("medium", description="Priority level string")
    
    class Config:
        json_schema_extra = {
            "example": {
                "fruit_name": "apple",
                "recommendations": [
                    "Store in refrigerator at 4°C",
                    "Keep away from other fruits",
                    "Maintain humidity at 85%"
                ],
                "priority": "medium",
                "estimated_shelf_life_days": 14.0,
                "optimal_temperature": 4.0,
                "optimal_humidity": 85.0,
                "confidence": 0.85,
                "priority_level": "medium"
            }
        }


class SellingRecommendation(BaseModel):
    """
    Schema for selling recommendations.
    
    Attributes:
        fruit_name: Name of the fruit
        recommended_price: Recommended price
        minimum_price: Minimum acceptable price
        maximum_price: Maximum possible price
        pricing_strategy: Pricing strategy
        urgency: Urgency level
        selling_recommendations: List of selling recommendation texts
        market_conditions: Market conditions
        confidence: Confidence score (0-1)
        additional_metadata: Additional metadata
    """
    
    fruit_name: str = Field(..., description="Name of the fruit")
    recommended_price: float = Field(0.0, ge=0.0, description="Recommended price")
    minimum_price: float = Field(0.0, ge=0.0, description="Minimum acceptable price")
    maximum_price: float = Field(0.0, ge=0.0, description="Maximum possible price")
    pricing_strategy: Optional[PricingStrategy] = Field(None, description="Pricing strategy")
    urgency: str = Field("medium", description="Urgency level")
    selling_recommendations: List[str] = Field(default_factory=list, description="Selling recommendation texts")
    market_conditions: Optional[Dict[str, Any]] = Field(None, description="Market conditions")
    confidence: float = Field(0.0, ge=0.0, le=1.0, description="Confidence score (0-1)")
    additional_metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    
    class Config:
        json_schema_extra = {
            "example": {
                "fruit_name": "apple",
                "recommended_price": 2.99,
                "minimum_price": 2.49,
                "maximum_price": 3.49,
                "pricing_strategy": {
                    "recommended_price": 2.99,
                    "minimum_price": 2.49,
                    "maximum_price": 3.49,
                    "strategy_description": "Standard pricing for fresh produce"
                },
                "urgency": "medium",
                "selling_recommendations": [
                    "Highlight freshness in marketing",
                    "Price competitively for quick turnover",
                    "Bundle with other fruits for added value"
                ],
                "market_conditions": {
                    "demand": "high",
                    "supply": "medium",
                    "season": "fall"
                },
                "confidence": 0.85
            }
        }


class RecommendationResult(BaseModel):
    """
    Schema for complete recommendation results.
    
    Attributes:
        fruit_name: Name of the fruit
        storage_recommendation: Storage recommendations
        selling_recommendation: Selling recommendations
        overall_priority: Overall priority level
        summary: Summary text
        additional_knowledge: Additional knowledge from RAG
        confidence: Confidence score (0-1)
        timestamp: Recommendation timestamp
    """
    
    fruit_name: str = Field(..., description="Name of the fruit")
    storage_recommendation: Optional[StorageRecommendation] = Field(None, description="Storage recommendations")
    selling_recommendation: Optional[SellingRecommendation] = Field(None, description="Selling recommendations")
    overall_priority: str = Field("medium", description="Overall priority level")
    summary: str = Field("", description="Summary text")
    additional_knowledge: Dict[str, Any] = Field(default_factory=dict, description="Additional knowledge from RAG")
    confidence: float = Field(0.0, ge=0.0, le=1.0, description="Confidence score (0-1)")
    timestamp: datetime = Field(default_factory=datetime.now, description="Recommendation timestamp")
    
    class Config:
        json_schema_extra = {
            "example": {
                "fruit_name": "apple",
                "storage_recommendation": {
                    "fruit_name": "apple",
                    "recommendations": [
                        "Store in refrigerator at 4°C",
                        "Keep away from other fruits"
                    ],
                    "priority": "medium",
                    "estimated_shelf_life_days": 14.0,
                    "optimal_temperature": 4.0,
                    "optimal_humidity": 85.0,
                    "confidence": 0.85,
                    "priority_level": "medium"
                },
                "selling_recommendation": {
                    "fruit_name": "apple",
                    "recommended_price": 2.99,
                    "minimum_price": 2.49,
                    "maximum_price": 3.49,
                    "urgency": "medium",
                    "selling_recommendations": [
                        "Highlight freshness in marketing",
                        "Price competitively for quick turnover"
                    ],
                    "confidence": 0.85
                },
                "overall_priority": "medium",
                "summary": "Store refrigerated, sell within 14 days for best results",
                "additional_knowledge": {
                    "apple_varieties": ["Red Delicious", "Granny Smith", "Fuji", "Gala"],
                    "seasonality": "fall"
                },
                "confidence": 0.85,
                "timestamp": "2024-01-01T12:00:00"
            }
        }



