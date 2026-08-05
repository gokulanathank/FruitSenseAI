"""
FruitSense AI - Detection Schemas Module

This module defines Pydantic schemas for fruit detection results.
"""

from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field
from datetime import datetime


class DetectedFruit(BaseModel):
    """
    Schema for a single detected fruit.
    
    Attributes:
        fruit_name: Name of the detected fruit
        confidence: Confidence score (0-1)
        bounding_box: Bounding box coordinates [x1, y1, x2, y2]
        fruit_id: Unique identifier for this detection
        class_id: Class ID from the model
        additional_metadata: Additional metadata
    """
    
    fruit_name: str = Field(..., description="Name of the detected fruit")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score (0-1)")
    bounding_box: List[float] = Field(..., description="Bounding box [x1, y1, x2, y2]")
    fruit_id: Optional[str] = Field(None, description="Unique identifier")
    class_id: Optional[int] = Field(None, description="Class ID from model")
    additional_metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    
    class Config:
        json_schema_extra = {
            "example": {
                "fruit_name": "apple",
                "confidence": 0.95,
                "bounding_box": [100, 150, 250, 300],
                "fruit_id": "det_1_apple",
                "class_id": 0,
                "additional_metadata": {
                    "bbox_width": 150,
                    "bbox_height": 150,
                    "area": 22500
                }
            }
        }


class DetectionResult(BaseModel):
    """
    Schema for complete detection results.
    
    Attributes:
        detected_fruits: List of detected fruits
        total_detections: Total number of detections
        inference_time_ms: Inference time in milliseconds
        model_name: Name of the model used
        image_shape: Shape of the input image
        timestamp: Detection timestamp
    """
    
    detected_fruits: List[DetectedFruit] = Field(
        default_factory=list,
        description="List of detected fruits"
    )
    total_detections: int = Field(0, description="Total number of detections")
    inference_time_ms: float = Field(0.0, description="Inference time in milliseconds")
    model_name: Optional[str] = Field(None, description="Name of the model used")
    image_shape: Optional[List[int]] = Field(None, description="Shape of the input image [height, width, channels]")
    timestamp: datetime = Field(default_factory=datetime.now, description="Detection timestamp")
    
    class Config:
        json_schema_extra = {
            "example": {
                "detected_fruits": [
                    {
                        "fruit_name": "apple",
                        "confidence": 0.95,
                        "bounding_box": [100, 150, 250, 300]
                    }
                ],
                "total_detections": 1,
                "inference_time_ms": 45.2,
                "model_name": "yolo11n.pt",
                "image_shape": [480, 640, 3],
                "timestamp": "2024-01-01T12:00:00"
            }
        }



