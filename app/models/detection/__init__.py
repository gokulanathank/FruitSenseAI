"""
FruitSense AI - Detection Models Package

This package provides YOLO-based detection models for fruit detection.
"""

from app.models.detection.predict import YOLOPredictor, DetectionResult
from app.models.detection.train import YOLOTrainer, TrainingConfig

__all__ = [
    "YOLOPredictor",
    "DetectionResult",
    "YOLOTrainer",
    "TrainingConfig",
]

__version__ = "1.0.0"



