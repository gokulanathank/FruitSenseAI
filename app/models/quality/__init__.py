"""
FruitSense AI - Quality Models Package

This package provides models for fruit quality assessment including
freshness detection, defect detection, and quality grading.
"""

from app.models.quality.predict import (
    QualityPredictor,
    QualityPrediction,
    DefectDetection,
    FreshnessScore,
    QualityGrade,
)

from app.models.quality.train import (
    QualityTrainer,
    QualityTrainingConfig,
)

__all__ = [
    "QualityPredictor",
    "QualityPrediction",
    "DefectDetection",
    "FreshnessScore",
    "QualityGrade",
    "QualityTrainer",
    "QualityTrainingConfig",
]

__version__ = "1.0.0"



