"""
FruitSense AI - Models Package

This package provides AI/ML models for the FruitSense AI system,
including detection, quality, shelf life, and embedding models.
"""

# Detection models
from app.models.detection.predict import YOLOPredictor, DetectionResult
from app.models.detection.train import YOLOTrainer, TrainingConfig as DetectionTrainingConfig

# Quality models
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

# Shelf life models
from app.models.shelf_life.predict import (
    ShelfLifePredictor,
    ShelfLifePrediction,
    StorageCondition,
    ShelfLifeFactors,
    PredictionConfidence,
    FruitCategory,
)
from app.models.shelf_life.train import (
    ShelfLifeTrainer,
    ShelfLifeTrainingConfig,
)

# Model manager
from app.models.manager import ModelManager, ModelType

__all__ = [
    # Detection
    "YOLOPredictor",
    "DetectionResult",
    "YOLOTrainer",
    "DetectionTrainingConfig",
    
    # Quality
    "QualityPredictor",
    "QualityPrediction",
    "DefectDetection",
    "FreshnessScore",
    "QualityGrade",
    "QualityTrainer",
    "QualityTrainingConfig",
    
    # Shelf Life
    "ShelfLifePredictor",
    "ShelfLifePrediction",
    "StorageCondition",
    "ShelfLifeFactors",
    "PredictionConfidence",
    "FruitCategory",
    "ShelfLifeTrainer",
    "ShelfLifeTrainingConfig",
    
    # Manager
    "ModelManager",
    "ModelType",
]

__version__ = "1.0.0"



