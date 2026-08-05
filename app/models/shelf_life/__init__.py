"""
FruitSense AI - Shelf Life Models Package

This package provides models for predicting fruit shelf life based on
quality metrics, fruit characteristics, and environmental factors.
"""

from app.models.shelf_life.predict import (
    ShelfLifePredictor,
    ShelfLifePrediction,
    StorageCondition,
    ShelfLifeFactors,
    PredictionConfidence,
)

from app.models.shelf_life.train import (
    ShelfLifeTrainer,
    ShelfLifeTrainingConfig,
)

__all__ = [
    "ShelfLifePredictor",
    "ShelfLifePrediction",
    "StorageCondition",
    "ShelfLifeFactors",
    "PredictionConfidence",
    "ShelfLifeTrainer",
    "ShelfLifeTrainingConfig",
]

__version__ = "1.0.0"



