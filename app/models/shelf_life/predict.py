"""
FruitSense AI - Shelf Life Prediction Module

This module provides shelf life prediction based on quality metrics,
fruit characteristics, and environmental factors.
"""

from typing import Optional, List, Dict, Any, Tuple, Union
from pathlib import Path
from enum import Enum
import numpy as np
from datetime import datetime
from dataclasses import dataclass, field
from loguru import logger


class FruitCategory(str, Enum):
    """Fruit categories for shelf life modeling."""
    BERRIES = "berries"
    CITRUS = "citrus"
    STONE_FRUIT = "stone_fruit"
    POME_FRUIT = "pome_fruit"
    TROPICAL = "tropical"
    MELON = "melon"
    UNKNOWN = "unknown"


@dataclass
class StorageCondition:
    """Storage conditions for shelf life prediction."""
    
    temperature: float = 22.0  # Celsius
    humidity: float = 65.0  # Percentage
    ventilation: Optional[str] = None
    light_exposure: Optional[str] = None
    packaging: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ShelfLifeFactors:
    """Factors affecting shelf life."""
    
    quality_score: float = 0.5
    defect_severity: float = 0.0
    freshness_score: float = 0.5
    temperature_factor: float = 1.0
    humidity_factor: float = 1.0
    fruit_type_factor: float = 1.0
    storage_factor: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PredictionConfidence:
    """Confidence metrics for shelf life prediction."""
    
    overall: float = 0.5
    quality_confidence: float = 0.5
    environmental_confidence: float = 0.5
    fruit_type_confidence: float = 0.5
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ShelfLifePrediction:
    """Shelf life prediction result."""
    
    fruit_name: str
    estimated_days: float
    min_days: float
    max_days: float
    factors: ShelfLifeFactors
    confidence: PredictionConfidence
    storage_recommendation: str = ""
    optimal_conditions: Optional[StorageCondition] = None
    degradation_curve: Optional[List[Tuple[float, float]]] = None  # (day, quality) pairs
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "fruit_name": self.fruit_name,
            "estimated_days": self.estimated_days,
            "min_days": self.min_days,
            "max_days": self.max_days,
            "factors": {
                "quality_score": self.factors.quality_score,
                "defect_severity": self.factors.defect_severity,
                "freshness_score": self.factors.freshness_score,
                "temperature_factor": self.factors.temperature_factor,
                "humidity_factor": self.factors.humidity_factor,
                "fruit_type_factor": self.factors.fruit_type_factor,
                "storage_factor": self.factors.storage_factor,
            },
            "confidence": {
                "overall": self.confidence.overall,
                "quality_confidence": self.confidence.quality_confidence,
                "environmental_confidence": self.confidence.environmental_confidence,
                "fruit_type_confidence": self.confidence.fruit_type_confidence,
            },
            "storage_recommendation": self.storage_recommendation,
            "optimal_conditions": {
                "temperature": self.optimal_conditions.temperature if self.optimal_conditions else None,
                "humidity": self.optimal_conditions.humidity if self.optimal_conditions else None,
            } if self.optimal_conditions else None,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata,
        }


class ShelfLifePredictor:
    """
    Predictor for fruit shelf life.
    
    This class provides shelf life prediction based on quality metrics,
    fruit characteristics, and environmental factors.
    """
    
    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        fruit_database: Optional[Dict[str, Dict[str, Any]]] = None,
        device: str = "cpu",
    ):
        """
        Initialize the shelf life predictor.
        
        Args:
            model_path: Path to model weights (optional)
            fruit_database: Fruit-specific parameters
            device: Device to use
        """
        self.model_path = Path(model_path) if model_path else None
        self.device = device
        self._initialized = False
        
        # Initialize fruit database
        self.fruit_database = fruit_database or self._get_default_fruit_database()
        
        # Load model if provided
        if self.model_path and self.model_path.exists():
            self._load_model()
        else:
            logger.warning("No shelf life model provided, using heuristic-based prediction")
        
        logger.info(f"ShelfLifePredictor initialized with {len(self.fruit_database)} fruits")
    
    def _get_default_fruit_database(self) -> Dict[str, Dict[str, Any]]:
        """
        Get default fruit database with shelf life parameters.
        
        Returns:
            Dict[str, Dict[str, Any]]: Fruit database
        """
        return {
            # Berries
            "strawberry": {
                "base_life": 2,
                "category": FruitCategory.BERRIES,
                "storage_factor": 0.8,
                "optimal_temp": 2.0,
                "optimal_humidity": 90.0,
                "degradation_rate": 0.25,
            },
            "blueberry": {
                "base_life": 5,
                "category": FruitCategory.BERRIES,
                "storage_factor": 0.9,
                "optimal_temp": 2.0,
                "optimal_humidity": 85.0,
                "degradation_rate": 0.15,
            },
            "raspberry": {
                "base_life": 2,
                "category": FruitCategory.BERRIES,
                "storage_factor": 0.7,
                "optimal_temp": 2.0,
                "optimal_humidity": 90.0,
                "degradation_rate": 0.30,
            },
            
            # Citrus
            "orange": {
                "base_life": 14,
                "category": FruitCategory.CITRUS,
                "storage_factor": 1.0,
                "optimal_temp": 10.0,
                "optimal_humidity": 85.0,
                "degradation_rate": 0.05,
            },
            "lemon": {
                "base_life": 21,
                "category": FruitCategory.CITRUS,
                "storage_factor": 1.1,
                "optimal_temp": 10.0,
                "optimal_humidity": 85.0,
                "degradation_rate": 0.03,
            },
            "lime": {
                "base_life": 14,
                "category": FruitCategory.CITRUS,
                "storage_factor": 0.9,
                "optimal_temp": 10.0,
                "optimal_humidity": 85.0,
                "degradation_rate": 0.05,
            },
            
            # Stone Fruits
            "peach": {
                "base_life": 5,
                "category": FruitCategory.STONE_FRUIT,
                "storage_factor": 0.8,
                "optimal_temp": 2.0,
                "optimal_humidity": 90.0,
                "degradation_rate": 0.20,
            },
            "plum": {
                "base_life": 7,
                "category": FruitCategory.STONE_FRUIT,
                "storage_factor": 0.9,
                "optimal_temp": 2.0,
                "optimal_humidity": 85.0,
                "degradation_rate": 0.15,
            },
            "cherry": {
                "base_life": 7,
                "category": FruitCategory.STONE_FRUIT,
                "storage_factor": 0.9,
                "optimal_temp": 2.0,
                "optimal_humidity": 85.0,
                "degradation_rate": 0.15,
            },
            
            # Pome Fruits
            "apple": {
                "base_life": 30,
                "category": FruitCategory.POME_FRUIT,
                "storage_factor": 1.2,
                "optimal_temp": 2.0,
                "optimal_humidity": 90.0,
                "degradation_rate": 0.02,
            },
            "pear": {
                "base_life": 20,
                "category": FruitCategory.POME_FRUIT,
                "storage_factor": 1.0,
                "optimal_temp": 2.0,
                "optimal_humidity": 85.0,
                "degradation_rate": 0.03,
            },
            
            # Tropical
            "banana": {
                "base_life": 7,
                "category": FruitCategory.TROPICAL,
                "storage_factor": 0.7,
                "optimal_temp": 15.0,
                "optimal_humidity": 85.0,
                "degradation_rate": 0.12,
            },
            "mango": {
                "base_life": 7,
                "category": FruitCategory.TROPICAL,
                "storage_factor": 0.8,
                "optimal_temp": 12.0,
                "optimal_humidity": 85.0,
                "degradation_rate": 0.14,
            },
            "pineapple": {
                "base_life": 10,
                "category": FruitCategory.TROPICAL,
                "storage_factor": 0.9,
                "optimal_temp": 12.0,
                "optimal_humidity": 85.0,
                "degradation_rate": 0.08,
            },
            
            # Melons
            "watermelon": {
                "base_life": 14,
                "category": FruitCategory.MELON,
                "storage_factor": 1.0,
                "optimal_temp": 10.0,
                "optimal_humidity": 80.0,
                "degradation_rate": 0.06,
            },
            "cantaloupe": {
                "base_life": 10,
                "category": FruitCategory.MELON,
                "storage_factor": 0.9,
                "optimal_temp": 10.0,
                "optimal_humidity": 80.0,
                "degradation_rate": 0.08,
            },
        }
    
    def _load_model(self) -> None:
        """Load the shelf life model."""
        self._initialized = True
        logger.info("Shelf life model loaded")
    
    def predict(
        self,
        fruit_name: str,
        quality_score: float,
        freshness_score: float,
        defect_severity: float = 0.0,
        temperature: Optional[float] = None,
        humidity: Optional[float] = None,
        storage_days: Optional[float] = None,
    ) -> ShelfLifePrediction:
        """
        Predict shelf life for a fruit.
        
        Args:
            fruit_name: Name of the fruit
            quality_score: Quality score (0-1)
            freshness_score: Freshness score (0-1)
            defect_severity: Defect severity (0-1)
            temperature: Storage temperature in Celsius
            humidity: Storage humidity percentage
            storage_days: Days already stored
            
        Returns:
            ShelfLifePrediction: Shelf life prediction
        """
        start_time = datetime.now()
        
        # Get fruit parameters
        fruit_params = self.fruit_database.get(
            fruit_name.lower(),
            self.fruit_database.get("apple", {})  # Default to apple
        )
        
        base_life = fruit_params.get("base_life", 7.0)
        optimal_temp = fruit_params.get("optimal_temp", 22.0)
        optimal_humidity = fruit_params.get("optimal_humidity", 65.0)
        degradation_rate = fruit_params.get("degradation_rate", 0.1)
        category = fruit_params.get("category", FruitCategory.UNKNOWN)
        storage_factor = fruit_params.get("storage_factor", 0.8)
        
        # Use provided conditions or defaults
        temp = temperature if temperature is not None else 22.0
        hum = humidity if humidity is not None else 65.0
        
        # Calculate factors
        factors = self._calculate_factors(
            quality_score=quality_score,
            freshness_score=freshness_score,
            defect_severity=defect_severity,
            temperature=temp,
            humidity=hum,
            optimal_temp=optimal_temp,
            optimal_humidity=optimal_humidity,
            degradation_rate=degradation_rate,
            storage_factor=storage_factor,
            category=category,
        )
        
        # Calculate estimated shelf life
        estimated_days = self._calculate_shelf_life(
            base_life=base_life,
            factors=factors,
            storage_days=storage_days or 0,
        )
        
        # Calculate confidence
        confidence = self._calculate_confidence(
            fruit_name=fruit_name,
            quality_score=quality_score,
            freshness_score=freshness_score,
            defect_severity=defect_severity,
            temperature=temp,
            humidity=hum,
        )
        
        # Generate storage recommendation
        storage_recommendation = self._generate_recommendation(
            fruit_name=fruit_name,
            estimated_days=estimated_days,
            optimal_temp=optimal_temp,
            optimal_humidity=optimal_humidity,
            category=category,
        )
        
        # Create optimal conditions
        optimal_conditions = StorageCondition(
            temperature=optimal_temp,
            humidity=optimal_humidity,
        )
        
        # Generate degradation curve
        degradation_curve = self._generate_degradation_curve(
            initial_quality=quality_score,
            estimated_days=estimated_days,
            degradation_rate=degradation_rate,
        )
        
        # Create prediction
        prediction = ShelfLifePrediction(
            fruit_name=fruit_name,
            estimated_days=estimated_days,
            min_days=estimated_days * 0.7,
            max_days=estimated_days * 1.3,
            factors=factors,
            confidence=confidence,
            storage_recommendation=storage_recommendation,
            optimal_conditions=optimal_conditions,
            degradation_curve=degradation_curve,
            timestamp=datetime.now(),
            metadata={
                "inference_time_ms": (datetime.now() - start_time).total_seconds() * 1000,
            },
        )
        
        logger.debug(
            f"Shelf life prediction: {fruit_name} -> {estimated_days:.1f} days "
            f"(confidence: {confidence.overall:.2f})"
        )
        
        return prediction
    
    def _calculate_factors(
        self,
        quality_score: float,
        freshness_score: float,
        defect_severity: float,
        temperature: float,
        humidity: float,
        optimal_temp: float,
        optimal_humidity: float,
        degradation_rate: float,
        storage_factor: float,
        category: FruitCategory,
    ) -> ShelfLifeFactors:
        """
        Calculate shelf life factors.
        
        Args:
            quality_score: Quality score (0-1)
            freshness_score: Freshness score (0-1)
            defect_severity: Defect severity (0-1)
            temperature: Storage temperature
            humidity: Storage humidity
            optimal_temp: Optimal temperature
            optimal_humidity: Optimal humidity
            degradation_rate: Degradation rate
            storage_factor: Storage factor
            category: Fruit category
            
        Returns:
            ShelfLifeFactors: Calculated factors
        """
        # Quality factor
        quality_factor = quality_score * 0.6 + freshness_score * 0.4
        
        # Defect factor
        defect_factor = 1.0 - defect_severity * 0.5
        
        # Temperature factor
        temp_diff = abs(temperature - optimal_temp)
        temp_factor = max(0.1, 1.0 - temp_diff * 0.05)
        
        # Humidity factor
        hum_diff = abs(humidity - optimal_humidity)
        hum_factor = max(0.1, 1.0 - (hum_diff / 10) * 0.02)
        
        # Fruit type factor
        category_factors = {
            FruitCategory.BERRIES: 0.7,
            FruitCategory.CITRUS: 1.1,
            FruitCategory.STONE_FRUIT: 0.9,
            FruitCategory.POME_FRUIT: 1.2,
            FruitCategory.TROPICAL: 0.8,
            FruitCategory.MELON: 1.0,
            FruitCategory.UNKNOWN: 0.8,
        }
        fruit_type_factor = category_factors.get(category, 0.8)
        
        # Storage factor
        storage_factor_effective = storage_factor
        
        return ShelfLifeFactors(
            quality_score=quality_factor,
            defect_severity=defect_severity,
            freshness_score=freshness_score,
            temperature_factor=temp_factor,
            humidity_factor=hum_factor,
            fruit_type_factor=fruit_type_factor,
            storage_factor=storage_factor_effective,
        )
    
    def _calculate_shelf_life(
        self,
        base_life: float,
        factors: ShelfLifeFactors,
        storage_days: float,
    ) -> float:
        """
        Calculate estimated shelf life.
        
        Args:
            base_life: Base shelf life in days
            factors: Shelf life factors
            storage_days: Days already stored
            
        Returns:
            float: Estimated shelf life in days
        """
        # Combine factors
        combined_factor = (
            factors.quality_score * 0.35 +
            (1.0 - factors.defect_severity) * 0.20 +
            factors.freshness_score * 0.15 +
            factors.temperature_factor * 0.10 +
            factors.humidity_factor * 0.05 +
            factors.fruit_type_factor * 0.10 +
            factors.storage_factor * 0.05
        )
        
        # Calculate days
        estimated_days = base_life * combined_factor
        
        # Subtract storage days
        estimated_days = max(0, estimated_days - storage_days)
        
        return estimated_days
    
    def _calculate_confidence(
        self,
        fruit_name: str,
        quality_score: float,
        freshness_score: float,
        defect_severity: float,
        temperature: float,
        humidity: float,
    ) -> PredictionConfidence:
        """
        Calculate confidence in prediction.
        
        Args:
            fruit_name: Name of the fruit
            quality_score: Quality score
            freshness_score: Freshness score
            defect_severity: Defect severity
            temperature: Storage temperature
            humidity: Storage humidity
            
        Returns:
            PredictionConfidence: Confidence metrics
        """
        # Quality confidence
        quality_confidence = (quality_score + freshness_score) / 2
        
        # Environmental confidence
        env_confidence = 0.7 + 0.3 * (
            1.0 - min(1.0, abs(temperature - 22.0) / 20.0)
        ) * (
            1.0 - min(1.0, abs(humidity - 65.0) / 40.0)
        )
        
        # Fruit type confidence
        fruit_type_confidence = 0.9 if fruit_name.lower() in self.fruit_database else 0.5
        
        # Overall confidence
        overall = (
            quality_confidence * 0.4 +
            env_confidence * 0.3 +
            fruit_type_confidence * 0.3
        )
        
        return PredictionConfidence(
            overall=overall,
            quality_confidence=quality_confidence,
            environmental_confidence=env_confidence,
            fruit_type_confidence=fruit_type_confidence,
        )
    
    def _generate_recommendation(
        self,
        fruit_name: str,
        estimated_days: float,
        optimal_temp: float,
        optimal_humidity: float,
        category: FruitCategory,
    ) -> str:
        """
        Generate storage recommendation.
        
        Args:
            fruit_name: Name of the fruit
            estimated_days: Estimated shelf life
            optimal_temp: Optimal temperature
            optimal_humidity: Optimal humidity
            category: Fruit category
            
        Returns:
            str: Storage recommendation
        """
        recommendations = []
        
        # Temperature recommendation
        recommendations.append(
            f"Store at {optimal_temp:.1f}°C with {optimal_humidity:.0f}% humidity"
        )
        
        # Shelf life based recommendation
        if estimated_days < 2:
            recommendations.append("Consume immediately or within 24 hours")
        elif estimated_days < 5:
            recommendations.append("Consume within the next few days")
        else:
            recommendations.append(f"Can be stored for approximately {estimated_days:.0f} days")
        
        # Category specific recommendations
        if category == FruitCategory.BERRIES:
            recommendations.append("Do not wash before storing. Remove spoiled berries immediately")
        elif category == FruitCategory.CITRUS:
            recommendations.append("Store in a cool, well-ventilated area")
        elif category == FruitCategory.TROPICAL:
            recommendations.append("Store at room temperature until ripe, then refrigerate")
        elif category == FruitCategory.POME_FRUIT:
            recommendations.append("Can be stored for extended periods in a cool, dark place")
        
        return " ".join(recommendations)
    
    def _generate_degradation_curve(
        self,
        initial_quality: float,
        estimated_days: float,
        degradation_rate: float,
        points: int = 10,
    ) -> List[Tuple[float, float]]:
        """
        Generate quality degradation curve.
        
        Args:
            initial_quality: Initial quality score
            estimated_days: Estimated shelf life
            degradation_rate: Degradation rate
            points: Number of points in the curve
            
        Returns:
            List[Tuple[float, float]]: (day, quality) pairs
        """
        curve = []
        
        for i in range(points + 1):
            day = (i / points) * estimated_days
            quality = initial_quality * np.exp(-degradation_rate * i / points * 2)
            curve.append((day, max(0.0, min(1.0, quality))))
        
        return curve
    
    def predict_batch(
        self,
        items: List[Dict[str, Any]],
    ) -> List[ShelfLifePrediction]:
        """
        Predict shelf life for multiple items.
        
        Args:
            items: List of item dictionaries with fruit parameters
            
        Returns:
            List[ShelfLifePrediction]: List of predictions
        """
        results = []
        
        for item in items:
            try:
                result = self.predict(
                    fruit_name=item.get("fruit_name", "unknown"),
                    quality_score=item.get("quality_score", 0.5),
                    freshness_score=item.get("freshness_score", 0.5),
                    defect_severity=item.get("defect_severity", 0.0),
                    temperature=item.get("temperature"),
                    humidity=item.get("humidity"),
                    storage_days=item.get("storage_days"),
                )
                results.append(result)
            except Exception as e:
                logger.warning(f"Failed to predict shelf life for item: {e}")
                # Return default prediction
                results.append(ShelfLifePrediction(
                    fruit_name=item.get("fruit_name", "unknown"),
                    estimated_days=0.0,
                    min_days=0.0,
                    max_days=0.0,
                    factors=ShelfLifeFactors(),
                    confidence=PredictionConfidence(overall=0.0),
                    storage_recommendation="No prediction available",
                ))
        
        return results
    
    def get_fruit_info(self, fruit_name: str) -> Dict[str, Any]:
        """
        Get information about a fruit.
        
        Args:
            fruit_name: Name of the fruit
            
        Returns:
            Dict[str, Any]: Fruit information
        """
        fruit_name = fruit_name.lower()
        
        if fruit_name in self.fruit_database:
            return {
                "name": fruit_name,
                **self.fruit_database[fruit_name],
            }
        else:
            return {
                "name": fruit_name,
                "error": "Fruit not found in database",
            }
    
    def get_supported_fruits(self) -> List[str]:
        """
        Get list of supported fruits.
        
        Returns:
            List[str]: List of supported fruit names
        """
        return list(self.fruit_database.keys())
    
    def update_fruit_database(
        self,
        fruit_name: str,
        parameters: Dict[str, Any],
    ) -> None:
        """
        Update fruit database with new parameters.
        
        Args:
            fruit_name: Name of the fruit
            parameters: New parameters
        """
        fruit_name = fruit_name.lower()
        
        if fruit_name in self.fruit_database:
            self.fruit_database[fruit_name].update(parameters)
            logger.info(f"Updated fruit database entry: {fruit_name}")
        else:
            self.fruit_database[fruit_name] = {
                "base_life": parameters.get("base_life", 7.0),
                "category": parameters.get("category", FruitCategory.UNKNOWN),
                "storage_factor": parameters.get("storage_factor", 0.8),
                "optimal_temp": parameters.get("optimal_temp", 22.0),
                "optimal_humidity": parameters.get("optimal_humidity", 65.0),
                "degradation_rate": parameters.get("degradation_rate", 0.1),
                **parameters,
            }
            logger.info(f"Added new fruit to database: {fruit_name}")
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get model information.
        
        Returns:
            Dict[str, Any]: Model information
        """
        return {
            "model_path": str(self.model_path) if self.model_path else None,
            "device": self.device,
            "fruit_database_size": len(self.fruit_database),
            "supported_fruits": self.get_supported_fruits(),
            "initialized": self._initialized,
        }
    
    def __repr__(self) -> str:
        """String representation."""
        return (
            f"ShelfLifePredictor(model={self.model_path}, "
            f"fruits={len(self.fruit_database)}, "
            f"device={self.device})"
        )



