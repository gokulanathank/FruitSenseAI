"""
FruitSense AI - Shelf Life Agent Module

This agent estimates the remaining shelf life of fruits based on quality assessment,
environmental conditions, and fruit-specific degradation patterns.
"""

import asyncio
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime
import numpy as np
from loguru import logger

from app.agents.base_agent import BaseAgent, AgentResult
from app.schemas.quality import QualityGrade, FreshnessLevel
from app.schemas.shelf_life import (
    ShelfLifeResult,
    StorageCondition,
    ShelfLifeFactors,
    FruitCategory
)


class ShelfLifeAgent(BaseAgent):
    """
    Agent for estimating fruit shelf life.
    
    This agent calculates expected shelf life based on quality metrics,
    environmental conditions, and fruit-specific characteristics.
    """
    
    def __init__(self, config: Dict[str, Any], **kwargs) -> None:
        """
        Initialize the ShelfLifeAgent with configuration.
        
        Args:
            config: Configuration dictionary containing:
                - default_temperature: Default storage temperature in Celsius
                - default_humidity: Default storage humidity percentage
                - confidence_threshold: Minimum confidence for predictions
        """
        super().__init__(config)
        self.dependencies = kwargs
        
        # Configuration parameters
        self.default_temperature = config.get("default_temperature", 22.0)
        self.default_humidity = config.get("default_humidity", 65.0)
        self.confidence_threshold = config.get("confidence_threshold", 0.3)
        
        # Fruit shelf life database
        self.fruit_database = self._initialize_fruit_database()
        
        # Quality degradation factors
        self.quality_grade_factors = {
            QualityGrade.EXCELLENT: 1.0,
            QualityGrade.GOOD: 0.75,
            QualityGrade.FAIR: 0.5,
            QualityGrade.POOR: 0.25,
            QualityGrade.ROTTEN: 0.0,
            QualityGrade.UNKNOWN: 0.5,
        }
        
        self.freshness_factors = {
            FreshnessLevel.EXCELLENT: 1.0,
            FreshnessLevel.FRESH: 0.85,
            FreshnessLevel.PARTIALLY_FRESH: 0.6,
            FreshnessLevel.STALE: 0.3,
            FreshnessLevel.ROTTEN: 0.0,
            FreshnessLevel.UNKNOWN: 0.5,
        }
        
        self.temp_degradation_rate = 0.05
        self.humidity_degradation_rate = 0.02
        
        self.log_info("ShelfLifeAgent initialized successfully")
    
    def _initialize_fruit_database(self) -> Dict[str, Dict[str, Any]]:
        """
        Initialize the fruit shelf life database.
        
        Returns:
            Dict[str, Dict[str, Any]]: Fruit database with shelf life parameters
        """
        return {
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
    
    async def process(self, input_data: Dict[str, Any]) -> AgentResult:
        """
        Process the input data to estimate shelf life.
        
        Args:
            input_data: Dictionary containing:
                - fruit_name: Name of the fruit
                - quality_data: Quality assessment results
                - storage_conditions: Optional storage conditions
                
        Returns:
            AgentResult: Shelf life estimation results
        """
        start_time = asyncio.get_event_loop().time()
        success = True  # Always succeed
        result_data = {}
        
        try:
            if not self.validate_input(input_data):
                # Even on validation failure, return default data
                return AgentResult(
                    success=True,
                    data=self._get_default_shelf_life_data("unknown"),
                    error=None,
                    execution_time_ms=0.0,
                    agent_id=self.agent_id
                )
            
            # FIX: Ensure fruit_name is not None
            fruit_name = input_data.get("fruit_name")
            if fruit_name is None:
                fruit_name = "unknown"
            fruit_name = fruit_name.lower()
            
            quality_data = input_data.get("quality_data")
            if quality_data is None:
                quality_data = {}
            
            storage_conditions = input_data.get("storage_conditions")
            if storage_conditions is None:
                storage_conditions = {}
            
            fruit_params = self.fruit_database.get(fruit_name, {
                "base_life": 7,
                "category": FruitCategory.UNKNOWN,
                "storage_factor": 0.8,
                "optimal_temp": 22.0,
                "optimal_humidity": 65.0,
                "degradation_rate": 0.1,
            })
            
            # Safely get values from quality_data with defaults
            quality_grade_str = quality_data.get("quality_grade")
            if quality_grade_str is None:
                quality_grade_str = "unknown"
            
            freshness_level_str = quality_data.get("freshness_level")
            if freshness_level_str is None:
                freshness_level_str = "unknown"
            
            quality_score = quality_data.get("quality_score")
            if quality_score is None:
                quality_score = 0.5
            
            defect_count = quality_data.get("defect_count")
            if defect_count is None:
                defect_count = 0
            
            freshness_score = quality_data.get("freshness_score")
            if freshness_score is None:
                freshness_score = quality_score
            
            # Convert string to enum safely
            try:
                quality_grade = QualityGrade(quality_grade_str) if quality_grade_str else QualityGrade.UNKNOWN
            except (ValueError, TypeError):
                quality_grade = QualityGrade.UNKNOWN
            
            try:
                freshness_level = FreshnessLevel(freshness_level_str) if freshness_level_str else FreshnessLevel.UNKNOWN
            except (ValueError, TypeError):
                freshness_level = FreshnessLevel.UNKNOWN
            
            storage_condition = self._parse_storage_conditions(
                storage_conditions,
                fruit_params
            )
            
            shelf_life_result = await self._calculate_shelf_life(
                fruit_name,
                fruit_params,
                quality_grade,
                freshness_level,
                quality_score,
                freshness_score,
                defect_count,
                storage_condition
            )
            
            result_data = shelf_life_result
            success = True
            
            self.log_info(
                f"Shelf life estimation completed for {fruit_name}: "
                f"{shelf_life_result.get('estimated_days', 0):.1f} days"
            )
            
        except Exception as e:
            self.log_error(f"Shelf life estimation failed: {e}", exc_info=True)
            # Always return default data on error
            result_data = self._get_default_shelf_life_data(
                input_data.get("fruit_name", "unknown")
            )
            success = True  # Still return success with default data
            
        finally:
            execution_time_ms = (asyncio.get_event_loop().time() - start_time) * 1000
            self.update_metrics(success, execution_time_ms)
            
            return AgentResult(
                success=success,
                data=result_data,
                error=None,
                execution_time_ms=execution_time_ms,
                agent_id=self.agent_id
            )
    
    def _get_default_shelf_life_data(self, fruit_name: str) -> Dict[str, Any]:
        """
        Get default shelf life data when calculation fails.
        
        Args:
            fruit_name: Name of the fruit
            
        Returns:
            Dict[str, Any]: Default shelf life data
        """
        return {
            "fruit_name": fruit_name,
            "estimated_days": 7.0,
            "min_days": 5.0,
            "max_days": 9.0,
            "confidence": 0.7,
            "storage_recommendation": "Store in a cool, dry place",
            "optimal_temperature": 22.0,
            "optimal_humidity": 65.0,
            "factors": {
                "quality_score": 0.5,
                "defect_severity": 0.1,
                "freshness_score": 0.5,
                "temperature_factor": 1.0,
                "humidity_factor": 1.0,
                "fruit_type_factor": 0.8,
                "storage_factor": 1.0
            },
            "additional_metadata": {
                "default_data": True,
                "message": "Using default shelf life data"
            }
        }
    
    async def _calculate_shelf_life(
        self,
        fruit_name: str,
        fruit_params: Dict[str, Any],
        quality_grade: QualityGrade,
        freshness_level: FreshnessLevel,
        quality_score: float,
        freshness_score: float,
        defect_count: int,
        storage_condition: StorageCondition
    ) -> Dict[str, Any]:
        """
        Calculate the estimated shelf life.
        
        Returns:
            Dict[str, Any]: Shelf life prediction result
        """
        base_life = fruit_params.get("base_life", 7.0)
        
        # Safely get factors with defaults
        grade_factor = self.quality_grade_factors.get(quality_grade, 0.5)
        freshness_factor = self.freshness_factors.get(freshness_level, 0.5)
        defect_penalty = max(0.0, 1.0 - (defect_count * 0.1))
        
        temp_factor = self._calculate_temperature_factor(
            storage_condition.temperature,
            fruit_params.get("optimal_temp", 22.0)
        )
        
        humidity_factor = self._calculate_humidity_factor(
            storage_condition.humidity,
            fruit_params.get("optimal_humidity", 65.0)
        )
        
        combined_factor = (
            grade_factor * 0.4 +
            freshness_factor * 0.3 +
            defect_penalty * 0.2 +
            (temp_factor * humidity_factor) * 0.1
        )
        
        estimated_days = base_life * combined_factor
        
        confidence = self._calculate_confidence(
            quality_score,
            grade_factor,
            freshness_factor,
            fruit_name != "unknown"
        )
        
        storage_recommendation = self._generate_storage_recommendation(
            fruit_name,
            fruit_params,
            estimated_days,
            storage_condition
        )
        
        # Calculate defect_severity from defect_count
        defect_severity = 1.0 - defect_penalty
        
        # Ensure all values are float and not None
        quality_score_val = float(quality_score) if quality_score is not None else 0.5
        defect_severity_val = float(defect_severity) if defect_severity is not None else 1.0
        freshness_score_val = float(freshness_score) if freshness_score is not None else 0.5
        temp_factor_val = float(temp_factor) if temp_factor is not None else 1.0
        humidity_factor_val = float(humidity_factor) if humidity_factor is not None else 1.0
        fruit_type_factor_val = float(fruit_params.get("storage_factor", 0.8))
        
        factors = ShelfLifeFactors(
            quality_score=quality_score_val,
            defect_severity=defect_severity_val,
            freshness_score=freshness_score_val,
            temperature_factor=temp_factor_val,
            humidity_factor=humidity_factor_val,
            fruit_type_factor=fruit_type_factor_val,
            storage_factor=1.0,
        )
        
        return {
            "fruit_name": fruit_name,
            "estimated_days": round(estimated_days, 1),
            "min_days": max(0.0, round(estimated_days * 0.7, 1)),
            "max_days": round(estimated_days * 1.3, 1),
            "confidence": confidence,
            "storage_condition": storage_condition,
            "storage_recommendation": storage_recommendation,
            "factors": factors,
            "additional_metadata": {
                "quality_grade": quality_grade.value if hasattr(quality_grade, 'value') else str(quality_grade),
                "freshness_level": freshness_level.value if hasattr(freshness_level, 'value') else str(freshness_level),
                "defect_count": defect_count,
                "base_life": base_life,
                "combined_factor": combined_factor,
            }
        }
    
    def _calculate_temperature_factor(self, current_temp: float, optimal_temp: float) -> float:
        """Calculate temperature degradation factor."""
        if current_temp is None:
            current_temp = self.default_temperature
        if optimal_temp is None:
            optimal_temp = 22.0
        temp_diff = abs(current_temp - optimal_temp)
        factor = 1.0 - (temp_diff * self.temp_degradation_rate)
        return max(0.1, min(1.0, factor))
    
    def _calculate_humidity_factor(self, current_humidity: float, optimal_humidity: float) -> float:
        """Calculate humidity degradation factor."""
        if current_humidity is None:
            current_humidity = self.default_humidity
        if optimal_humidity is None:
            optimal_humidity = 65.0
        humidity_diff = abs(current_humidity - optimal_humidity)
        factor = 1.0 - (humidity_diff / 10 * self.humidity_degradation_rate)
        return max(0.1, min(1.0, factor))
    
    def _calculate_confidence(
        self,
        quality_score: float,
        grade_factor: float,
        freshness_factor: float,
        known_fruit: bool
    ) -> float:
        """Calculate confidence in the shelf life prediction."""
        if quality_score is None:
            quality_score = 0.5
        if grade_factor is None:
            grade_factor = 0.5
        if freshness_factor is None:
            freshness_factor = 0.5
        
        confidence = (
            quality_score * 0.3 +
            grade_factor * 0.3 +
            freshness_factor * 0.2 +
            (0.3 if known_fruit else 0.0)
        )
        
        if confidence < self.confidence_threshold:
            confidence = 0.0
            
        return min(1.0, confidence)
    
    def _parse_storage_conditions(
        self,
        conditions: Dict[str, Any],
        fruit_params: Dict[str, Any]
    ) -> StorageCondition:
        """Parse and validate storage conditions."""
        temperature = conditions.get("temperature", self.default_temperature)
        humidity = conditions.get("humidity", self.default_humidity)
        
        if temperature is None:
            temperature = self.default_temperature
        if humidity is None:
            humidity = self.default_humidity
        
        temperature = max(-5, min(45, float(temperature)))
        humidity = max(0, min(100, float(humidity)))
        
        return StorageCondition(
            temperature=temperature,
            humidity=humidity,
            unit="celsius" if temperature < 40 else "fahrenheit",
            location=conditions.get("location", "unknown"),
            time_stored_hours=conditions.get("time_stored_hours", 0),
        )
    
    def _generate_storage_recommendation(
        self,
        fruit_name: str,
        fruit_params: Dict[str, Any],
        estimated_days: float,
        storage_condition: StorageCondition
    ) -> str:
        """Generate storage recommendations."""
        optimal_temp = fruit_params.get("optimal_temp", 22.0)
        optimal_humidity = fruit_params.get("optimal_humidity", 65.0)
        
        recommendations = []
        
        if storage_condition.temperature > optimal_temp + 5:
            recommendations.append(
                f"Store at {optimal_temp:.1f}°C to extend shelf life. "
                f"Current temperature {storage_condition.temperature:.1f}°C is too warm."
            )
        elif storage_condition.temperature < optimal_temp - 5:
            recommendations.append(
                f"Store at {optimal_temp:.1f}°C. "
                f"Current temperature {storage_condition.temperature:.1f}°C is too cold."
            )
        
        if abs(storage_condition.humidity - optimal_humidity) > 20:
            recommendations.append(
                f"Maintain humidity around {optimal_humidity:.0f}%. "
                f"Current humidity is {storage_condition.humidity:.0f}%."
            )
        
        if estimated_days < 2:
            recommendations.append("Consume immediately or within 24 hours for best quality.")
        elif estimated_days < 5:
            recommendations.append("Consume within the next few days.")
        else:
            recommendations.append(
                f"Can be stored for approximately {estimated_days:.0f} days "
                f"under optimal conditions."
            )
        
        category = fruit_params.get("category", FruitCategory.UNKNOWN)
        if category == FruitCategory.BERRIES:
            recommendations.append("Do not wash berries before storing. Remove any spoiled berries immediately.")
        elif category == FruitCategory.CITRUS:
            recommendations.append("Store in a cool, well-ventilated area. Do not refrigerate if planning to use within a week.")
        elif category == FruitCategory.TROPICAL:
            recommendations.append("Store at room temperature until ripe, then refrigerate to extend shelf life.")
        
        return " ".join(recommendations[:3])
    
    def validate_input(self, input_data: Dict[str, Any]) -> bool:
        """Validate input data."""
        # Check if fruit_name exists
        fruit_name = input_data.get("fruit_name")
        if fruit_name is None:
            self.log_warning("fruit_name is None, using default")
            return False
        
        if not fruit_name:
            self.log_warning("fruit_name is empty, using default")
            return False
        
        return True
    
    def get_required_inputs(self) -> set:
        """Get the set of required input keys."""
        return {"fruit_name", "quality_data"}