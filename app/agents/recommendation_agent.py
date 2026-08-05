"""
FruitSense AI - Recommendation Agent Module

This agent provides comprehensive storage and selling recommendations
based on fruit quality assessment, shelf life predictions, and market knowledge.
"""

import asyncio
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime
from loguru import logger

from app.agents.base_agent import BaseAgent, AgentResult
from app.schemas.recommendation import (
    RecommendationResult,
    StorageRecommendation,
    SellingRecommendation,
    PricingStrategy,
)


class RecommendationAgent(BaseAgent):
    """
    Agent for generating storage and selling recommendations.
    
    This agent combines quality assessment, shelf life predictions,
    and market knowledge to provide actionable recommendations.
    """
    
    def __init__(self, config: Dict[str, Any], **kwargs) -> None:
        """
        Initialize the RecommendationAgent with configuration.
        
        Args:
            config: Configuration dictionary
        """
        super().__init__(config)
        self.dependencies = kwargs
        self.shelf_life_agent = kwargs.get("shelf_life_agent")
        self.rag_agent = kwargs.get("rag_agent")
        
        # Configuration parameters
        self.market_factors_enabled = config.get("market_factors_enabled", True)
        self.llm_enabled = config.get("llm_enabled", True)
        self.llm_model = config.get("llm_model", "gemini-2.0-flash")
        
        # Market pricing database
        self.market_pricing = self._initialize_market_pricing()
        
        # Seasonal factors
        self.seasonal_factors = self._initialize_seasonal_factors()
        
        self.log_info("RecommendationAgent initialized successfully")
    
    def _initialize_market_pricing(self) -> Dict[str, Dict[str, Any]]:
        """Initialize market pricing database."""
        return {
            "apple": {
                "base_price": 1.99,
                "quality_premium": 0.30,
                "seasonality": "fall",
                "demand_factor": 0.8,
                "shelf_life_multiplier": 1.0,
            },
            "banana": {
                "base_price": 0.69,
                "quality_premium": 0.20,
                "seasonality": "year-round",
                "demand_factor": 0.9,
                "shelf_life_multiplier": 0.7,
            },
            "orange": {
                "base_price": 1.29,
                "quality_premium": 0.25,
                "seasonality": "winter",
                "demand_factor": 0.85,
                "shelf_life_multiplier": 1.2,
            },
            "strawberry": {
                "base_price": 3.99,
                "quality_premium": 0.50,
                "seasonality": "spring",
                "demand_factor": 0.9,
                "shelf_life_multiplier": 0.5,
            },
            "grape": {
                "base_price": 2.99,
                "quality_premium": 0.40,
                "seasonality": "late-summer",
                "demand_factor": 0.7,
                "shelf_life_multiplier": 0.6,
            },
            "watermelon": {
                "base_price": 4.99,
                "quality_premium": 0.35,
                "seasonality": "summer",
                "demand_factor": 0.95,
                "shelf_life_multiplier": 1.0,
            },
            "mango": {
                "base_price": 2.49,
                "quality_premium": 0.30,
                "seasonality": "summer",
                "demand_factor": 0.85,
                "shelf_life_multiplier": 0.7,
            },
            "peach": {
                "base_price": 2.99,
                "quality_premium": 0.45,
                "seasonality": "summer",
                "demand_factor": 0.8,
                "shelf_life_multiplier": 0.6,
            },
        }
    
    def _initialize_seasonal_factors(self) -> Dict[str, Dict[str, float]]:
        """Initialize seasonal factors for recommendations."""
        current_month = datetime.now().month
        season = self._get_season(current_month)
        
        return {
            "spring": {"demand_multiplier": 1.1, "price_multiplier": 1.05},
            "summer": {"demand_multiplier": 1.2, "price_multiplier": 1.1},
            "fall": {"demand_multiplier": 0.9, "price_multiplier": 0.95},
            "winter": {"demand_multiplier": 0.8, "price_multiplier": 0.9},
            "year-round": {"demand_multiplier": 1.0, "price_multiplier": 1.0},
        }
    
    def _get_season(self, month: int) -> str:
        """Get the season for a given month."""
        if 3 <= month <= 5:
            return "spring"
        elif 6 <= month <= 8:
            return "summer"
        elif 9 <= month <= 11:
            return "fall"
        else:
            return "winter"
    
    async def process(self, input_data: Dict[str, Any]) -> AgentResult:
        """
        Process the input data and generate recommendations.
        
        Args:
            input_data: Dictionary containing:
                - fruit_name: Name of the fruit
                - quality_data: Quality assessment results
                - shelf_life_data: Shelf life prediction results (optional)
                - market_conditions: Optional market conditions
                
        Returns:
            AgentResult: Recommendation results
        """
        start_time = asyncio.get_event_loop().time()
        success = False
        result_data = {}
        
        try:
            if not self.validate_input(input_data):
                return AgentResult(
                    success=False,
                    error="Invalid input data",
                    execution_time_ms=0.0,
                    agent_id=self.agent_id
                )
            
            # FIX: Ensure fruit_name is not None and is string
            fruit_name = input_data.get("fruit_name")
            if fruit_name is None:
                fruit_name = "unknown"
            fruit_name = fruit_name.lower()
            
            quality_data = input_data.get("quality_data")
            if quality_data is None:
                quality_data = {}
            
            shelf_life_data = input_data.get("shelf_life_data")
            if shelf_life_data is None:
                shelf_life_data = {}
            
            market_conditions = input_data.get("market_conditions")
            if market_conditions is None:
                market_conditions = {}
            
            pricing_data = self.market_pricing.get(fruit_name, {
                "base_price": 1.99,
                "quality_premium": 0.30,
                "seasonality": "year-round",
                "demand_factor": 0.8,
                "shelf_life_multiplier": 1.0,
            })
            
            storage_rec = await self._generate_storage_recommendation(
                fruit_name,
                quality_data,
                shelf_life_data
            )
            
            selling_rec = await self._generate_selling_recommendation(
                fruit_name,
                quality_data,
                shelf_life_data,
                pricing_data,
                market_conditions
            )
            
            recommendation_result = self._compile_recommendations(
                fruit_name,
                storage_rec,
                selling_rec
            )
            
            result_data = recommendation_result
            success = True
            
            self.log_info(f"Recommendations generated for {fruit_name}")
            
        except Exception as e:
            self.log_error(f"Recommendation generation failed: {e}", exc_info=True)
            result_data = {"error": str(e)}
            
        finally:
            execution_time_ms = (asyncio.get_event_loop().time() - start_time) * 1000
            self.update_metrics(success, execution_time_ms)
            
            return AgentResult(
                success=success,
                data=result_data,
                error=None if success else result_data.get("error"),
                execution_time_ms=execution_time_ms,
                agent_id=self.agent_id
            )
    
    async def _generate_storage_recommendation(
        self,
        fruit_name: str,
        quality_data: Dict[str, Any],
        shelf_life_data: Dict[str, Any]
    ) -> StorageRecommendation:
        """Generate storage recommendations."""
        quality_grade = quality_data.get("quality_grade")
        if quality_grade is None:
            quality_grade = "unknown"
        
        freshness_level = quality_data.get("freshness_level")
        if freshness_level is None:
            freshness_level = "unknown"
        
        quality_score = quality_data.get("quality_score")
        if quality_score is None:
            quality_score = 0.5
        
        estimated_days = shelf_life_data.get("estimated_days")
        if estimated_days is None:
            estimated_days = 7.0
        
        confidence = shelf_life_data.get("confidence")
        if confidence is None:
            confidence = 0.5
        
        priority = self._determine_priority(estimated_days, quality_score, confidence)
        
        recommendations = []
        
        if quality_grade in ["excellent", "good"]:
            recommendations.append(
                "Fruit is in excellent condition. Maintain optimal storage "
                "conditions to preserve quality."
            )
        elif quality_grade in ["fair"]:
            recommendations.append(
                "Fruit shows some signs of degradation. Consider consuming "
                "or selling within the next few days."
            )
        elif quality_grade in ["poor", "rotten"]:
            recommendations.append(
                "Fruit quality is poor. Immediate action required to prevent "
                "complete spoilage."
            )
        
        if freshness_level in ["excellent", "fresh"]:
            recommendations.append(
                "Store in a cool, dry place with good air circulation."
            )
        elif freshness_level in ["partially_fresh", "stale"]:
            recommendations.append(
                "Store in refrigeration to slow down deterioration."
            )
        
        if estimated_days < 2:
            recommendations.append(
                "CRITICAL: Consume or sell immediately. Shelf life is very limited."
            )
        elif estimated_days < 5:
            recommendations.append(
                "Consume or sell within 2-3 days for optimal quality."
            )
        else:
            recommendations.append(
                f"Can be stored for approximately {int(estimated_days)} days "
                "under optimal conditions."
            )
        
        if fruit_name in ["strawberry", "raspberry", "blueberry", "blackberry"]:
            recommendations.append(
                "Berries are highly perishable. Do not wash before storing. "
                "Remove any damaged berries immediately."
            )
        elif fruit_name in ["banana", "mango", "papaya"]:
            recommendations.append(
                "Tropical fruits should be stored at room temperature until ripe, "
                "then refrigerated to extend shelf life."
            )
        elif fruit_name in ["apple", "pear"]:
            recommendations.append(
                "Pome fruits can be stored for extended periods. Keep in a cool, "
                "dark place or refrigerate for maximum shelf life."
            )
        
        return StorageRecommendation(
            fruit_name=fruit_name,
            recommendations=recommendations[:5],
            priority=priority,
            estimated_shelf_life_days=estimated_days,
            optimal_temperature=shelf_life_data.get("optimal_temperature", 22.0),
            optimal_humidity=shelf_life_data.get("optimal_humidity", 65.0),
            confidence=confidence,
            priority_level=priority,
        )
    
    async def _generate_selling_recommendation(
        self,
        fruit_name: str,
        quality_data: Dict[str, Any],
        shelf_life_data: Dict[str, Any],
        pricing_data: Dict[str, Any],
        market_conditions: Dict[str, Any]
    ) -> SellingRecommendation:
        """Generate selling recommendations."""
        quality_score = quality_data.get("quality_score")
        if quality_score is None:
            quality_score = 0.5
        
        estimated_days = shelf_life_data.get("estimated_days")
        if estimated_days is None:
            estimated_days = 7.0
        
        base_price = pricing_data.get("base_price", 1.99)
        quality_premium = pricing_data.get("quality_premium", 0.30)
        demand_factor = pricing_data.get("demand_factor", 0.8)
        shelf_life_multiplier = pricing_data.get("shelf_life_multiplier", 1.0)
        
        quality_adjustment = quality_score * quality_premium
        
        season = self._get_season(datetime.now().month)
        seasonal_factor = self.seasonal_factors.get(season, {"price_multiplier": 1.0})
        seasonal_multiplier = seasonal_factor["price_multiplier"]
        
        shelf_life_adjustment = min(1.0, estimated_days / 7.0)
        
        recommended_price = (
            base_price * 
            (1 + quality_adjustment) * 
            seasonal_multiplier * 
            (0.8 + 0.2 * shelf_life_adjustment)
        )
        
        urgency = "high" if estimated_days < 3 else "medium" if estimated_days < 7 else "low"
        
        strategy = PricingStrategy(
            recommended_price=round(recommended_price, 2),
            minimum_price=round(recommended_price * 0.7, 2),
            maximum_price=round(recommended_price * 1.3, 2),
            strategy_description=self._generate_pricing_strategy_description(
                fruit_name, quality_score, estimated_days
            )
        )
        
        selling_recommendations = self._generate_selling_recommendations(
            fruit_name,
            quality_score,
            estimated_days,
            urgency
        )
        
        return SellingRecommendation(
            fruit_name=fruit_name,
            recommended_price=recommended_price,
            minimum_price=recommended_price * 0.7,
            maximum_price=recommended_price * 1.3,
            pricing_strategy=strategy,
            urgency=urgency,
            selling_recommendations=selling_recommendations,
            market_conditions=market_conditions,
            confidence=min(1.0, quality_score + 0.1),
            additional_metadata={
                "seasonal_multiplier": seasonal_multiplier,
                "quality_adjustment": quality_adjustment,
                "base_price": base_price,
                "demand_factor": demand_factor,
            }
        )
    
    def _generate_pricing_strategy_description(
        self,
        fruit_name: str,
        quality_score: float,
        estimated_days: float
    ) -> str:
        """Generate a pricing strategy description."""
        if quality_score > 0.8 and estimated_days > 5:
            return (
                f"Premium pricing recommended for high-quality {fruit_name}. "
                f"Command top market prices due to excellent condition and "
                f"good shelf life."
            )
        elif quality_score > 0.6 and estimated_days > 3:
            return (
                f"Standard pricing recommended for good quality {fruit_name}. "
                f"Price competitively to ensure quick turnover."
            )
        elif quality_score > 0.4:
            return (
                f"Discount pricing recommended for {fruit_name}. "
                f"Focus on quick sale due to quality concerns."
            )
        else:
            return (
                f"Clearance pricing recommended for {fruit_name}. "
                f"Liquidate quickly to minimize losses."
            )
    
    def _generate_selling_recommendations(
        self,
        fruit_name: str,
        quality_score: float,
        estimated_days: float,
        urgency: str
    ) -> List[str]:
        """Generate specific selling recommendations."""
        recommendations = []
        
        if urgency == "high":
            recommendations.append(
                "URGENT: Sell immediately. Consider aggressive pricing "
                "or promotional offers to clear stock quickly."
            )
        elif urgency == "medium":
            recommendations.append(
                "Sell within the next 3-5 days. Monitor quality daily "
                "and adjust pricing if needed."
            )
        else:
            recommendations.append(
                "Can be sold over the next week or more. Take advantage "
                "of the longer shelf life for better pricing."
            )
        
        if quality_score > 0.8:
            recommendations.append(
                "Highlight premium quality in marketing. Emphasize freshness "
                "and visual appeal for higher pricing."
            )
        elif quality_score > 0.6:
            recommendations.append(
                "Emphasize value-for-money in marketing. Focus on quality "
                "at a competitive price point."
            )
        else:
            recommendations.append(
                "Focus on price-driven sales. Consider bundling with other "
                "products or value-added packaging."
            )
        
        if fruit_name in ["strawberry", "raspberry", "blueberry", "blackberry"]:
            recommendations.append(
                "Berries should be sold quickly. Consider smaller packaging "
                "sizes for easier turnover."
            )
        elif fruit_name in ["banana", "mango", "papaya"]:
            recommendations.append(
                "Tropical fruits appeal to different markets. Consider "
                "ethnic markets or specialty stores for better pricing."
            )
        elif fruit_name in ["apple", "pear"]:
            recommendations.append(
                "Pome fruits can be sold over a longer period. Consider "
                "bulk sales to institutions or processors."
            )
        
        return recommendations[:5]
    
    def _determine_priority(
        self,
        estimated_days: float,
        quality_score: float,
        confidence: float
    ) -> str:
        """Determine the priority level of recommendations."""
        if estimated_days < 1 or quality_score < 0.2:
            return "critical"
        elif estimated_days < 3 or quality_score < 0.4:
            return "high"
        elif estimated_days < 7 or quality_score < 0.6:
            return "medium"
        else:
            return "low"
    
    def _compile_recommendations(
        self,
        fruit_name: str,
        storage_rec: StorageRecommendation,
        selling_rec: SellingRecommendation
    ) -> Dict[str, Any]:
        """Compile all recommendations into a comprehensive result."""
        priorities = [storage_rec.priority, selling_rec.urgency]
        overall_priority = "high" if "critical" in priorities or "high" in priorities else "medium"
        
        all_recommendations = (
            storage_rec.recommendations + 
            selling_rec.selling_recommendations
        )
        
        return {
            "fruit_name": fruit_name,
            "storage_recommendation": storage_rec,
            "selling_recommendation": selling_rec,
            "overall_priority": overall_priority,
            "summary": self._generate_summary(
                fruit_name,
                storage_rec,
                selling_rec
            ),
            "additional_knowledge": {},
            "confidence": selling_rec.confidence,
            "timestamp": datetime.now(),
        }
    
    def _generate_summary(
        self,
        fruit_name: str,
        storage_rec: StorageRecommendation,
        selling_rec: SellingRecommendation
    ) -> str:
        """Generate a human-readable summary of recommendations."""
        summary_parts = [
            f"Recommendations for {fruit_name.title()}:",
            "",
            "Storage:",
        ]
        
        for rec in storage_rec.recommendations[:3]:
            summary_parts.append(f"  • {rec}")
        
        summary_parts.extend([
            "",
            "Selling:",
        ])
        
        for rec in selling_rec.selling_recommendations[:3]:
            summary_parts.append(f"  • {rec}")
        
        summary_parts.extend([
            "",
            f"Recommended Price: ${selling_rec.recommended_price:.2f}",
            f"Price Range: ${selling_rec.minimum_price:.2f} - ${selling_rec.maximum_price:.2f}",
        ])
        
        summary_parts.append("")
        if storage_rec.priority in ["critical", "high"]:
            summary_parts.append("⚠️ HIGH PRIORITY: Action required immediately!")
        else:
            summary_parts.append("ℹ️ Moderate priority: Action recommended soon.")
        
        return "\n".join(summary_parts)
    
    def validate_input(self, input_data: Dict[str, Any]) -> bool:
        """Validate input data."""
        # FIX: Check if fruit_name exists and is not None
        fruit_name = input_data.get("fruit_name")
        if fruit_name is None:
            self.log_error("fruit_name is required")
            return False
        
        if not fruit_name:
            self.log_error("fruit_name cannot be empty")
            return False
        
        # FIX: Check if quality_data exists and is not None
        quality_data = input_data.get("quality_data")
        if quality_data is None:
            self.log_error("quality_data is required")
            return False
        
        return True
    
    def get_required_inputs(self) -> set:
        """Get the set of required input keys."""
        return {"fruit_name", "quality_data"}