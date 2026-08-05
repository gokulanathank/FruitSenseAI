"""
FruitSense AI - Prompts Module

This module manages all prompt templates used throughout the FruitSense AI system.
"""

from typing import Any, Dict, List, Optional, Union
from enum import Enum
from datetime import datetime
import json
from loguru import logger


class PromptType(str, Enum):
    """Types of prompts supported by the system."""
    
    FRUIT_ANALYSIS = "fruit_analysis"
    QUALITY_ASSESSMENT = "quality_assessment"
    DEFECT_DETECTION = "defect_detection"
    STORAGE_RECOMMENDATION = "storage_recommendation"
    SELLING_RECOMMENDATION = "selling_recommendation"
    PRICING_RECOMMENDATION = "pricing_recommendation"
    SUMMARY_GENERATION = "summary_generation"
    EXPLANATION_GENERATION = "explanation_generation"
    REPORT_SECTION = "report_section"
    KNOWLEDGE_QUERY = "knowledge_query"
    CONTEXT_ENHANCEMENT = "context_enhancement"
    GENERAL = "general"
    CHAT = "chat"


class PromptTemplate:
    """Class representing a prompt template."""
    
    def __init__(
        self,
        template_id: str,
        name: str,
        prompt_type: PromptType,
        template: str,
        system_prompt: Optional[str] = None,
        version: str = "1.0.0",
        description: Optional[str] = None,
        variables: Optional[List[str]] = None,
    ) -> None:
        self.id = template_id
        self.name = name
        self.prompt_type = prompt_type
        self.template = template
        self.system_prompt = system_prompt
        self.version = version
        self.description = description
        self.variables = variables or []
        self.created_at = datetime.now()
        self.updated_at = datetime.now()


class PromptManager:
    """
    Manager for prompt templates.
    """
    
    def __init__(self) -> None:
        """Initialize the prompt manager."""
        self._templates: Dict[str, PromptTemplate] = {}
        self._load_default_templates()
        logger.info(f"PromptManager initialized with {len(self._templates)} templates")
    
    def _load_default_templates(self) -> None:
        """Load default prompt templates."""
        # General prompt
        self._register(PromptTemplate(
            template_id="general",
            name="General Purpose",
            prompt_type=PromptType.GENERAL,
            template="""{prompt}""",
            system_prompt="You are a helpful assistant for the FruitSense AI system.",
            variables=["prompt"],
            description="General purpose prompt"
        ))
        
        # Fruit Analysis
        self._register(PromptTemplate(
            template_id="fruit_analysis",
            name="Fruit Analysis",
            prompt_type=PromptType.FRUIT_ANALYSIS,
            template="""
            Analyze the following fruit information:
            
            Fruit: {fruit_name}
            Quality Grade: {quality_grade}
            Freshness: {freshness_level}
            Score: {quality_score}
            Defects: {defects}
            
            Provide a detailed analysis.
            """,
            system_prompt="You are a fruit quality expert.",
            variables=["fruit_name", "quality_grade", "freshness_level", "quality_score", "defects"],
            description="Fruit analysis prompt"
        ))
        
        # Quality Assessment
        self._register(PromptTemplate(
            template_id="quality_assessment",
            name="Quality Assessment",
            prompt_type=PromptType.QUALITY_ASSESSMENT,
            template="""
            Assess the quality of this {fruit_name}.
            
            Quality Score: {quality_score}
            Freshness: {freshness_level}
            Defects: {defects}
            
            Provide quality assessment.
            """,
            system_prompt="You are a quality control expert.",
            variables=["fruit_name", "quality_score", "freshness_level", "defects"],
            description="Quality assessment prompt"
        ))
        
        # Storage Recommendation
        self._register(PromptTemplate(
            template_id="storage_recommendation",
            name="Storage Recommendation",
            prompt_type=PromptType.STORAGE_RECOMMENDATION,
            template="""
            Provide storage recommendations for {fruit_name}.
            
            Quality: {quality_grade}
            Shelf Life: {shelf_life} days
            Conditions: {conditions}
            
            Provide storage recommendations.
            """,
            system_prompt="You are a storage expert.",
            variables=["fruit_name", "quality_grade", "shelf_life", "conditions"],
            description="Storage recommendations prompt"
        ))
        
        # Selling Recommendation
        self._register(PromptTemplate(
            template_id="selling_recommendation",
            name="Selling Recommendation",
            prompt_type=PromptType.SELLING_RECOMMENDATION,
            template="""
            Provide selling recommendations for {fruit_name}.
            
            Quality: {quality_grade}
            Shelf Life: {shelf_life} days
            Price: {price}
            Market: {market_conditions}
            
            Provide selling recommendations.
            """,
            system_prompt="You are a market expert.",
            variables=["fruit_name", "quality_grade", "shelf_life", "price", "market_conditions"],
            description="Selling recommendations prompt"
        ))
        
        # Summary Generation
        self._register(PromptTemplate(
            template_id="summary_generation",
            name="Summary Generation",
            prompt_type=PromptType.SUMMARY_GENERATION,
            template="""
            Generate a summary for this fruit analysis.
            
            Fruit: {fruit_name}
            Quality: {quality_grade}
            Shelf Life: {shelf_life} days
            Recommendations: {recommendations}
            
            Provide a concise summary.
            """,
            system_prompt="You are a technical writer.",
            variables=["fruit_name", "quality_grade", "shelf_life", "recommendations"],
            description="Summary generation prompt"
        ))
        
        # Explanation Generation
        self._register(PromptTemplate(
            template_id="explanation_generation",
            name="Explanation Generation",
            prompt_type=PromptType.EXPLANATION_GENERATION,
            template="""
            Explain this AI decision.
            
            Fruit: {fruit_name}
            Decision: {decision}
            Confidence: {confidence}
            Evidence: {evidence}
            
            Provide a clear explanation.
            """,
            system_prompt="You are an AI explainability expert.",
            variables=["fruit_name", "decision", "confidence", "evidence"],
            description="Decision explanation prompt"
        ))
        
        # Knowledge Query
        self._register(PromptTemplate(
            template_id="knowledge_query",
            name="Knowledge Query",
            prompt_type=PromptType.KNOWLEDGE_QUERY,
            template="""
            Answer this question about {fruit_name}.
            
            Question: {query}
            Context: {context}
            
            Provide a knowledgeable answer.
            """,
            system_prompt="You are a fruit knowledge expert.",
            variables=["fruit_name", "query", "context"],
            description="Knowledge query prompt"
        ))
    
    def _register(self, template: PromptTemplate) -> None:
        """Register a prompt template."""
        self._templates[template.id] = template
        logger.debug(f"Registered prompt template: {template.id}")
    
    def get_template(self, template_id: str) -> Optional[PromptTemplate]:
        """Get a template by ID."""
        return self._templates.get(template_id)
    
    def get_templates_by_type(self, prompt_type: PromptType) -> List[PromptTemplate]:
        """Get all templates of a specific type."""
        return [t for t in self._templates.values() if t.prompt_type == prompt_type]
    
    def render(
        self,
        template_id: str,
        variables: Dict[str, Any],
        include_system: bool = True
    ) -> Dict[str, str]:
        """Render a template with variables."""
        template = self.get_template(template_id)
        if not template:
            raise ValueError(f"Template not found: {template_id}")
        
        # Check for missing variables
        for var in template.variables:
            if var not in variables:
                variables[var] = f"<{var}_not_provided>"
        
        try:
            rendered = template.template.format(**variables)
        except KeyError as e:
            raise ValueError(f"Missing variable in template: {e}")
        
        result = {"prompt": rendered}
        if include_system and template.system_prompt:
            result["system_prompt"] = template.system_prompt
        
        return result
    
    def list_templates(self) -> List[Dict[str, Any]]:
        """List all registered templates."""
        return [
            {
                "id": t.id,
                "name": t.name,
                "type": t.prompt_type.value,
                "version": t.version,
                "description": t.description,
                "variables": t.variables,
            }
            for t in self._templates.values()
        ]


# Singleton instance
prompts = PromptManager()


# Convenience functions
def get_prompt_manager() -> PromptManager:
    """Get the prompt manager instance."""
    return prompts


__all__ = [
    "PromptManager",
    "PromptTemplate",
    "PromptType",
    "get_prompt_manager",
]



