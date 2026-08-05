"""
FruitSense AI - Agents Package

This package contains all AI agents responsible for different aspects
of fruit analysis including detection, quality assessment, shelf life
prediction, RAG operations, recommendations, and reporting.
"""

from app.agents.base_agent import BaseAgent
from app.agents.detection_agent import DetectionAgent
from app.agents.quality_agent import QualityAgent
from app.agents.shelf_life_agent import ShelfLifeAgent
from app.agents.rag_agent import RAGAgent
from app.agents.recommendation_agent import RecommendationAgent
from app.agents.report_agent import ReportAgent

__all__ = [
    "BaseAgent",
    "DetectionAgent",
    "QualityAgent",
    "ShelfLifeAgent",
    "RAGAgent",
    "RecommendationAgent",
    "ReportAgent",
]

__version__ = "1.0.0"



