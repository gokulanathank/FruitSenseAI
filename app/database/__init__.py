"""
FruitSense AI - Database Package

This package provides database connectivity, ORM models, and data management
for the FruitSense AI system using SQLAlchemy.
"""

from app.database.database import (
    DatabaseManager,
    get_session,
    get_db,
    init_db,
    close_db,
    Base,
    SessionLocal,
    engine,
)

from app.database.models import (
    Analysis,
    AnalysisResult,
    Detection,
    QualityAssessment,
    ShelfLifePrediction,
    Recommendation,
    Report,
    User,
    UserFeedback,
    SystemMetrics,
    KnowledgeDocument,
)

from app.database.history import (
    HistoryManager,
    AnalysisHistory,
    UserActivity,
    QueryHistory,
)

__all__ = [
    # Database
    "DatabaseManager",
    "get_session",
    "get_db",
    "init_db",
    "close_db",
    "Base",
    "SessionLocal",
    "engine",
    
    # Models
    "Analysis",
    "AnalysisResult",
    "Detection",
    "QualityAssessment",
    "ShelfLifePrediction",
    "Recommendation",
    "Report",
    "User",
    "UserFeedback",
    "SystemMetrics",
    "KnowledgeDocument",
    
    # History
    "HistoryManager",
    "AnalysisHistory",
    "UserActivity",
    "QueryHistory",
]

__version__ = "1.0.0"



