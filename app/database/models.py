"""
FruitSense AI - Database Models

This module defines SQLAlchemy ORM models for the FruitSense AI system.
"""

from typing import Optional, List, Dict, Any
from datetime import datetime
from enum import Enum
from sqlalchemy import (
    Column, Integer, String, Float, Boolean, DateTime, Text, 
    JSON, ForeignKey, Enum as SQLEnum, Index, Table, UniqueConstraint
)
from sqlalchemy.orm import relationship, backref
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.dialects.sqlite import JSON as SQLiteJSON

from app.database.database import Base


class AnalysisStatus(str, Enum):
    """Analysis status enum."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class QualityGrade(str, Enum):
    """Quality grade enum."""
    EXCELLENT = "excellent"
    GOOD = "good"
    FAIR = "fair"
    POOR = "poor"
    ROTTEN = "rotten"
    UNKNOWN = "unknown"


class FreshnessLevel(str, Enum):
    """Freshness level enum."""
    EXCELLENT = "excellent"
    FRESH = "fresh"
    PARTIALLY_FRESH = "partially_fresh"
    STALE = "stale"
    ROTTEN = "rotten"
    UNKNOWN = "unknown"


class ReportFormat(str, Enum):
    """Report format enum."""
    JSON = "json"
    HTML = "html"
    MARKDOWN = "markdown"
    PDF = "pdf"


class User(Base):
    """User model."""
    
    __tablename__ = "users"
    
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(100), unique=True, nullable=False, index=True)
    email = Column(String(255), unique=True, nullable=False, index=True)
    hashed_password = Column(String(255), nullable=False)
    full_name = Column(String(255))
    is_active = Column(Boolean, default=True)
    is_admin = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    last_login = Column(DateTime)
    preferences = Column(JSON, default={})
    
    # Relationships
    analyses = relationship("Analysis", back_populates="user", cascade="all, delete-orphan")
    feedback = relationship("UserFeedback", back_populates="user", cascade="all, delete-orphan")
    
    __table_args__ = (
        Index("ix_users_username_email", "username", "email"),
    )


class Analysis(Base):
    """Analysis model."""
    
    __tablename__ = "analyses"
    
    id = Column(Integer, primary_key=True, index=True)
    execution_id = Column(String(50), unique=True, nullable=False, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    fruit_name = Column(String(100), nullable=False)
    image_path = Column(String(500))
    image_hash = Column(String(64))
    status = Column(SQLEnum(AnalysisStatus), default=AnalysisStatus.PENDING)
    
    # Options
    include_quality = Column(Boolean, default=True)
    include_shelf_life = Column(Boolean, default=True)
    include_recommendations = Column(Boolean, default=True)
    include_explanations = Column(Boolean, default=True)
    
    # Timing
    started_at = Column(DateTime)
    completed_at = Column(DateTime)
    execution_time_ms = Column(Float)
    
    # Metadata
    confidence = Column(Float)
    summary = Column(Text)
    error_message = Column(Text)
    
    # Additional data
    metadata = Column(JSON, default={})
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    user = relationship("User", back_populates="analyses")
    results = relationship("AnalysisResult", back_populates="analysis", cascade="all, delete-orphan")
    detection = relationship("Detection", back_populates="analysis", uselist=False, cascade="all, delete-orphan")
    quality = relationship("QualityAssessment", back_populates="analysis", uselist=False, cascade="all, delete-orphan")
    shelf_life = relationship("ShelfLifePrediction", back_populates="analysis", uselist=False, cascade="all, delete-orphan")
    recommendations = relationship("Recommendation", back_populates="analysis", uselist=False, cascade="all, delete-orphan")
    report = relationship("Report", back_populates="analysis", uselist=False, cascade="all, delete-orphan")
    feedback = relationship("UserFeedback", back_populates="analysis", cascade="all, delete-orphan")
    
    __table_args__ = (
        Index("ix_analyses_user_id_status", "user_id", "status"),
        Index("ix_analyses_fruit_name_created_at", "fruit_name", "created_at"),
    )


class AnalysisResult(Base):
    """Analysis result model."""
    
    __tablename__ = "analysis_results"
    
    id = Column(Integer, primary_key=True, index=True)
    analysis_id = Column(Integer, ForeignKey("analyses.id"), nullable=False)
    step = Column(String(50), nullable=False)  # detection, quality, shelf_life, recommendations, report
    data = Column(JSON, nullable=False)
    confidence = Column(Float)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    analysis = relationship("Analysis", back_populates="results")


class Detection(Base):
    """Detection model."""
    
    __tablename__ = "detections"
    
    id = Column(Integer, primary_key=True, index=True)
    analysis_id = Column(Integer, ForeignKey("analyses.id"), nullable=False)
    
    # Detection results
    num_fruits = Column(Integer)
    detected_fruits = Column(JSON)  # List of detected fruits
    inference_time_ms = Column(Float)
    image_shape = Column(JSON)
    
    # Metadata
    model_name = Column(String(100))
    confidence_threshold = Column(Float)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    analysis = relationship("Analysis", back_populates="detection")


class QualityAssessment(Base):
    """Quality assessment model."""
    
    __tablename__ = "quality_assessments"
    
    id = Column(Integer, primary_key=True, index=True)
    analysis_id = Column(Integer, ForeignKey("analyses.id"), nullable=False)
    
    # Quality results
    quality_grade = Column(SQLEnum(QualityGrade), default=QualityGrade.UNKNOWN)
    freshness_level = Column(SQLEnum(FreshnessLevel), default=FreshnessLevel.UNKNOWN)
    quality_score = Column(Float)
    defect_count = Column(Integer, default=0)
    defects = Column(JSON, default=[])  # List of defects
    confidence = Column(Float)
    
    # Detailed analysis
    color_analysis = Column(JSON)
    texture_analysis = Column(JSON)
    
    # Metadata
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    analysis = relationship("Analysis", back_populates="quality")


class ShelfLifePrediction(Base):
    """Shelf life prediction model."""
    
    __tablename__ = "shelf_life_predictions"
    
    id = Column(Integer, primary_key=True, index=True)
    analysis_id = Column(Integer, ForeignKey("analyses.id"), nullable=False)
    
    # Prediction results
    estimated_days = Column(Float)
    min_days = Column(Float)
    max_days = Column(Float)
    confidence = Column(Float)
    
    # Storage conditions
    temperature = Column(Float)
    humidity = Column(Float)
    storage_recommendation = Column(Text)
    
    # Factors
    factors = Column(JSON)
    
    # Metadata
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    analysis = relationship("Analysis", back_populates="shelf_life")


class Recommendation(Base):
    """Recommendation model."""
    
    __tablename__ = "recommendations"
    
    id = Column(Integer, primary_key=True, index=True)
    analysis_id = Column(Integer, ForeignKey("analyses.id"), nullable=False)
    
    # Storage recommendations
    storage_temperature = Column(Float)
    storage_humidity = Column(Float)
    storage_duration_days = Column(Float)
    storage_priority = Column(String(20))
    storage_recommendations = Column(JSON, default=[])
    
    # Selling recommendations
    selling_price = Column(Float)
    selling_urgency = Column(String(20))
    selling_strategy = Column(Text)
    selling_recommendations = Column(JSON, default=[])
    
    # Overall
    overall_priority = Column(String(20))
    summary = Column(Text)
    confidence = Column(Float)
    
    # Metadata
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    analysis = relationship("Analysis", back_populates="recommendations")


class Report(Base):
    """Report model."""
    
    __tablename__ = "reports"
    
    id = Column(Integer, primary_key=True, index=True)
    analysis_id = Column(Integer, ForeignKey("analyses.id"), nullable=False)
    
    # Report details
    report_id = Column(String(50), unique=True, nullable=False, index=True)
    title = Column(String(255), nullable=False)
    format = Column(SQLEnum(ReportFormat), default=ReportFormat.JSON)
    
    # Content
    summary = Column(Text)
    content = Column(JSON)
    size_bytes = Column(Integer)
    checksum = Column(String(64))
    
    # Metadata
    include_explanations = Column(Boolean, default=True)
    include_visualizations = Column(Boolean, default=True)
    version = Column(String(20), default="1.0.0")
    
    # Status
    is_archived = Column(Boolean, default=False)
    download_count = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    analysis = relationship("Analysis", back_populates="report")


class UserFeedback(Base):
    """User feedback model."""
    
    __tablename__ = "user_feedback"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    analysis_id = Column(Integer, ForeignKey("analyses.id"), nullable=True)
    
    # Feedback details
    rating = Column(Integer)  # 1-5
    comment = Column(Text)
    category = Column(String(50))
    
    # Metadata
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    user = relationship("User", back_populates="feedback")
    analysis = relationship("Analysis", back_populates="feedback")
    
    __table_args__ = (
        Index("ix_feedback_user_id_created_at", "user_id", "created_at"),
        Index("ix_feedback_analysis_id", "analysis_id"),
    )


class SystemMetrics(Base):
    """System metrics model."""
    
    __tablename__ = "system_metrics"
    
    id = Column(Integer, primary_key=True, index=True)
    
    # CPU metrics
    cpu_percent = Column(Float)
    cpu_count = Column(Integer)
    
    # Memory metrics
    memory_total_mb = Column(Float)
    memory_available_mb = Column(Float)
    memory_percent = Column(Float)
    
    # Disk metrics
    disk_total_mb = Column(Float)
    disk_free_mb = Column(Float)
    disk_percent = Column(Float)
    
    # Application metrics
    active_executions = Column(Integer)
    total_executions = Column(Integer)
    successful_executions = Column(Integer)
    failed_executions = Column(Integer)
    avg_execution_time_ms = Column(Float)
    
    # Database metrics
    db_connections = Column(Integer)
    db_connection_pool_size = Column(Integer)
    
    # Timestamp
    recorded_at = Column(DateTime, default=datetime.utcnow, index=True)
    
    __table_args__ = (
        Index("ix_system_metrics_recorded_at", "recorded_at"),
    )


class KnowledgeDocument(Base):
    """Knowledge document model for RAG."""
    
    __tablename__ = "knowledge_documents"
    
    id = Column(Integer, primary_key=True, index=True)
    document_id = Column(String(50), unique=True, nullable=False, index=True)
    content = Column(Text, nullable=False)
    
    # Metadata
    fruit_name = Column(String(100), index=True)
    category = Column(String(50))
    source = Column(String(255))
    metadata = Column(JSON, default={})
    
    # Embedding
    embedding = Column(JSON, nullable=True)  # Store embedding as JSON array
    
    # Tracking
    chunk_index = Column(Integer)
    total_chunks = Column(Integer)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    is_active = Column(Boolean, default=True)
    
    __table_args__ = (
        Index("ix_knowledge_fruit_name_category", "fruit_name", "category"),
        Index("ix_knowledge_created_at", "created_at"),
    )



