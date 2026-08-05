"""
FruitSense AI - History Module

This module provides history tracking and management for analyses,
user activity, and queries using SQLAlchemy.
"""

from typing import Optional, List, Dict, Any, Tuple
from datetime import datetime, timedelta
from sqlalchemy import desc, and_, or_, func
from sqlalchemy.orm import Session, joinedload
from loguru import logger

from app.database.database import get_session
from app.database.models import (
    Analysis,
    AnalysisResult,
    User,
    UserFeedback,
    SystemMetrics,
    AnalysisStatus,
)


class HistoryManager:
    """
    Manager for tracking and retrieving history data.
    
    This class handles analysis history, user activity tracking,
    and query history management.
    """
    
    def __init__(self, session: Optional[Session] = None):
        """
        Initialize the history manager.
        
        Args:
            session: Optional SQLAlchemy session
        """
        self._session = session or get_session()
    
    def get_session(self) -> Session:
        """
        Get the current session.
        
        Returns:
            Session: SQLAlchemy session
        """
        return self._session
    
    # ============================================================
    # Analysis History
    # ============================================================
    
    def create_analysis(
        self,
        fruit_name: str,
        user_id: Optional[int] = None,
        image_path: Optional[str] = None,
        image_hash: Optional[str] = None,
        include_quality: bool = True,
        include_shelf_life: bool = True,
        include_recommendations: bool = True,
        include_explanations: bool = True,
        execution_id: Optional[str] = None,
    ) -> Analysis:
        """
        Create a new analysis record.
        
        Args:
            fruit_name: Name of the fruit
            user_id: Optional user ID
            image_path: Path to the image
            image_hash: Hash of the image
            include_quality: Include quality assessment
            include_shelf_life: Include shelf life prediction
            include_recommendations: Include recommendations
            include_explanations: Include explanations
            execution_id: Optional execution ID
            
        Returns:
            Analysis: Created analysis record
        """
        import uuid
        
        if not execution_id:
            execution_id = str(uuid.uuid4())
        
        analysis = Analysis(
            execution_id=execution_id,
            user_id=user_id,
            fruit_name=fruit_name,
            image_path=image_path,
            image_hash=image_hash,
            status=AnalysisStatus.PENDING,
            include_quality=include_quality,
            include_shelf_life=include_shelf_life,
            include_recommendations=include_recommendations,
            include_explanations=include_explanations,
            started_at=datetime.utcnow(),
        )
        
        self._session.add(analysis)
        self._session.commit()
        
        logger.info(f"Created analysis: {execution_id} for fruit: {fruit_name}")
        return analysis
    
    def update_analysis_status(
        self,
        execution_id: str,
        status: AnalysisStatus,
        error_message: Optional[str] = None,
        confidence: Optional[float] = None,
        summary: Optional[str] = None,
    ) -> Optional[Analysis]:
        """
        Update analysis status.
        
        Args:
            execution_id: Execution ID
            status: New status
            error_message: Optional error message
            confidence: Optional confidence score
            summary: Optional summary
            
        Returns:
            Optional[Analysis]: Updated analysis or None
        """
        analysis = self._session.query(Analysis).filter(
            Analysis.execution_id == execution_id
        ).first()
        
        if not analysis:
            logger.warning(f"Analysis not found: {execution_id}")
            return None
        
        analysis.status = status
        
        if error_message:
            analysis.error_message = error_message
        
        if confidence is not None:
            analysis.confidence = confidence
        
        if summary:
            analysis.summary = summary
        
        if status in [AnalysisStatus.COMPLETED, AnalysisStatus.FAILED]:
            analysis.completed_at = datetime.utcnow()
        
        self._session.commit()
        
        logger.info(f"Updated analysis {execution_id} status to: {status}")
        return analysis
    
    def add_analysis_result(
        self,
        execution_id: str,
        step: str,
        data: Dict[str, Any],
        confidence: Optional[float] = None,
    ) -> Optional[AnalysisResult]:
        """
        Add a result step to an analysis.
        
        Args:
            execution_id: Execution ID
            step: Step name (detection, quality, etc.)
            data: Result data
            confidence: Optional confidence score
            
        Returns:
            Optional[AnalysisResult]: Created result or None
        """
        analysis = self._session.query(Analysis).filter(
            Analysis.execution_id == execution_id
        ).first()
        
        if not analysis:
            logger.warning(f"Analysis not found: {execution_id}")
            return None
        
        result = AnalysisResult(
            analysis_id=analysis.id,
            step=step,
            data=data,
            confidence=confidence,
        )
        
        self._session.add(result)
        self._session.commit()
        
        return result
    
    def get_analysis(self, execution_id: str) -> Optional[Dict[str, Any]]:
        """
        Get analysis by execution ID.
        
        Args:
            execution_id: Execution ID
            
        Returns:
            Optional[Dict[str, Any]]: Analysis data or None
        """
        analysis = self._session.query(Analysis).filter(
            Analysis.execution_id == execution_id
        ).first()
        
        if not analysis:
            return None
        
        return self._analysis_to_dict(analysis)
    
    def get_analysis_with_results(self, execution_id: str) -> Optional[Dict[str, Any]]:
        """
        Get analysis with all results.
        
        Args:
            execution_id: Execution ID
            
        Returns:
            Optional[Dict[str, Any]]: Analysis data with results
        """
        analysis = self._session.query(Analysis).filter(
            Analysis.execution_id == execution_id
        ).options(
            joinedload(Analysis.results),
            joinedload(Analysis.detection),
            joinedload(Analysis.quality),
            joinedload(Analysis.shelf_life),
            joinedload(Analysis.recommendations),
            joinedload(Analysis.report),
        ).first()
        
        if not analysis:
            return None
        
        return self._analysis_to_dict(analysis)
    
    def list_analyses(
        self,
        user_id: Optional[int] = None,
        fruit_name: Optional[str] = None,
        status: Optional[AnalysisStatus] = None,
        limit: int = 100,
        offset: int = 0,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
    ) -> Tuple[List[Dict[str, Any]], int]:
        """
        List analyses with filters.
        
        Args:
            user_id: Optional user ID filter
            fruit_name: Optional fruit name filter
            status: Optional status filter
            limit: Maximum results
            offset: Offset for pagination
            start_date: Optional start date
            end_date: Optional end date
            
        Returns:
            Tuple[List[Dict[str, Any]], int]: List of analyses and total count
        """
        query = self._session.query(Analysis)
        
        if user_id is not None:
            query = query.filter(Analysis.user_id == user_id)
        
        if fruit_name:
            query = query.filter(Analysis.fruit_name == fruit_name)
        
        if status:
            query = query.filter(Analysis.status == status)
        
        if start_date:
            query = query.filter(Analysis.created_at >= start_date)
        
        if end_date:
            query = query.filter(Analysis.created_at <= end_date)
        
        total = query.count()
        
        analyses = query.order_by(
            desc(Analysis.created_at)
        ).offset(offset).limit(limit).all()
        
        return [self._analysis_to_dict(a) for a in analyses], total
    
    def delete_analysis(self, execution_id: str) -> bool:
        """
        Delete an analysis.
        
        Args:
            execution_id: Execution ID
            
        Returns:
            bool: True if deleted
        """
        analysis = self._session.query(Analysis).filter(
            Analysis.execution_id == execution_id
        ).first()
        
        if not analysis:
            return False
        
        self._session.delete(analysis)
        self._session.commit()
        
        logger.info(f"Deleted analysis: {execution_id}")
        return True
    
    def _analysis_to_dict(self, analysis: Analysis) -> Dict[str, Any]:
        """
        Convert analysis to dictionary.
        
        Args:
            analysis: Analysis object
            
        Returns:
            Dict[str, Any]: Analysis data
        """
        return {
            "id": analysis.id,
            "execution_id": analysis.execution_id,
            "user_id": analysis.user_id,
            "fruit_name": analysis.fruit_name,
            "image_path": analysis.image_path,
            "image_hash": analysis.image_hash,
            "status": analysis.status.value if analysis.status else None,
            "include_quality": analysis.include_quality,
            "include_shelf_life": analysis.include_shelf_life,
            "include_recommendations": analysis.include_recommendations,
            "include_explanations": analysis.include_explanations,
            "started_at": analysis.started_at.isoformat() if analysis.started_at else None,
            "completed_at": analysis.completed_at.isoformat() if analysis.completed_at else None,
            "execution_time_ms": analysis.execution_time_ms,
            "confidence": analysis.confidence,
            "summary": analysis.summary,
            "error_message": analysis.error_message,
            "metadata": analysis.metadata,
            "created_at": analysis.created_at.isoformat() if analysis.created_at else None,
        }
    
    # ============================================================
    # User Activity
    # ============================================================
    
    def record_user_activity(
        self,
        user_id: int,
        action: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Record user activity.
        
        Args:
            user_id: User ID
            action: Action performed
            details: Optional action details
        """
        # This could be implemented with a separate UserActivity model
        # For now, we'll log it
        logger.info(f"User {user_id} action: {action}", extra=details or {})
    
    def get_user_analyses(
        self,
        user_id: int,
        limit: int = 50,
        offset: int = 0,
    ) -> Tuple[List[Dict[str, Any]], int]:
        """
        Get analyses for a user.
        
        Args:
            user_id: User ID
            limit: Maximum results
            offset: Offset for pagination
            
        Returns:
            Tuple[List[Dict[str, Any]], int]: List of analyses and total count
        """
        return self.list_analyses(
            user_id=user_id,
            limit=limit,
            offset=offset,
        )
    
    def get_user_stats(self, user_id: int) -> Dict[str, Any]:
        """
        Get user statistics.
        
        Args:
            user_id: User ID
            
        Returns:
            Dict[str, Any]: User statistics
        """
        analyses = self._session.query(Analysis).filter(
            Analysis.user_id == user_id
        )
        
        total = analyses.count()
        completed = analyses.filter(Analysis.status == AnalysisStatus.COMPLETED).count()
        failed = analyses.filter(Analysis.status == AnalysisStatus.FAILED).count()
        
        return {
            "total_analyses": total,
            "completed_analyses": completed,
            "failed_analyses": failed,
            "success_rate": completed / total if total > 0 else 0,
        }
    
    # ============================================================
    # Feedback
    # ============================================================
    
    def add_feedback(
        self,
        user_id: Optional[int],
        analysis_id: Optional[int],
        rating: int,
        comment: Optional[str] = None,
        category: Optional[str] = None,
    ) -> UserFeedback:
        """
        Add user feedback.
        
        Args:
            user_id: Optional user ID
            analysis_id: Optional analysis ID
            rating: Rating (1-5)
            comment: Optional comment
            category: Optional category
            
        Returns:
            UserFeedback: Created feedback
        """
        feedback = UserFeedback(
            user_id=user_id,
            analysis_id=analysis_id,
            rating=rating,
            comment=comment,
            category=category,
        )
        
        self._session.add(feedback)
        self._session.commit()
        
        logger.info(f"Added feedback: rating={rating}, category={category}")
        return feedback
    
    def get_feedback_stats(self) -> Dict[str, Any]:
        """
        Get feedback statistics.
        
        Returns:
            Dict[str, Any]: Feedback statistics
        """
        results = self._session.query(
            func.count(UserFeedback.id).label("total"),
            func.avg(UserFeedback.rating).label("avg_rating"),
            func.min(UserFeedback.rating).label("min_rating"),
            func.max(UserFeedback.rating).label("max_rating"),
        ).first()
        
        return {
            "total_feedback": results.total or 0,
            "average_rating": float(results.avg_rating) if results.avg_rating else 0,
            "min_rating": results.min_rating or 0,
            "max_rating": results.max_rating or 0,
        }
    
    # ============================================================
    # System Metrics
    # ============================================================
    
    def record_system_metrics(self, metrics: Dict[str, Any]) -> SystemMetrics:
        """
        Record system metrics.
        
        Args:
            metrics: System metrics data
            
        Returns:
            SystemMetrics: Created metrics record
        """
        system_metrics = SystemMetrics(
            cpu_percent=metrics.get("cpu_percent"),
            cpu_count=metrics.get("cpu_count"),
            memory_total_mb=metrics.get("memory_total_mb"),
            memory_available_mb=metrics.get("memory_available_mb"),
            memory_percent=metrics.get("memory_percent"),
            disk_total_mb=metrics.get("disk_total_mb"),
            disk_free_mb=metrics.get("disk_free_mb"),
            disk_percent=metrics.get("disk_percent"),
            active_executions=metrics.get("active_executions"),
            total_executions=metrics.get("total_executions"),
            successful_executions=metrics.get("successful_executions"),
            failed_executions=metrics.get("failed_executions"),
            avg_execution_time_ms=metrics.get("avg_execution_time_ms"),
            db_connections=metrics.get("db_connections"),
            db_connection_pool_size=metrics.get("db_connection_pool_size"),
        )
        
        self._session.add(system_metrics)
        self._session.commit()
        
        return system_metrics
    
    def get_system_metrics(
        self,
        hours: int = 24,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """
        Get system metrics history.
        
        Args:
            hours: Hours to look back
            limit: Maximum records
            
        Returns:
            List[Dict[str, Any]]: System metrics
        """
        cutoff = datetime.utcnow() - timedelta(hours=hours)
        
        metrics = self._session.query(SystemMetrics).filter(
            SystemMetrics.recorded_at >= cutoff
        ).order_by(
            desc(SystemMetrics.recorded_at)
        ).limit(limit).all()
        
        return [
            {
                "id": m.id,
                "cpu_percent": m.cpu_percent,
                "memory_percent": m.memory_percent,
                "disk_percent": m.disk_percent,
                "total_executions": m.total_executions,
                "recorded_at": m.recorded_at.isoformat(),
            }
            for m in metrics
        ]
    
    # ============================================================
    # Cleanup
    # ============================================================
    
    def cleanup_old_analyses(self, days: int = 30) -> int:
        """
        Clean up old analyses.
        
        Args:
            days: Days to keep
            
        Returns:
            int: Number of analyses deleted
        """
        cutoff = datetime.utcnow() - timedelta(days=days)
        
        # Get analyses to delete
        analyses = self._session.query(Analysis).filter(
            Analysis.created_at < cutoff,
            Analysis.status.in_([AnalysisStatus.COMPLETED, AnalysisStatus.FAILED])
        ).all()
        
        count = len(analyses)
        
        for analysis in analyses:
            self._session.delete(analysis)
        
        self._session.commit()
        
        logger.info(f"Cleaned up {count} old analyses")
        return count
    
    def close(self) -> None:
        """Close the session."""
        if self._session:
            self._session.close()


# Convenience functions
def get_history_manager(session: Optional[Session] = None) -> HistoryManager:
    """
    Get a history manager instance.
    
    Args:
        session: Optional SQLAlchemy session
        
    Returns:
        HistoryManager: History manager
    """
    return HistoryManager(session)



