"""
FruitSense AI - Orchestrator Module

This module provides the main orchestrator class that coordinates
the fruit analysis workflow using LangGraph and AI agents.
"""

from typing import Dict, Any, Optional, List, Union
from pathlib import Path
import asyncio
import uuid
from datetime import datetime
from loguru import logger

from app.agents import (
    DetectionAgent,
    QualityAgent,
    ShelfLifeAgent,
    RAGAgent,
    RecommendationAgent,
    ReportAgent,
)
from app.orchestrator.graph import AnalysisWorkflow
from app.services import ImageService, StorageService, ReportService


class WorkflowState:
    """
    State manager for the workflow execution.
    """
    
    def __init__(self, execution_id: Optional[str] = None):
        """
        Initialize the workflow state.
        
        Args:
            execution_id: Optional execution ID
        """
        self.execution_id = execution_id or str(uuid.uuid4())
        self.start_time = datetime.now()
        self.end_time: Optional[datetime] = None
        self.status: str = "pending"
        self.current_step: str = ""
        self.errors: List[str] = []
        self.data: Dict[str, Any] = {}
        self.metadata: Dict[str, Any] = {}
    
    def update(self, **kwargs) -> None:
        """Update state with key-value pairs."""
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                self.metadata[key] = value
    
    def add_error(self, error: str) -> None:
        """Add an error to the state."""
        self.errors.append(error)
        self.status = "failed"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert state to dictionary."""
        return {
            "execution_id": self.execution_id,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "status": self.status,
            "current_step": self.current_step,
            "errors": self.errors,
            "data": self.data,
            "metadata": self.metadata,
            "execution_time_ms": (
                (self.end_time - self.start_time).total_seconds() * 1000
                if self.end_time and self.start_time
                else 0
            ),
        }


class Orchestrator:
    """
    Main orchestrator for the FruitSense AI system.
    
    This class coordinates the execution of AI agents using LangGraph
    workflows and manages the overall state of the analysis process.
    """
    
    def __init__(
        self,
        detection_agent: Optional[DetectionAgent] = None,
        quality_agent: Optional[QualityAgent] = None,
        shelf_life_agent: Optional[ShelfLifeAgent] = None,
        rag_agent: Optional[RAGAgent] = None,
        recommendation_agent: Optional[RecommendationAgent] = None,
        report_agent: Optional[ReportAgent] = None,
        image_service: Optional[ImageService] = None,
        storage_service: Optional[StorageService] = None,
        report_service: Optional[ReportService] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Initialize the orchestrator.
        
        Args:
            detection_agent: DetectionAgent instance
            quality_agent: QualityAgent instance
            shelf_life_agent: ShelfLifeAgent instance
            rag_agent: RAGAgent instance
            recommendation_agent: RecommendationAgent instance
            report_agent: ReportAgent instance
            image_service: ImageService instance
            storage_service: StorageService instance
            report_service: ReportService instance
            config: Configuration dictionary
        """
        self.config = config or {}
        
        # Initialize agents
        self.detection_agent = detection_agent or self._create_detection_agent()
        self.quality_agent = quality_agent or self._create_quality_agent()
        self.shelf_life_agent = shelf_life_agent or self._create_shelf_life_agent()
        self.rag_agent = rag_agent or self._create_rag_agent()
        self.recommendation_agent = recommendation_agent or self._create_recommendation_agent()
        self.report_agent = report_agent or self._create_report_agent()
        
        # Initialize services
        self.image_service = image_service or ImageService()
        self.storage_service = storage_service or StorageService()
        self.report_service = report_service or ReportService()
        
        # Create workflow
        self.workflow = AnalysisWorkflow(
            detection_agent=self.detection_agent,
            quality_agent=self.quality_agent,
            shelf_life_agent=self.shelf_life_agent,
            rag_agent=self.rag_agent,
            recommendation_agent=self.recommendation_agent,
            report_agent=self.report_agent,
        )
        
        # State tracking
        self._active_workflows: Dict[str, WorkflowState] = {}
        self._completed_workflows: Dict[str, WorkflowState] = {}
        
        # Statistics
        self._stats = {
            "total_executions": 0,
            "successful_executions": 0,
            "failed_executions": 0,
            "average_execution_time_ms": 0.0,
        }
        
        logger.info("Orchestrator initialized successfully")
    
    def _create_detection_agent(self) -> DetectionAgent:
        """Create detection agent with configuration."""
        config = {
            "agent_id": "detection_agent",
            "name": "Fruit Detection Agent",
            "model_path": self.config.get("detection_model", "models/yolo11n.pt"),
            "confidence_threshold": self.config.get("detection_confidence", 0.25),
            "device": self.config.get("device", "cpu"),
        }
        return DetectionAgent(config)
    
    def _create_quality_agent(self) -> QualityAgent:
        """Create quality agent with configuration."""
        config = {
            "agent_id": "quality_agent",
            "name": "Quality Assessment Agent",
            "defect_threshold": self.config.get("quality_defect_threshold", 0.1),
            "enable_detail_analysis": self.config.get("enable_detail_analysis", True),
        }
        return QualityAgent(config)
    
    def _create_shelf_life_agent(self) -> ShelfLifeAgent:
        """Create shelf life agent with configuration."""
        config = {
            "agent_id": "shelf_life_agent",
            "name": "Shelf Life Prediction Agent",
            "default_temperature": self.config.get("default_temperature", 22.0),
            "default_humidity": self.config.get("default_humidity", 65.0),
            "confidence_threshold": self.config.get("shelf_life_confidence", 0.3),
        }
        return ShelfLifeAgent(config)
    
    def _create_rag_agent(self) -> RAGAgent:
        """Create RAG agent with configuration."""
        config = {
            "agent_id": "rag_agent",
            "name": "RAG Knowledge Agent",
            "chroma_db_path": self.config.get("chroma_db_path", "data/chromadb"),
            "embedding_model": self.config.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2"),
            "collection_name": self.config.get("collection_name", "fruit_knowledge"),
            "chunk_size": self.config.get("chunk_size", 500),
            "chunk_overlap": self.config.get("chunk_overlap", 50),
        }
        return RAGAgent(config)
    
    def _create_recommendation_agent(self) -> RecommendationAgent:
        """Create recommendation agent with configuration."""
        config = {
            "agent_id": "recommendation_agent",
            "name": "Recommendation Agent",
            "market_factors_enabled": self.config.get("market_factors_enabled", True),
            "llm_enabled": self.config.get("llm_enabled", True),
            "llm_model": self.config.get("llm_model", "gemini-pro"),
        }
        return RecommendationAgent(config)
    
    def _create_report_agent(self) -> ReportAgent:
        """Create report agent with configuration."""
        config = {
            "agent_id": "report_agent",
            "name": "Report Generation Agent",
            "report_dir": self.config.get("report_dir", "reports"),
            "include_visualizations": self.config.get("include_visualizations", True),
            "include_raw_data": self.config.get("include_raw_data", False),
            "default_format": self.config.get("default_report_format", "json"),
        }
        return ReportAgent(config)
    
    async def analyze_fruit(
        self,
        image_path: Optional[str] = None,
        fruit_name: Optional[str] = None,
        include_quality: bool = True,
        include_shelf_life: bool = True,
        include_recommendations: bool = True,
        include_explanations: bool = True,
        execution_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Analyze a fruit image.
        
        Args:
            image_path: Path to the image file
            fruit_name: Expected fruit name (optional)
            include_quality: Include quality assessment
            include_shelf_life: Include shelf life prediction
            include_recommendations: Include recommendations
            include_explanations: Include decision explanations
            execution_id: Optional execution ID
            
        Returns:
            Dict[str, Any]: Analysis results
        """
        # Create state
        state = WorkflowState(execution_id)
        self._active_workflows[state.execution_id] = state
        
        try:
            # Update statistics
            self._stats["total_executions"] += 1
            
            # Validate image
            if image_path:
                path = Path(image_path)
                if not path.exists():
                    state.add_error(f"Image file not found: {image_path}")
                    return self._finalize_execution(state)
            
            # Run workflow
            result = await self.workflow.run(
                image_path=image_path,
                fruit_name=fruit_name,
                include_quality=include_quality,
                include_shelf_life=include_shelf_life,
                include_recommendations=include_recommendations,
                include_explanations=include_explanations,
                execution_id=state.execution_id,
            )
            
            # ✅ FIX: Store all data from result directly (NOT from a 'data' key)
            state.status = result.get("status", "failed")
            state.errors = result.get("errors", [])
            
            # ✅ FIX: Store all fields from result into state.data
            state.data = {
                "fruit_name": result.get("fruit_name", "unknown"),
                "confidence": result.get("confidence", 0.5),
                "summary": result.get("summary", "Analysis completed"),
                "detection": result.get("detection", {}),
                "quality": result.get("quality", {}),
                "shelf_life": result.get("shelf_life", {}),
                "recommendations": result.get("recommendations", {}),
                "report": result.get("report", {}),
            }
            
            # Also store individual fields for easy access
            state.metadata["fruit_name"] = result.get("fruit_name", "unknown")
            state.metadata["confidence"] = result.get("confidence", 0.5)
            state.metadata["summary"] = result.get("summary", "Analysis completed")
            
            # If result says success, mark as completed
            if result.get("success") and state.status != "completed":
                state.status = "completed"
            
            # Update statistics
            if state.status == "completed":
                self._stats["successful_executions"] += 1
            else:
                self._stats["failed_executions"] += 1
            
            # Update average execution time
            execution_time_ms = result.get("execution_time_ms", 0)
            if self._stats["total_executions"] > 1:
                alpha = 0.1
                self._stats["average_execution_time_ms"] = (
                    alpha * execution_time_ms +
                    (1 - alpha) * self._stats["average_execution_time_ms"]
                )
            else:
                self._stats["average_execution_time_ms"] = execution_time_ms
            
            return self._finalize_execution(state)
            
        except Exception as e:
            state.add_error(f"Workflow execution failed: {str(e)}")
            logger.error(f"Workflow execution failed: {e}", exc_info=True)
            return self._finalize_execution(state)
    
    def _finalize_execution(self, state: WorkflowState) -> Dict[str, Any]:
        """
        Finalize an execution and return results.
        
        Args:
            state: Workflow state
            
        Returns:
            Dict[str, Any]: Final results
        """
        state.end_time = datetime.now()
        
        # Don't mark as failed just because of errors if workflow succeeded
        if state.errors and len(state.errors) > 0:
            if state.status != "completed":
                state.status = "failed"
        else:
            if state.status != "completed" and state.status != "failed":
                state.status = "completed"
        
        # Move from active to completed
        if state.execution_id in self._active_workflows:
            self._completed_workflows[state.execution_id] = state
            del self._active_workflows[state.execution_id]
        
        # ✅ FIX: Build result from state.data
        result = {
            "success": state.status == "completed",
            "execution_id": state.execution_id,
            "fruit_name": state.data.get("fruit_name", "unknown"),
            "confidence": state.data.get("confidence", 0.5),
            "summary": state.data.get("summary", "Analysis completed"),
            "detection": state.data.get("detection", {}),
            "quality": state.data.get("quality", {}),
            "shelf_life": state.data.get("shelf_life", {}),
            "recommendations": state.data.get("recommendations", {}),
            "report": state.data.get("report", {}),
            "status": state.status,
            "errors": state.errors,
            "data": state.data,
            "metadata": {
                "start_time": state.start_time.isoformat() if state.start_time else None,
                "end_time": state.end_time.isoformat() if state.end_time else None,
                "execution_time_ms": (
                    (state.end_time - state.start_time).total_seconds() * 1000
                    if state.end_time and state.start_time
                    else 0
                ),
            },
        }
        
        logger.info(
            f"📊 Execution completed: {state.execution_id} "
            f"Status: {state.status} "
            f"Time: {result['metadata']['execution_time_ms']:.1f}ms"
        )
        
        return result
    
    async def get_supported_fruits(self) -> List[str]:
        """
        Get list of supported fruits.
        
        Returns:
            List[str]: List of supported fruit names
        """
        if self.detection_agent:
            return self.detection_agent.get_supported_fruits()
        return []
    
    async def get_execution_status(self, execution_id: str) -> Optional[Dict[str, Any]]:
        """
        Get status of an execution.
        
        Args:
            execution_id: Execution ID
            
        Returns:
            Optional[Dict[str, Any]]: Execution status or None
        """
        # Check active workflows
        if execution_id in self._active_workflows:
            return self._active_workflows[execution_id].to_dict()
        
        # Check completed workflows
        if execution_id in self._completed_workflows:
            return self._completed_workflows[execution_id].to_dict()
        
        return None
    
    async def list_executions(
        self,
        limit: int = 100,
        offset: int = 0,
        status: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        List executions.
        
        Args:
            limit: Maximum number of executions
            offset: Offset for pagination
            status: Optional status filter
            
        Returns:
            Dict[str, Any]: List of executions
        """
        executions = list(self._completed_workflows.values())
        
        # Filter by status
        if status:
            executions = [e for e in executions if e.status == status]
        
        # Sort by end time (newest first)
        executions.sort(
            key=lambda e: e.end_time or e.start_time,
            reverse=True
        )
        
        # Apply pagination
        total = len(executions)
        executions = executions[offset:offset + limit]
        
        return {
            "executions": [e.to_dict() for e in executions],
            "total": total,
            "limit": limit,
            "offset": offset,
        }
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get orchestrator statistics.
        
        Returns:
            Dict[str, Any]: Statistics
        """
        return {
            **self._stats,
            "active_workflows": len(self._active_workflows),
            "completed_workflows": len(self._completed_workflows),
            "success_rate": (
                self._stats["successful_executions"] / self._stats["total_executions"]
                if self._stats["total_executions"] > 0
                else 0.0
            ),
        }
    
    def reset_stats(self) -> None:
        """Reset orchestrator statistics."""
        self._stats = {
            "total_executions": 0,
            "successful_executions": 0,
            "failed_executions": 0,
            "average_execution_time_ms": 0.0,
        }
        logger.info("Orchestrator statistics reset")
    
    def clear_workflows(self) -> None:
        """Clear completed workflows."""
        self._completed_workflows.clear()
        logger.info("Completed workflows cleared")
    
    def get_workflow_graph(self) -> Dict[str, Any]:
        """
        Get the workflow graph structure.
        
        Returns:
            Dict[str, Any]: Graph structure
        """
        return {
            "nodes": [
                "detect_fruit",
                "assess_quality",
                "predict_shelf_life",
                "retrieve_knowledge",
                "generate_recommendations",
                "generate_report",
            ],
            "edges": [
                ("detect_fruit", "assess_quality"),
                ("assess_quality", "predict_shelf_life"),
                ("predict_shelf_life", "retrieve_knowledge"),
                ("retrieve_knowledge", "generate_recommendations"),
                ("generate_recommendations", "generate_report"),
            ],
            "conditional_edges": [
                "quality",
                "shelf_life",
                "recommendations",
            ],
            "entry_point": "detect_fruit",
            "end_point": "generate_report",
        }