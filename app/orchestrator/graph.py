"""
FruitSense AI - LangGraph Module

This module defines the LangGraph workflow graph for orchestrating
fruit analysis through multiple AI agents.
"""

import traceback
from typing import Dict, Any, Optional, List, Literal, TypedDict
from typing_extensions import Annotated
from datetime import datetime
import asyncio
from loguru import logger

from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage

from app.agents import (
    DetectionAgent,
    QualityAgent,
    ShelfLifeAgent,
    RAGAgent,
    RecommendationAgent,
    ReportAgent,
)


class AnalysisState(TypedDict):
    """
    State for the fruit analysis workflow.
    
    This state is passed between nodes in the LangGraph workflow.
    """
    # Input
    image_path: Optional[str]
    fruit_name: Optional[str]
    include_quality: bool
    include_shelf_life: bool
    include_recommendations: bool
    include_explanations: bool
    
    # Detection results
    detection_result: Optional[Dict[str, Any]]
    
    # Quality results
    quality_result: Optional[Dict[str, Any]]
    
    # Shelf life results
    shelf_life_result: Optional[Dict[str, Any]]
    
    # RAG results
    rag_result: Optional[Dict[str, Any]]
    
    # Recommendation results
    recommendation_result: Optional[Dict[str, Any]]
    
    # Final report
    report_result: Optional[Dict[str, Any]]
    
    # Error handling
    errors: List[str]
    current_step: str
    status: Literal["pending", "running", "completed", "failed"]
    
    # Metadata
    start_time: Optional[datetime]
    end_time: Optional[datetime]
    execution_id: str


def create_analysis_graph(
    detection_agent: Optional[DetectionAgent] = None,
    quality_agent: Optional[QualityAgent] = None,
    shelf_life_agent: Optional[ShelfLifeAgent] = None,
    rag_agent: Optional[RAGAgent] = None,
    recommendation_agent: Optional[RecommendationAgent] = None,
    report_agent: Optional[ReportAgent] = None,
) -> StateGraph:
    """
    Create the LangGraph workflow graph for fruit analysis.
    
    This is a factory function that builds and returns a configured
    StateGraph for the fruit analysis workflow.
    
    Args:
        detection_agent: DetectionAgent instance
        quality_agent: QualityAgent instance
        shelf_life_agent: ShelfLifeAgent instance
        rag_agent: RAGAgent instance
        recommendation_agent: RecommendationAgent instance
        report_agent: ReportAgent instance
        
    Returns:
        StateGraph: Configured LangGraph workflow
    """
    # Create a temporary workflow instance to get node functions
    temp_workflow = AnalysisWorkflow(
        detection_agent=detection_agent,
        quality_agent=quality_agent,
        shelf_life_agent=shelf_life_agent,
        rag_agent=rag_agent,
        recommendation_agent=recommendation_agent,
        report_agent=report_agent,
    )
    
    # Create the graph
    workflow = StateGraph(AnalysisState)
    
    # Add nodes using the temp_workflow's methods
    workflow.add_node("detect_fruit", temp_workflow._detect_fruit)
    workflow.add_node("assess_quality", temp_workflow._assess_quality)
    workflow.add_node("predict_shelf_life", temp_workflow._predict_shelf_life)
    workflow.add_node("retrieve_knowledge", temp_workflow._retrieve_knowledge)
    workflow.add_node("generate_recommendations", temp_workflow._generate_recommendations)
    workflow.add_node("generate_report", temp_workflow._generate_report)
    
    # Define edges
    workflow.set_entry_point("detect_fruit")
    
    workflow.add_edge("detect_fruit", "assess_quality")
    workflow.add_edge("assess_quality", "predict_shelf_life")
    workflow.add_edge("predict_shelf_life", "retrieve_knowledge")
    workflow.add_edge("retrieve_knowledge", "generate_recommendations")
    workflow.add_edge("generate_recommendations", "generate_report")
    workflow.add_edge("generate_report", END)
    
    return workflow


class AnalysisWorkflow:
    """
    Analysis workflow orchestrator using LangGraph.
    
    This class builds and executes the fruit analysis workflow graph.
    """
    
    def __init__(
        self,
        detection_agent: Optional[DetectionAgent] = None,
        quality_agent: Optional[QualityAgent] = None,
        shelf_life_agent: Optional[ShelfLifeAgent] = None,
        rag_agent: Optional[RAGAgent] = None,
        recommendation_agent: Optional[RecommendationAgent] = None,
        report_agent: Optional[ReportAgent] = None,
    ) -> None:
        """
        Initialize the analysis workflow.
        
        Args:
            detection_agent: DetectionAgent instance
            quality_agent: QualityAgent instance
            shelf_life_agent: ShelfLifeAgent instance
            rag_agent: RAGAgent instance
            recommendation_agent: RecommendationAgent instance
            report_agent: ReportAgent instance
        """
        self.detection_agent = detection_agent
        self.quality_agent = quality_agent
        self.shelf_life_agent = shelf_life_agent
        self.rag_agent = rag_agent
        self.recommendation_agent = recommendation_agent
        self.report_agent = report_agent
        
        # Build the graph
        self.workflow = self._build_graph()
        self.app = self.workflow.compile()
        
        logger.info("Analysis workflow initialized successfully")
    
    def _build_graph(self) -> StateGraph:
        """
        Build the LangGraph workflow graph.
        
        Returns:
            StateGraph: Configured LangGraph workflow
        """
        # Create the graph
        workflow = StateGraph(AnalysisState)
        
        # Add nodes
        workflow.add_node("detect_fruit", self._detect_fruit)
        workflow.add_node("assess_quality", self._assess_quality)
        workflow.add_node("predict_shelf_life", self._predict_shelf_life)
        workflow.add_node("retrieve_knowledge", self._retrieve_knowledge)
        workflow.add_node("generate_recommendations", self._generate_recommendations)
        workflow.add_node("generate_report", self._generate_report)
        
        # Define edges
        workflow.set_entry_point("detect_fruit")
        
        workflow.add_edge("detect_fruit", "assess_quality")
        workflow.add_edge("assess_quality", "predict_shelf_life")
        workflow.add_edge("predict_shelf_life", "retrieve_knowledge")
        workflow.add_edge("retrieve_knowledge", "generate_recommendations")
        workflow.add_edge("generate_recommendations", "generate_report")
        workflow.add_edge("generate_report", END)
        
        return workflow
    
    async def _detect_fruit(self, state: AnalysisState) -> Dict[str, Any]:
        """
        Node: Detect fruit in image.
        
        Args:
            state: Current workflow state
            
        Returns:
            Dict[str, Any]: Updated state
        """
        logger.info("🔍 Running detection node...")
        state["current_step"] = "detection"
        
        if not self.detection_agent:
            state["errors"].append("Detection agent not available")
            state["status"] = "failed"
            return {"status": "failed", "errors": state["errors"]}
        
        try:
            # Prepare input for detection agent
            detection_input = {
                "image_path": state.get("image_path"),
                "fruit_name": state.get("fruit_name"),
            }
            
            # Run detection
            result = await self.detection_agent.process(detection_input)
            
            # ✅ FIX: Store detection result and extract fruit name properly
            if result and result.success:
                state["detection_result"] = result.data or {}
                
                # ✅ DEBUG: Log the detection result structure
                logger.info(f"🔍 Detection result data: {result.data}")
                
                # ✅ FIX: Extract fruit name from detection result
                fruit_name = state.get("fruit_name", "unknown")
                
                if state["detection_result"]:
                    # Try to get detection from result.data
                    detection = state["detection_result"].get("detections")
                    
                    if detection:
                        # Check if detection is a Pydantic model with detected_fruits
                        if hasattr(detection, "detected_fruits"):
                            detected_fruits = detection.detected_fruits
                            if detected_fruits and len(detected_fruits) > 0:
                                first_fruit = detected_fruits[0]
                                if hasattr(first_fruit, "fruit_name"):
                                    fruit_name = first_fruit.fruit_name
                                    logger.info(f"🔍 Extracted fruit name from Pydantic model: {fruit_name}")
                                elif isinstance(first_fruit, dict):
                                    fruit_name = first_fruit.get("fruit_name", fruit_name)
                                    logger.info(f"🔍 Extracted fruit name from dict: {fruit_name}")
                        # Check if detection is a dict
                        elif isinstance(detection, dict):
                            detected_fruits = detection.get("detected_fruits", [])
                            if detected_fruits and len(detected_fruits) > 0:
                                first_fruit = detected_fruits[0]
                                if isinstance(first_fruit, dict):
                                    fruit_name = first_fruit.get("fruit_name", fruit_name)
                                    logger.info(f"🔍 Extracted fruit name from dict detection: {fruit_name}")
                                elif hasattr(first_fruit, "fruit_name"):
                                    fruit_name = first_fruit.fruit_name
                                    logger.info(f"🔍 Extracted fruit name from object: {fruit_name}")
                
                state["fruit_name"] = fruit_name
                logger.info(f"✅ Detection completed: {state['fruit_name']}")
                
                return {"status": "running"}
            else:
                error_msg = result.error if result else "Unknown detection error"
                state["errors"].append(f"Detection failed: {error_msg}")
                state["status"] = "failed"
                logger.error(f"Detection failed: {error_msg}")
                return {"status": "failed", "errors": state["errors"]}
                
        except Exception as e:
            tb = traceback.format_exc()
            error_msg = f"Detection error: {str(e)}\n{tb}"
            state["errors"].append(error_msg)
            state["status"] = "failed"
            logger.error(error_msg)
            return {"status": "failed", "errors": state["errors"]}
    
    async def _assess_quality(self, state: AnalysisState) -> Dict[str, Any]:
        """
        Node: Assess fruit quality.
        
        Args:
            state: Current workflow state
            
        Returns:
            Dict[str, Any]: Updated state
        """
        logger.info("🔬 Running quality assessment node...")
        state["current_step"] = "quality"
        
        if not state.get("include_quality", True):
            logger.info("Quality assessment skipped")
            return {"status": "running"}
        
        if not self.quality_agent:
            state["errors"].append("Quality agent not available")
            state["status"] = "failed"
            return {"status": "failed", "errors": state["errors"]}
        
        try:
            # Ensure fruit_name is not None
            fruit_name = state.get("fruit_name")
            if fruit_name is None:
                fruit_name = "unknown"
                state["fruit_name"] = fruit_name
            
            # Prepare input for quality agent
            quality_input = {
                "image_path": state.get("image_path"),
                "detection_result": state.get("detection_result") or {},
                "fruit_name": fruit_name,
            }
            
            # Run quality assessment
            result = await self.quality_agent.process(quality_input)
            
            if result and result.success:
                state["quality_result"] = result.data or {}
                logger.info("✅ Quality assessment completed")
                return {"status": "running"}
            else:
                error_msg = result.error if result else "Unknown quality error"
                state["errors"].append(f"Quality assessment failed: {error_msg}")
                state["status"] = "failed"
                logger.error(f"Quality assessment failed: {error_msg}")
                return {"status": "failed", "errors": state["errors"]}
                
        except Exception as e:
            tb = traceback.format_exc()
            error_msg = f"Quality assessment error: {str(e)}\n{tb}"
            state["errors"].append(error_msg)
            state["status"] = "failed"
            logger.error(error_msg)
            return {"status": "failed", "errors": state["errors"]}
    
    async def _predict_shelf_life(self, state: AnalysisState) -> Dict[str, Any]:
        """
        Node: Predict shelf life.
        
        Args:
            state: Current workflow state
            
        Returns:
            Dict[str, Any]: Updated state
        """
        logger.info("⏳ Running shelf life prediction node...")
        state["current_step"] = "shelf_life"
        
        if not state.get("include_shelf_life", True):
            logger.info("Shelf life prediction skipped")
            return {"status": "running"}
        
        if not self.shelf_life_agent:
            state["errors"].append("Shelf life agent not available")
            state["status"] = "failed"
            return {"status": "failed", "errors": state["errors"]}
        
        try:
            # Ensure fruit_name is not None
            fruit_name = state.get("fruit_name")
            if fruit_name is None:
                fruit_name = "unknown"
                state["fruit_name"] = fruit_name
            
            # Get quality data safely
            quality_data = state.get("quality_result")
            if quality_data is None:
                logger.warning("⚠️ No quality data available, using default")
                quality_data = {}
            
            shelf_life_input = {
                "fruit_name": fruit_name,
                "quality_data": quality_data,
            }
            
            result = await self.shelf_life_agent.process(shelf_life_input)
            
            if result and result.success:
                state["shelf_life_result"] = result.data or {}
                logger.info("✅ Shelf life prediction completed")
                return {"status": "running"}
            else:
                error_msg = result.error if result else "Unknown shelf life error"
                state["errors"].append(f"Shelf life prediction failed: {error_msg}")
                state["status"] = "failed"
                logger.error(f"Shelf life prediction failed: {error_msg}")
                return {"status": "failed", "errors": state["errors"]}
            
        except Exception as e:
            tb = traceback.format_exc()
            error_msg = f"Shelf life prediction error: {str(e)}\n{tb}"
            state["errors"].append(error_msg)
            state["status"] = "failed"
            logger.error(error_msg)
            return {"status": "failed", "errors": state["errors"]}
    
    async def _retrieve_knowledge(self, state: AnalysisState) -> Dict[str, Any]:
        """
        Node: Retrieve knowledge from RAG.
        
        Args:
            state: Current workflow state
            
        Returns:
            Dict[str, Any]: Updated state
        """
        logger.info("📚 Running RAG knowledge retrieval node...")
        state["current_step"] = "rag"
        
        if not self.rag_agent:
            logger.info("RAG agent not available, skipping")
            return {"status": "running"}
        
        try:
            # Ensure fruit_name is not None
            fruit_name = state.get("fruit_name")
            if fruit_name is None:
                fruit_name = "unknown"
                state["fruit_name"] = fruit_name
            
            # Prepare input for RAG agent
            rag_input = {
                "operation": "get_knowledge",
                "fruit_name": fruit_name,
                "query": fruit_name,
            }
            
            # Run RAG retrieval
            result = await self.rag_agent.process(rag_input)
            
            if result and result.success:
                state["rag_result"] = result.data or {}
                logger.info("✅ RAG knowledge retrieval completed")
            else:
                error_msg = result.error if result else "Unknown RAG error"
                state["errors"].append(f"RAG retrieval failed: {error_msg}")
                logger.warning(error_msg)
            
            return {"status": "running"}
                
        except Exception as e:
            tb = traceback.format_exc()
            error_msg = f"RAG retrieval error: {str(e)}\n{tb}"
            state["errors"].append(error_msg)
            logger.warning(error_msg)
            # Non-critical, continue
            return {"status": "running"}
    
    async def _generate_recommendations(self, state: AnalysisState) -> Dict[str, Any]:
        """
        Node: Generate recommendations.
        
        Args:
            state: Current workflow state
            
        Returns:
            Dict[str, Any]: Updated state
        """
        logger.info("💡 Running recommendation generation node...")
        state["current_step"] = "recommendations"
        
        if not state.get("include_recommendations", True):
            logger.info("Recommendation generation skipped")
            return {"status": "running"}
        
        if not self.recommendation_agent:
            state["errors"].append("Recommendation agent not available")
            state["status"] = "failed"
            return {"status": "failed", "errors": state["errors"]}
        
        try:
            # Ensure fruit_name is not None
            fruit_name = state.get("fruit_name")
            if fruit_name is None:
                fruit_name = "unknown"
                state["fruit_name"] = fruit_name
            
            # Get data safely with defaults
            quality_data = state.get("quality_result") or {}
            shelf_life_data = state.get("shelf_life_result") or {}
            rag_result = state.get("rag_result") or {}
            
            recommendation_input = {
                "fruit_name": fruit_name,
                "quality_data": quality_data,
                "shelf_life_data": shelf_life_data,
                "rag_result": rag_result,
            }
            
            result = await self.recommendation_agent.process(recommendation_input)
            
            if result and result.success:
                state["recommendation_result"] = result.data or {}
                logger.info("✅ Recommendation generation completed")
                return {"status": "running"}
            else:
                error_msg = result.error if result else "Unknown recommendation error"
                state["errors"].append(f"Recommendation generation failed: {error_msg}")
                state["status"] = "failed"
                logger.error(f"Recommendation generation failed: {error_msg}")
                return {"status": "failed", "errors": state["errors"]}
            
        except Exception as e:
            tb = traceback.format_exc()
            error_msg = f"Recommendation generation error: {str(e)}\n{tb}"
            state["errors"].append(error_msg)
            state["status"] = "failed"
            logger.error(error_msg)
            return {"status": "failed", "errors": state["errors"]}
    
    async def _generate_report(self, state: AnalysisState) -> Dict[str, Any]:
        """
        Node: Generate final report.
        
        Args:
            state: Current workflow state
            
        Returns:
            Dict[str, Any]: Updated state
        """
        logger.info("📄 Running report generation node...")
        state["current_step"] = "report"
        
        # Ensure fruit_name is not None
        if state.get("fruit_name") is None:
            state["fruit_name"] = "unknown"
            logger.warning("⚠️ fruit_name was None, setting to 'unknown'")
        
        if not self.report_agent:
            state["errors"].append("Report agent not available")
            state["status"] = "failed"
            return {"status": "failed", "errors": state["errors"]}
        
        try:
            # Get data safely with defaults
            fruit_name = state.get("fruit_name", "unknown")
            detection_result = state.get("detection_result") or {}
            quality_result = state.get("quality_result") or {}
            shelf_life_result = state.get("shelf_life_result") or {}
            rag_result = state.get("rag_result") or {}
            recommendation_result = state.get("recommendation_result") or {}
            
            report_data = {
                "fruit_name": fruit_name,
                "detection_result": detection_result,
                "quality_result": quality_result,
                "shelf_life_result": shelf_life_result,
                "rag_result": rag_result,
                "recommendation_result": recommendation_result,
                "include_explanations": state.get("include_explanations", True),
            }
            
            result = await self.report_agent.process(report_data)
            
            if result and result.success:
                state["report_result"] = result.data or {}
                state["status"] = "completed"
                state["end_time"] = datetime.now()
                logger.info("✅ Report generation completed")
                return {"status": "completed"}
            else:
                error_msg = result.error if result else "Unknown report error"
                state["errors"].append(f"Report generation failed: {error_msg}")
                state["status"] = "failed"
                logger.error(f"Report generation failed: {error_msg}")
                return {"status": "failed", "errors": state["errors"]}
            
        except Exception as e:
            tb = traceback.format_exc()
            error_msg = f"Report generation error: {str(e)}\n{tb}"
            state["errors"].append(error_msg)
            state["status"] = "failed"
            logger.error(error_msg)
            return {"status": "failed", "errors": state["errors"]}
    
    async def run(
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
        Run the analysis workflow.
        
        Args:
            image_path: Path to the image file
            fruit_name: Expected fruit name (optional)
            include_quality: Include quality assessment
            include_shelf_life: Include shelf life prediction
            include_recommendations: Include recommendations
            include_explanations: Include decision explanations
            execution_id: Optional execution ID
            
        Returns:
            Dict[str, Any]: Workflow results
        """
        import uuid
        
        # Ensure fruit_name is not None
        if fruit_name is None:
            fruit_name = "unknown"
        
        # Prepare initial state
        initial_state: AnalysisState = {
            "image_path": image_path,
            "fruit_name": fruit_name,
            "include_quality": include_quality,
            "include_shelf_life": include_shelf_life,
            "include_recommendations": include_recommendations,
            "include_explanations": include_explanations,
            "detection_result": None,
            "quality_result": None,
            "shelf_life_result": None,
            "rag_result": None,
            "recommendation_result": None,
            "report_result": None,
            "errors": [],
            "current_step": "start",
            "status": "pending",
            "start_time": datetime.now(),
            "end_time": None,
            "execution_id": execution_id or str(uuid.uuid4()),
        }
        
        logger.info(
            f"🚀 Starting analysis workflow: {initial_state['execution_id']} "
            f"for fruit: {fruit_name or 'unknown'}"
        )
        
        try:
            # Run the workflow
            final_state = await self.app.ainvoke(initial_state)
            
            # Extract data from final_state
            detection_result = final_state.get("detection_result") or {}
            quality_result = final_state.get("quality_result") or {}
            shelf_life_result = final_state.get("shelf_life_result") or {}
            rag_result = final_state.get("rag_result") or {}
            recommendation_result = final_state.get("recommendation_result") or {}
            report_result = final_state.get("report_result") or {}
            
            # Get fruit_name safely
            detected_fruit_name = final_state.get("fruit_name", fruit_name)
            
            # Get confidence safely
            confidence = 0.5
            if quality_result and isinstance(quality_result, dict):
                confidence = quality_result.get("confidence", 0.5)
                if quality_result.get("score"):
                    confidence = quality_result.get("score", 0.5)
            
            # Get summary safely
            summary = "Analysis completed"
            if recommendation_result and isinstance(recommendation_result, dict):
                summary = recommendation_result.get("summary", "Analysis completed")
            
            # Build result at root level
            result = {
                "success": final_state.get("status") == "completed",
                "execution_id": final_state.get("execution_id"),
                "fruit_name": detected_fruit_name,
                "confidence": confidence,
                "summary": summary,
                "detection": detection_result,
                "quality": quality_result,
                "shelf_life": shelf_life_result,
                "recommendations": recommendation_result,
                "report": report_result,
                "execution_time_ms": (
                    (datetime.now() - final_state.get("start_time", datetime.now())).total_seconds() * 1000
                    if final_state.get("start_time")
                    else 0
                ),
            }
            
            logger.info(
                f"✅ Analysis workflow completed: {result['execution_id']} "
                f"Success: {result['success']}"
            )
            
            return result
            
        except Exception as e:
            tb = traceback.format_exc()
            logger.error(f"Workflow execution failed: {e}")
            logger.error(f"Full traceback:\n{tb}")
            
            return {
                "success": False,
                "execution_id": initial_state.get("execution_id"),
                "fruit_name": initial_state.get("fruit_name", "unknown"),
                "confidence": 0.0,
                "summary": "Analysis failed",
                "detection": {},
                "quality": {},
                "shelf_life": {},
                "recommendations": {},
                "report": {},
                "execution_time_ms": 0,
                "errors": [f"{str(e)}\n{tb}"]
            }


# ============================================================
# Exports
# ============================================================

__all__ = [
    "AnalysisState",
    "AnalysisWorkflow",
    "create_analysis_graph",
]