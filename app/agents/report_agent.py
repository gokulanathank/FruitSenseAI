"""
FruitSense AI - Report Agent Module

This agent generates comprehensive analysis reports by aggregating results
from all other agents. It provides detailed explanations, confidence scores,
and formatted output in multiple formats (JSON, HTML, Markdown).
"""

import asyncio
import json
from typing import Any, Dict, List, Optional, Union
from datetime import datetime
from pathlib import Path
from loguru import logger

from app.agents.base_agent import BaseAgent, AgentResult
from app.schemas.report import (
    ReportResult,
    ReportSection,
    AnalysisSummary,
    DecisionExplanation,
    VisualData,
    ReportFormat,
)


class ReportAgent(BaseAgent):
    """
    Agent for generating comprehensive analysis reports.
    
    This agent aggregates results from all other agents and generates
    formatted reports with explanations, visualizations, and recommendations.
    """
    
    def __init__(self, config: Dict[str, Any], **kwargs,) -> None:
        """
        Initialize the ReportAgent with configuration.
        
        Args:
            config: Configuration dictionary
        """
        super().__init__(config)
        self.dependencies = kwargs

        self.detection_agent = kwargs.get("detection_agent")
        self.quality_agent = kwargs.get("quality_agent")
        self.shelf_life_agent = kwargs.get("shelf_life_agent")
        self.rag_agent = kwargs.get("rag_agent")
        self.recommendation_agent = kwargs.get("recommendation_agent")
        
        # Configuration parameters
        self.report_dir = Path(config.get("report_dir", "reports"))
        self.include_visualizations = config.get("include_visualizations", True)
        self.include_raw_data = config.get("include_raw_data", False)
        self.default_format = config.get("default_format", "json")
        self.max_explanations = config.get("max_explanations", 5)
        
        # Create report directory
        self.report_dir.mkdir(parents=True, exist_ok=True)
        
        self.log_info("ReportAgent initialized successfully")
    
    async def process(self, input_data: Dict[str, Any]) -> AgentResult:
        """
        Process the input data and generate a comprehensive report.
        
        Args:
            input_data: Dictionary containing:
                - fruit_name: Name of the fruit
                - detection_result: Detection results
                - quality_result: Quality assessment results
                - shelf_life_result: Shelf life prediction results
                - rag_result: RAG knowledge results
                - recommendation_result: Recommendation results
                - include_explanations: Whether to include detailed explanations
                - include_visualizations: Whether to include visualizations
                
        Returns:
            AgentResult: Report with all analysis results
        """
        start_time = asyncio.get_event_loop().time()
        success = False
        result_data = {}
        
        try:
            # Validate input
            if not self.validate_input(input_data):
                return AgentResult(
                    success=False,
                    error="Invalid input data",
                    execution_time_ms=0.0,
                    agent_id=self.agent_id
                )
            
            # Extract inputs
            fruit_name = input_data.get("fruit_name", "unknown")
            detection_result = input_data.get("detection_result", {})
            quality_result = input_data.get("quality_result", {})
            shelf_life_result = input_data.get("shelf_life_result", {})
            rag_result = input_data.get("rag_result", {})
            recommendation_result = input_data.get("recommendation_result", {})
            include_explanations = input_data.get("include_explanations", True)
            include_visualizations = input_data.get(
                "include_visualizations",
                self.include_visualizations
            )
            
            # Generate report
            report = await self._generate_report(
                fruit_name=fruit_name,
                detection_result=detection_result,
                quality_result=quality_result,
                shelf_life_result=shelf_life_result,
                rag_result=rag_result,
                recommendation_result=recommendation_result,
                include_explanations=include_explanations,
                include_visualizations=include_visualizations
            )
            
            # Prepare result
            result_data = report
            success = True
            
            self.log_info(f"Report generated for {fruit_name}")
            
        except Exception as e:
            self.log_error(f"Report generation failed: {e}", exc_info=True)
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
    
    async def _generate_report(
        self,
        fruit_name: str,
        detection_result: Dict[str, Any],
        quality_result: Dict[str, Any],
        shelf_life_result: Dict[str, Any],
        rag_result: Dict[str, Any],
        recommendation_result: Dict[str, Any],
        include_explanations: bool,
        include_visualizations: bool
    ) -> Dict[str, Any]:
        """
        Generate a comprehensive report from analysis data.
        """
        # Generate summary
        summary = self._generate_summary(
            fruit_name=fruit_name,
            detection_result=detection_result,
            quality_result=quality_result,
            shelf_life_result=shelf_life_result,
            recommendation_result=recommendation_result
        )
        
        # Generate explanations
        explanations = []
        if include_explanations:
            explanations = self._generate_explanations(
                detection_result=detection_result,
                quality_result=quality_result,
                shelf_life_result=shelf_life_result,
                recommendation_result=recommendation_result
            )
        
        # Generate sections
        sections = self._generate_sections(
            detection_result=detection_result,
            quality_result=quality_result,
            shelf_life_result=shelf_life_result,
            rag_result=rag_result,
            recommendation_result=recommendation_result
        )
        
        # Generate visualizations
        visualizations = []
        if include_visualizations:
            visualizations = self._generate_visualizations(
                quality_result=quality_result,
                shelf_life_result=shelf_life_result
            )
        
        # Compile report
        report = {
            "title": f"FruitSense AI Analysis Report: {fruit_name.title()}",
            "fruit_name": fruit_name,
            "timestamp": datetime.now().isoformat(),
            "summary": summary,
            "explanations": explanations,
            "sections": sections,
            "visualizations": visualizations,
            "raw_data": {
                "detection": detection_result,
                "quality": quality_result,
                "shelf_life": shelf_life_result,
                "rag": rag_result,
                "recommendations": recommendation_result
            } if self.include_raw_data else {},
            "metadata": {
                "version": "1.0.0",
                "include_explanations": include_explanations,
                "include_visualizations": include_visualizations,
            }
        }
        
        return report
    
    def _generate_summary(
        self,
        fruit_name: str,
        detection_result: Dict[str, Any],
        quality_result: Dict[str, Any],
        shelf_life_result: Dict[str, Any],
        recommendation_result: Dict[str, Any]
    ) -> AnalysisSummary:
        """Generate a summary of the analysis."""
        quality_grade = quality_result.get("quality_grade", "unknown")
        freshness_level = quality_result.get("freshness_level", "unknown")
        quality_score = quality_result.get("quality_score", 0.0)
        
        estimated_days = shelf_life_result.get("estimated_days", 0.0)
        confidence = shelf_life_result.get("confidence", 0.0)
        
        num_detections = len(detection_result.get("detected_fruits", []))
        
        status = self._determine_status(quality_grade, estimated_days, quality_score)
        
        key_findings = self._extract_key_findings(
            detection_result=detection_result,
            quality_result=quality_result,
            shelf_life_result=shelf_life_result
        )
        
        key_recommendations = []
        if recommendation_result:
            storage_rec = recommendation_result.get("storage_recommendation", {})
            selling_rec = recommendation_result.get("selling_recommendation", {})
            
            if storage_rec:
                key_recommendations.extend(storage_rec.get("recommendations", [])[:2])
            if selling_rec:
                key_recommendations.extend(selling_rec.get("selling_recommendations", [])[:2])
        
        summary_text = self._generate_summary_text(
            fruit_name,
            quality_grade,
            freshness_level,
            estimated_days,
            confidence
        )
        
        return AnalysisSummary(
            fruit_name=fruit_name,
            quality_grade=quality_grade,
            freshness_level=freshness_level,
            quality_score=quality_score,
            estimated_shelf_life_days=estimated_days,
            confidence=confidence,
            status=status,
            key_findings=key_findings,
            key_recommendations=key_recommendations[:3],
            summary_text=summary_text
        )
    
    def _determine_status(self, quality_grade: str, estimated_days: float, quality_score: float) -> str:
        """Determine the overall status of the fruit."""
        if quality_grade.lower() == "rotten" or estimated_days < 1:
            return "critical"
        elif quality_grade.lower() in ["excellent", "good"] and estimated_days > 5:
            return "excellent"
        elif quality_grade.lower() in ["good", "fair"] and estimated_days > 3:
            return "good"
        elif quality_grade.lower() in ["fair"] or estimated_days > 1:
            return "fair"
        else:
            return "poor"
    
    def _extract_key_findings(
        self,
        detection_result: Dict[str, Any],
        quality_result: Dict[str, Any],
        shelf_life_result: Dict[str, Any]
    ) -> List[str]:
        """Extract key findings from the analysis data."""
        findings = []
        
        if detection_result:
            num_fruits = detection_result.get("num_fruits_detected", 0)
            if num_fruits > 0:
                findings.append(f"Detected {num_fruits} fruit(s) in the image")
            else:
                findings.append("No fruits detected in the image")
        
        if quality_result:
            quality_grade = quality_result.get("quality_grade", "unknown")
            freshness_level = quality_result.get("freshness_level", "unknown")
            defect_count = quality_result.get("defect_count", 0)
            
            findings.append(f"Quality grade: {quality_grade.upper()}")
            findings.append(f"Freshness level: {freshness_level.upper()}")
            
            if defect_count > 0:
                findings.append(f"Found {defect_count} defect(s)")
        
        if shelf_life_result:
            estimated_days = shelf_life_result.get("estimated_days", 0)
            confidence = shelf_life_result.get("confidence", 0)
            
            findings.append(
                f"Estimated shelf life: {estimated_days:.1f} days "
                f"(confidence: {confidence:.1%})"
            )
        
        return findings
    
    def _generate_summary_text(
        self,
        fruit_name: str,
        quality_grade: str,
        freshness_level: str,
        estimated_days: float,
        confidence: float
    ) -> str:
        """Generate a human-readable summary text."""
        if confidence < 0.3:
            confidence_text = "with low confidence"
        elif confidence < 0.6:
            confidence_text = "with moderate confidence"
        else:
            confidence_text = "with high confidence"
        
        return (
            f"The {fruit_name} was assessed as {quality_grade.lower()} quality "
            f"with a freshness level of {freshness_level.lower()} {confidence_text}. "
            f"The estimated shelf life is approximately {estimated_days:.1f} days."
        )
    
    def _generate_explanations(
        self,
        detection_result: Dict[str, Any],
        quality_result: Dict[str, Any],
        shelf_life_result: Dict[str, Any],
        recommendation_result: Dict[str, Any]
    ) -> List[DecisionExplanation]:
        """Generate explanations for the decisions made by each agent."""
        explanations = []
        
        if detection_result:
            num_fruits = detection_result.get("num_fruits_detected", 0)
            if num_fruits > 0:
                detected_fruits = detection_result.get("detected_fruits", [])
                fruit_names = [f.get("fruit_name", "unknown") for f in detected_fruits[:3]]
                explanation = f"The system detected {len(fruit_names)} fruits: {', '.join(fruit_names)}."
            else:
                explanation = "No fruits were detected in the provided image."
            
            explanations.append(
                DecisionExplanation(
                    agent="detection",
                    decision="Fruit Identification",
                    explanation=explanation,
                    confidence=detection_result.get("confidence", 0.5),
                    factors=["Image analysis", "YOLO model prediction", "Bounding box detection"]
                )
            )
        
        if quality_result:
            quality_grade = quality_result.get("quality_grade", "unknown")
            freshness_level = quality_result.get("freshness_level", "unknown")
            defect_count = quality_result.get("defect_count", 0)
            
            explanation = f"The fruit was assessed as {quality_grade.lower()} quality with a freshness level of {freshness_level.lower()}."
            
            if defect_count > 0:
                defects = quality_result.get("defects", [])
                defect_types = [d.get("type", "unknown") for d in defects[:3]]
                explanation += f" Detected {defect_count} defect(s) including: {', '.join(defect_types)}."
            
            explanations.append(
                DecisionExplanation(
                    agent="quality",
                    decision="Quality Assessment",
                    explanation=explanation,
                    confidence=quality_result.get("confidence", 0.5),
                    factors=[
                        "Color analysis",
                        "Texture analysis",
                        "Defect detection",
                        "Freshness indicators"
                    ]
                )
            )
        
        if shelf_life_result:
            estimated_days = shelf_life_result.get("estimated_days", 0)
            confidence = shelf_life_result.get("confidence", 0)
            
            explanation = (
                f"The estimated shelf life is {estimated_days:.1f} days with {confidence:.1%} confidence. "
                f"This prediction is based on the quality assessment and environmental factors."
            )
            
            explanations.append(
                DecisionExplanation(
                    agent="shelf_life",
                    decision="Shelf Life Prediction",
                    explanation=explanation,
                    confidence=confidence,
                    factors=[
                        "Quality score",
                        "Fruit type",
                        "Storage conditions",
                        "Environmental factors"
                    ]
                )
            )
        
        if recommendation_result:
            storage_rec = recommendation_result.get("storage_recommendation", {})
            selling_rec = recommendation_result.get("selling_recommendation", {})
            
            explanation_parts = []
            
            if storage_rec:
                rec_text = storage_rec.get("recommendations", [])[:2]
                if rec_text:
                    explanation_parts.append(f"Storage: {rec_text[0]}")
            
            if selling_rec:
                rec_text = selling_rec.get("selling_recommendations", [])[:2]
                if rec_text:
                    explanation_parts.append(f"Selling: {rec_text[0]}")
            
            explanation = " ".join(explanation_parts) if explanation_parts else "Recommendations provided based on quality and shelf life analysis."
            
            explanations.append(
                DecisionExplanation(
                    agent="recommendation",
                    decision="Recommendation Generation",
                    explanation=explanation,
                    confidence=recommendation_result.get("confidence", 0.5),
                    factors=[
                        "Quality assessment",
                        "Shelf life prediction",
                        "Market conditions",
                        "Fruit characteristics"
                    ]
                )
            )
        
        return explanations
    
    def _generate_sections(
        self,
        detection_result: Dict[str, Any],
        quality_result: Dict[str, Any],
        shelf_life_result: Dict[str, Any],
        rag_result: Dict[str, Any],
        recommendation_result: Dict[str, Any]
    ) -> List[ReportSection]:
        """Generate report sections."""
        sections = []
        
        # Section 1: Overview
        sections.append(
            ReportSection(
                title="Overview",
                content={
                    "detection_count": len(detection_result.get("detected_fruits", [])),
                    "quality_grade": quality_result.get("quality_grade", "unknown"),
                    "freshness_level": quality_result.get("freshness_level", "unknown"),
                    "quality_score": quality_result.get("quality_score", 0.0),
                    "estimated_shelf_life": shelf_life_result.get("estimated_days", 0.0),
                },
                order=1,
                section_type="overview"
            )
        )
        
        # Section 2: Detection Results
        sections.append(
            ReportSection(
                title="Detection Results",
                content={
                    "num_fruits_detected": len(detection_result.get("detected_fruits", [])),
                    "detected_fruits": detection_result.get("detected_fruits", []),
                    "inference_time_ms": detection_result.get("inference_time_ms", 0),
                },
                order=2,
                section_type="detection"
            )
        )
        
        # Section 3: Quality Assessment
        sections.append(
            ReportSection(
                title="Quality Assessment",
                content={
                    "quality_grade": quality_result.get("quality_grade", "unknown"),
                    "freshness_level": quality_result.get("freshness_level", "unknown"),
                    "quality_score": quality_result.get("quality_score", 0.0),
                    "defect_count": quality_result.get("defect_count", 0),
                    "defects": quality_result.get("defects", []),
                    "confidence": quality_result.get("confidence", 0.0),
                },
                order=3,
                section_type="quality"
            )
        )
        
        # Section 4: Shelf Life
        sections.append(
            ReportSection(
                title="Shelf Life Prediction",
                content={
                    "estimated_days": shelf_life_result.get("estimated_days", 0.0),
                    "min_days": shelf_life_result.get("min_days", 0.0),
                    "max_days": shelf_life_result.get("max_days", 0.0),
                    "confidence": shelf_life_result.get("confidence", 0.0),
                    "storage_recommendation": shelf_life_result.get("storage_recommendation", ""),
                },
                order=4,
                section_type="shelf_life"
            )
        )
        
        # Section 5: Recommendations
        sections.append(
            ReportSection(
                title="Recommendations",
                content={
                    "summary": recommendation_result.get("summary", ""),
                    "storage": recommendation_result.get("storage_recommendation", {}),
                    "selling": recommendation_result.get("selling_recommendation", {}),
                    "priority": recommendation_result.get("overall_priority", "medium"),
                },
                order=5,
                section_type="recommendations"
            )
        )
        
        # Section 6: Knowledge (if available)
        if rag_result:
            sections.append(
                ReportSection(
                    title="Knowledge Base",
                    content={
                        "knowledge": rag_result.get("information", []),
                        "sources": rag_result.get("sources", []),
                        "confidence": rag_result.get("confidence", 0.0),
                    },
                    order=6,
                    section_type="knowledge"
                )
            )
        
        return sections
    
    def _generate_visualizations(
        self,
        quality_result: Dict[str, Any],
        shelf_life_result: Dict[str, Any]
    ) -> List[VisualData]:
        """Generate visualizations for the report."""
        visualizations = []
        
        # Quality score visualization
        quality_score = quality_result.get("quality_score", 0.0)
        visualizations.append(
            VisualData(
                type="quality_score",
                data={
                    "score": quality_score,
                    "max_score": 1.0,
                    "grade": quality_result.get("quality_grade", "unknown"),
                },
                description="Quality Score Visualization"
            )
        )
        
        # Shelf life visualization
        estimated_days = shelf_life_result.get("estimated_days", 0.0)
        min_days = shelf_life_result.get("min_days", 0.0)
        max_days = shelf_life_result.get("max_days", 0.0)
        
        visualizations.append(
            VisualData(
                type="shelf_life",
                data={
                    "estimated": estimated_days,
                    "min": min_days,
                    "max": max_days,
                    "confidence": shelf_life_result.get("confidence", 0.0),
                },
                description="Shelf Life Range Visualization"
            )
        )
        
        # Metrics visualization
        quality_grade = quality_result.get("quality_grade", "unknown")
        freshness_level = quality_result.get("freshness_level", "unknown")
        
        visualizations.append(
            VisualData(
                type="metrics",
                data={
                    "quality_grade": quality_grade,
                    "freshness_level": freshness_level,
                    "quality_score": quality_score,
                    "estimated_days": estimated_days,
                    "defect_count": quality_result.get("defect_count", 0),
                },
                description="Key Metrics Summary"
            )
        )
        
        return visualizations
    
    def validate_input(self, input_data: Dict[str, Any]) -> bool:
        """Validate input data."""
        if "fruit_name" not in input_data:
            self.log_error("fruit_name is required")
            return False
        
        return True
    
    def get_required_inputs(self) -> set:
        """Get the set of required input keys."""
        return {"fruit_name"}



