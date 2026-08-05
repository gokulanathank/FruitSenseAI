"""
FruitSense AI - Result Card Component

This module provides a professional, reusable result card component
for displaying AI analysis predictions with visual indicators.

Author: FruitSense AI Team
Version: 1.0.0
"""

import streamlit as st
from typing import Optional, Dict, Any, Union, List, Tuple
from datetime import datetime
import re
from enum import Enum

# ============================================================
# Enums and Constants
# ============================================================

class QualityGrade(str, Enum):
    """Quality grade enumeration with display properties."""
    EXCELLENT = "excellent"
    GOOD = "good"
    FAIR = "fair"
    POOR = "poor"
    ROTTEN = "rotten"
    UNKNOWN = "unknown"
    
    @property
    def display_name(self) -> str:
        """Get display name for the grade."""
        return self.value.title()
    
    @property
    def color(self) -> str:
        """Get color for the grade."""
        colors = {
            "excellent": "#4CAF50",
            "good": "#8BC34A",
            "fair": "#FFC107",
            "poor": "#FF5722",
            "rotten": "#9E9E9E",
            "unknown": "#666666",
        }
        return colors.get(self.value, "#666666")
    
    @property
    def background_color(self) -> str:
        """Get background color for the grade."""
        bg_colors = {
            "excellent": "#E8F5E9",
            "good": "#F1F8E9",
            "fair": "#FFF8E1",
            "poor": "#FBE9E7",
            "rotten": "#F5F5F5",
            "unknown": "#F5F5F5",
        }
        return bg_colors.get(self.value, "#F5F5F5")
    
    @property
    def icon(self) -> str:
        """Get icon for the grade."""
        icons = {
            "excellent": "🌟",
            "good": "👍",
            "fair": "👌",
            "poor": "⚠️",
            "rotten": "💀",
            "unknown": "❓",
        }
        return icons.get(self.value, "❓")


class FreshnessLevel(str, Enum):
    """Freshness level enumeration with display properties."""
    EXCELLENT = "excellent"
    FRESH = "fresh"
    PARTIALLY_FRESH = "partially_fresh"
    STALE = "stale"
    ROTTEN = "rotten"
    UNKNOWN = "unknown"
    
    @property
    def display_name(self) -> str:
        """Get display name for the freshness level."""
        names = {
            "excellent": "Excellent",
            "fresh": "Fresh",
            "partially_fresh": "Partially Fresh",
            "stale": "Stale",
            "rotten": "Rotten",
            "unknown": "Unknown",
        }
        return names.get(self.value, "Unknown")
    
    @property
    def color(self) -> str:
        """Get color for the freshness level."""
        colors = {
            "excellent": "#2E7D32",
            "fresh": "#43A047",
            "partially_fresh": "#FFA726",
            "stale": "#EF5350",
            "rotten": "#9E9E9E",
            "unknown": "#666666",
        }
        return colors.get(self.value, "#666666")
    
    @property
    def icon(self) -> str:
        """Get icon for the freshness level."""
        icons = {
            "excellent": "🌱",
            "fresh": "🌿",
            "partially_fresh": "🍃",
            "stale": "🌾",
            "rotten": "💀",
            "unknown": "❓",
        }
        return icons.get(self.value, "❓")


class PriorityLevel(str, Enum):
    """Priority level enumeration."""
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    
    @property
    def display_name(self) -> str:
        """Get display name for the priority level."""
        names = {
            "critical": "Critical",
            "high": "High",
            "medium": "Medium",
            "low": "Low",
        }
        return names.get(self.value, "Unknown")
    
    @property
    def color(self) -> str:
        """Get color for the priority level."""
        colors = {
            "critical": "#D32F2F",
            "high": "#F57C00",
            "medium": "#FFC107",
            "low": "#388E3C",
        }
        return colors.get(self.value, "#666666")
    
    @property
    def icon(self) -> str:
        """Get icon for the priority level."""
        icons = {
            "critical": "🚨",
            "high": "⚠️",
            "medium": "ℹ️",
            "low": "✅",
        }
        return icons.get(self.value, "ℹ️")


class ResultCardConfig:
    """Configuration for the result card component."""
    
    # Display limits
    MAX_RECOMMENDATIONS = 5
    MAX_EXPLANATIONS = 3
    MAX_TITLE_LENGTH = 50
    
    # Card styles
    CARD_PADDING = "20px"
    CARD_BORDER_RADIUS = "12px"
    CARD_SHADOW = "0 2px 10px rgba(0,0,0,0.08)"
    
    # Layout
    METRICS_PER_ROW = 3


# ============================================================
# Data Models
# ============================================================

class ResultCardData:
    """
    Data container for result card information.
    
    This class aggregates all data needed to render a result card.
    """
    
    def __init__(
        self,
        fruit_name: str,
        confidence: float = 0.0,
        quality_grade: Union[QualityGrade, str] = QualityGrade.UNKNOWN,
        freshness_level: Union[FreshnessLevel, str] = FreshnessLevel.UNKNOWN,
        quality_score: float = 0.0,
        shelf_life_days: float = 0.0,
        freshness_score: float = 0.0,
        recommendations: Optional[List[str]] = None,
        priority: Union[PriorityLevel, str] = PriorityLevel.MEDIUM,
        defects: Optional[List[Dict[str, Any]]] = None,
        explanations: Optional[List[str]] = None,
        timestamp: Optional[datetime] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Initialize ResultCardData.
        
        Args:
            fruit_name: Name of the fruit
            confidence: Overall confidence score (0-1)
            quality_grade: Quality grade
            freshness_level: Freshness level
            quality_score: Quality score (0-1)
            shelf_life_days: Estimated shelf life in days
            freshness_score: Freshness score (0-1)
            recommendations: List of recommendations
            priority: Priority level
            defects: List of detected defects
            explanations: AI decision explanations
            timestamp: Analysis timestamp
            metadata: Additional metadata
        """
        self.fruit_name = fruit_name
        self.confidence = min(1.0, max(0.0, confidence))
        self.quality_grade = quality_grade if isinstance(quality_grade, QualityGrade) else QualityGrade(quality_grade)
        self.freshness_level = freshness_level if isinstance(freshness_level, FreshnessLevel) else FreshnessLevel(freshness_level)
        self.quality_score = min(1.0, max(0.0, quality_score))
        self.shelf_life_days = max(0.0, shelf_life_days)
        self.freshness_score = min(1.0, max(0.0, freshness_score))
        self.recommendations = recommendations or []
        self.priority = priority if isinstance(priority, PriorityLevel) else PriorityLevel(priority)
        self.defects = defects or []
        self.explanations = explanations or []
        self.timestamp = timestamp or datetime.now()
        self.metadata = metadata or {}
    
    @classmethod
    def from_analysis_result(cls, result: Dict[str, Any]) -> "ResultCardData":
        """
        Create ResultCardData from an analysis API response.
        
        Args:
            result: Analysis result dictionary
            
        Returns:
            ResultCardData: Populated result card data
        """
        data = result.get("data", {})
        
        return cls(
            fruit_name=result.get("fruit_name", "Unknown Fruit"),
            confidence=result.get("confidence", 0.0),
            quality_grade=data.get("quality", {}).get("quality_grade", "unknown"),
            freshness_level=data.get("quality", {}).get("freshness_level", "unknown"),
            quality_score=data.get("quality", {}).get("quality_score", 0.0),
            shelf_life_days=data.get("shelf_life", {}).get("estimated_days", 0.0),
            freshness_score=data.get("quality", {}).get("freshness_score", 0.0),
            recommendations=data.get("recommendations", {}).get("selling_recommendations", []),
            priority=data.get("recommendations", {}).get("overall_priority", "medium"),
            defects=data.get("quality", {}).get("defects", []),
            explanations=data.get("report", {}).get("explanations", []),
            timestamp=datetime.now(),
            metadata=result.get("metadata", {}),
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "fruit_name": self.fruit_name,
            "confidence": self.confidence,
            "quality_grade": self.quality_grade.value,
            "freshness_level": self.freshness_level.value,
            "quality_score": self.quality_score,
            "shelf_life_days": self.shelf_life_days,
            "freshness_score": self.freshness_score,
            "recommendations": self.recommendations,
            "priority": self.priority.value,
            "defects": self.defects,
            "explanations": self.explanations,
            "timestamp": self.timestamp.isoformat(),
        }


# ============================================================
# Result Card Component
# ============================================================

class ResultCard:
    """
    Professional result card component for Streamlit.
    
    This class renders a beautiful, information-rich card for displaying
    AI analysis results with visual indicators and actionable insights.
    
    Example:
        >>> card_data = ResultCardData(
        ...     fruit_name="Apple",
        ...     confidence=0.95,
        ...     quality_grade=QualityGrade.EXCELLENT,
        ... )
        >>> card = ResultCard()
        >>> card.render(card_data)
    """
    
    def __init__(self, config: Optional[ResultCardConfig] = None) -> None:
        """
        Initialize the result card component.
        
        Args:
            config: Optional configuration override
        """
        self._config = config or ResultCardConfig()
    
    def render(
        self,
        data: ResultCardData,
        expanded: bool = True,
        show_explanations: bool = True,
        show_defects: bool = True,
        width: str = "full",
        key: Optional[str] = None,
    ) -> None:
        """
        Render the result card.
        
        Args:
            data: Result card data
            expanded: Whether the card starts expanded
            show_explanations: Whether to show AI explanations
            show_defects: Whether to show defect details
            width: Card width ('full', 'wide', or 'normal')
            key: Optional unique key for the card
        """
        try:
            card_key = key or f"result_card_{data.fruit_name}_{id(data)}"
            
            # Render card header
            self._render_header(data, card_key)
            
            # Render main content
            with st.expander("📊 View Full Analysis", expanded=expanded):
                self._render_metrics(data)
                self._render_quality_indicators(data)
                self._render_recommendations(data)
                
                if show_defects and data.defects:
                    self._render_defects(data)
                
                if show_explanations and data.explanations:
                    self._render_explanations(data)
                
                self._render_footer(data)
                
        except Exception as e:
            st.error(f"Failed to render result card: {str(e)}")
    
    def _render_header(self, data: ResultCardData, key: str) -> None:
        """
        Render the card header with fruit name and key metrics.
        
        Args:
            data: Result card data
            key: Unique card key
        """
        # Determine grade color
        grade_color = data.quality_grade.color
        grade_icon = data.quality_grade.icon
        
        # Priority badge
        priority_icon = data.priority.icon
        priority_color = data.priority.color
        
        # Create header HTML
        header_html = f"""
        <div style="
            padding: {self._config.CARD_PADDING};
            background: linear-gradient(135deg, #f8f9fa 0%, #ffffff 100%);
            border-radius: {self._config.CARD_BORDER_RADIUS} {self._config.CARD_BORDER_RADIUS} 0 0;
            border-left: 4px solid {grade_color};
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 10px;
        ">
            <div style="display: flex; align-items: center; gap: 12px;">
                <span style="font-size: 2em;">{grade_icon}</span>
                <div>
                    <h3 style="margin: 0; font-size: 1.4em; color: #1a1a2e;">
                        {data.fruit_name.title()}
                    </h3>
                    <p style="margin: 2px 0 0 0; color: #666; font-size: 0.85em;">
                        {data.quality_grade.display_name} Quality • 
                        {data.freshness_level.display_name}
                    </p>
                </div>
            </div>
            <div style="display: flex; align-items: center; gap: 15px; flex-wrap: wrap;">
                <div style="text-align: center;">
                    <div style="font-size: 1.2em; font-weight: bold; color: {grade_color};">
                        {data.confidence:.1%}
                    </div>
                    <div style="font-size: 0.7em; color: #888;">Confidence</div>
                </div>
                <div style="text-align: center;">
                    <div style="font-size: 1.2em; font-weight: bold; color: #2E7D32;">
                        {data.shelf_life_days:.1f}
                    </div>
                    <div style="font-size: 0.7em; color: #888;">Days Left</div>
                </div>
                <div style="
                    padding: 4px 12px;
                    background: {priority_color};
                    color: white;
                    border-radius: 20px;
                    font-size: 0.8em;
                    font-weight: 600;
                    display: inline-flex;
                    align-items: center;
                    gap: 4px;
                ">
                    {priority_icon} {data.priority.display_name} Priority
                </div>
            </div>
        </div>
        """
        
        st.markdown(header_html, unsafe_allow_html=True)
    
    def _render_metrics(self, data: ResultCardData) -> None:
        """
        Render key metrics in a grid layout.
        
        Args:
            data: Result card data
        """
        st.markdown("---")
        st.markdown("#### 📊 Key Metrics")
        
        # Determine colors
        quality_color = data.quality_grade.color
        freshness_color = data.freshness_level.color
        
        # Create metrics grid
        cols = st.columns(self._config.METRICS_PER_ROW)
        
        metrics = [
            {
                "label": "Quality Score",
                "value": f"{data.quality_score:.1%}",
                "color": quality_color,
                "help": "Overall quality assessment score",
            },
            {
                "label": "Freshness Score",
                "value": f"{data.freshness_score:.1%}",
                "color": freshness_color,
                "help": "Freshness level score",
            },
            {
                "label": "Shelf Life",
                "value": f"{data.shelf_life_days:.1f} days",
                "color": "#2E7D32",
                "help": "Estimated remaining shelf life",
            },
        ]
        
        for i, metric in enumerate(metrics):
            with cols[i % self._config.METRICS_PER_ROW]:
                st.markdown(f"""
                <div style="
                    background: #f8f9fa;
                    padding: 12px;
                    border-radius: 8px;
                    text-align: center;
                    border-bottom: 3px solid {metric['color']};
                ">
                    <div style="font-size: 1.4em; font-weight: bold; color: {metric['color']};">
                        {metric['value']}
                    </div>
                    <div style="font-size: 0.8em; color: #666;">
                        {metric['label']}
                    </div>
                </div>
                """, unsafe_allow_html=True)
    
    def _render_quality_indicators(self, data: ResultCardData) -> None:
        """
        Render quality and freshness indicators.
        
        Args:
            data: Result card data
        """
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 🔬 Quality Grade")
            grade_color = data.quality_grade.color
            bg_color = data.quality_grade.background_color
            
            st.markdown(f"""
            <div style="
                background: {bg_color};
                padding: 15px;
                border-radius: 8px;
                text-align: center;
                border: 2px solid {grade_color};
            ">
                <div style="font-size: 2.5em;">{data.quality_grade.icon}</div>
                <div style="font-size: 1.5em; font-weight: bold; color: {grade_color};">
                    {data.quality_grade.display_name}
                </div>
                <div style="font-size: 0.8em; color: #666; margin-top: 5px;">
                    Quality Grade
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("#### 🌿 Freshness Level")
            freshness_color = data.freshness_level.color
            
            st.markdown(f"""
            <div style="
                background: #f8f9fa;
                padding: 15px;
                border-radius: 8px;
                text-align: center;
                border: 2px solid {freshness_color};
            ">
                <div style="font-size: 2.5em;">{data.freshness_level.icon}</div>
                <div style="font-size: 1.5em; font-weight: bold; color: {freshness_color};">
                    {data.freshness_level.display_name}
                </div>
                <div style="font-size: 0.8em; color: #666; margin-top: 5px;">
                    Freshness Level
                </div>
            </div>
            """, unsafe_allow_html=True)
    
    def _render_recommendations(self, data: ResultCardData) -> None:
        """
        Render recommendations.
        
        Args:
            data: Result card data
        """
        if not data.recommendations:
            return
        
        st.markdown("---")
        st.markdown("#### 💡 Recommendations")
        
        # Priority badge
        priority_color = data.priority.color
        st.markdown(f"""
        <div style="
            background: {priority_color};
            padding: 8px 16px;
            border-radius: 20px;
            display: inline-block;
            margin-bottom: 12px;
        ">
            <span style="color: white; font-weight: 600;">
                {data.priority.icon} {data.priority.display_name} Priority
            </span>
        </div>
        """, unsafe_allow_html=True)
        
        # Show recommendations
        for i, rec in enumerate(data.recommendations[:self._config.MAX_RECOMMENDATIONS]):
            st.markdown(f"""
            <div style="
                padding: 8px 12px;
                margin: 4px 0;
                background: #f8f9fa;
                border-radius: 6px;
                border-left: 3px solid {priority_color};
                font-size: 0.9em;
            ">
                {i+1}. {rec}
            </div>
            """, unsafe_allow_html=True)
        
        if len(data.recommendations) > self._config.MAX_RECOMMENDATIONS:
            st.caption(f"Showing {self._config.MAX_RECOMMENDATIONS} of {len(data.recommendations)} recommendations")
    
    def _render_defects(self, data: ResultCardData) -> None:
        """
        Render detected defects.
        
        Args:
            data: Result card data
        """
        if not data.defects:
            return
        
        st.markdown("---")
        st.markdown("#### 🚨 Detected Defects")
        
        # Create a table-like display for defects
        defect_data = []
        for defect in data.defects[:5]:
            defect_type = defect.get("type", "Unknown").title()
            severity = defect.get("severity", 0.0)
            severity_label = "🔴 Severe" if severity > 0.7 else "🟡 Moderate" if severity > 0.3 else "🟢 Mild"
            
            defect_data.append({
                "Type": defect_type,
                "Severity": severity_label,
                "Confidence": f"{defect.get('confidence', 0.0):.1%}",
            })
        
        if defect_data:
            st.table(defect_data)
        
        if len(data.defects) > 5:
            st.caption(f"Showing 5 of {len(data.defects)} defects")
    
    def _render_explanations(self, data: ResultCardData) -> None:
        """
        Render AI explanations.
        
        Args:
            data: Result card data
        """
        if not data.explanations:
            return
        
        st.markdown("---")
        st.markdown("#### 🤔 AI Decision Explanations")
        
        for i, explanation in enumerate(data.explanations[:self._config.MAX_EXPLANATIONS]):
            with st.expander(f"📌 Explanation {i+1}"):
                st.markdown(explanation)
        
        if len(data.explanations) > self._config.MAX_EXPLANATIONS:
            st.caption(f"Showing {self._config.MAX_EXPLANATIONS} of {len(data.explanations)} explanations")
    
    def _render_footer(self, data: ResultCardData) -> None:
        """
        Render the card footer with metadata.
        
        Args:
            data: Result card data
        """
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.caption(f"🕐 Analyzed: {data.timestamp.strftime('%Y-%m-%d %H:%M:%S')}")
        
        with col2:
            if data.metadata:
                # Show some metadata
                metadata_items = []
                for key, value in list(data.metadata.items())[:3]:
                    if isinstance(value, (int, float, str)):
                        metadata_items.append(f"{key}: {value}")
                if metadata_items:
                    st.caption(" | ".join(metadata_items))


# ============================================================
# Convenience Functions
# ============================================================

def render_result_card(
    data: Union[ResultCardData, Dict[str, Any]],
    expanded: bool = True,
    show_explanations: bool = True,
    show_defects: bool = True,
    key: Optional[str] = None,
) -> None:
    """
    Convenience function to render a result card.
    
    Args:
        data: ResultCardData or analysis result dictionary
        expanded: Whether the card starts expanded
        show_explanations: Whether to show AI explanations
        show_defects: Whether to show defect details
        key: Optional unique key for the card
    """
    if isinstance(data, dict):
        data = ResultCardData.from_analysis_result(data)
    
    card = ResultCard()
    card.render(
        data=data,
        expanded=expanded,
        show_explanations=show_explanations,
        show_defects=show_defects,
        key=key,
    )


def create_result_card_data_from_api(response: Dict[str, Any]) -> ResultCardData:
    """
    Create ResultCardData from API response.
    
    Args:
        response: API response dictionary
        
    Returns:
        ResultCardData: Populated result card data
    """
    return ResultCardData.from_analysis_result(response)


# ============================================================
# Component Registration
# ============================================================

__all__ = [
    "ResultCard",
    "ResultCardData",
    "ResultCardConfig",
    "QualityGrade",
    "FreshnessLevel",
    "PriorityLevel",
    "render_result_card",
    "create_result_card_data_from_api",
]



