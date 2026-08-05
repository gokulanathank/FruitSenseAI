"""
FruitSense AI - Charts Component

This module provides professional, interactive data visualizations using Plotly
for displaying fruit analysis metrics, confidence scores, and predictions.

Author: FruitSense AI Team
Version: 1.0.0
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Optional, Dict, Any, List, Tuple, Union
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from enum import Enum

# ============================================================
# Enums and Constants
# ============================================================

class ChartType(str, Enum):
    """Types of charts available."""
    CONFIDENCE = "confidence"
    SHELF_LIFE = "shelf_life"
    QUALITY_GAUGE = "quality_gauge"
    FRESHNESS_METER = "freshness_meter"
    PREDICTION_SUMMARY = "prediction_summary"
    METRICS_RADAR = "metrics_radar"
    DEFECT_DISTRIBUTION = "defect_distribution"


class ChartTheme:
    """Chart theme configuration."""
    
    # Color palettes
    COLORS = {
        "primary": "#2E7D32",
        "secondary": "#4CAF50",
        "success": "#4CAF50",
        "warning": "#FFC107",
        "danger": "#F44336",
        "info": "#2196F3",
        "purple": "#9C27B0",
        "orange": "#FF9800",
        "teal": "#009688",
    }
    
    QUALITY_GRADES = {
        "excellent": "#4CAF50",
        "good": "#8BC34A",
        "fair": "#FFC107",
        "poor": "#FF5722",
        "rotten": "#9E9E9E",
    }
    
    FRESHNESS_LEVELS = {
        "excellent": "#2E7D32",
        "fresh": "#43A047",
        "partially_fresh": "#FFA726",
        "stale": "#EF5350",
        "rotten": "#9E9E9E",
    }
    
    # Layout
    LAYOUT = {
        "template": "plotly_white",
        "font": {"family": "Arial, sans-serif"},
        "margin": {"l": 40, "r": 40, "t": 40, "b": 40},
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
    }


# ============================================================
# Data Models
# ============================================================

class ChartData:
    """
    Data container for chart visualization.
    
    This class aggregates all data needed to render various charts.
    """
    
    def __init__(
        self,
        fruit_name: str = "Unknown",
        confidence: float = 0.0,
        quality_score: float = 0.0,
        freshness_score: float = 0.0,
        shelf_life_days: float = 0.0,
        quality_grade: str = "unknown",
        freshness_level: str = "unknown",
        defects: Optional[List[Dict[str, Any]]] = None,
        metrics: Optional[Dict[str, float]] = None,
        degradation_curve: Optional[List[Tuple[float, float]]] = None,
        timestamp: Optional[datetime] = None,
    ) -> None:
        """
        Initialize ChartData.
        
        Args:
            fruit_name: Name of the fruit
            confidence: Overall confidence score (0-1)
            quality_score: Quality score (0-1)
            freshness_score: Freshness score (0-1)
            shelf_life_days: Estimated shelf life in days
            quality_grade: Quality grade string
            freshness_level: Freshness level string
            defects: List of detected defects
            metrics: Additional metrics
            degradation_curve: Quality over time data
            timestamp: Analysis timestamp
        """
        self.fruit_name = fruit_name
        self.confidence = min(1.0, max(0.0, confidence))
        self.quality_score = min(1.0, max(0.0, quality_score))
        self.freshness_score = min(1.0, max(0.0, freshness_score))
        self.shelf_life_days = max(0.0, shelf_life_days)
        self.quality_grade = quality_grade.lower()
        self.freshness_level = freshness_level.lower()
        self.defects = defects or []
        self.metrics = metrics or {}
        self.degradation_curve = degradation_curve or []
        self.timestamp = timestamp or datetime.now()
    
    @classmethod
    def from_analysis_result(cls, result: Dict[str, Any]) -> "ChartData":
        """
        Create ChartData from an analysis API response.
        
        Args:
            result: Analysis result dictionary
            
        Returns:
            ChartData: Populated chart data
        """
        data = result.get("data", {})
        quality = data.get("quality", {})
        shelf_life = data.get("shelf_life", {})
        
        # Extract degradation curve
        degradation_curve = shelf_life.get("degradation_curve", [])
        if not degradation_curve and shelf_life.get("estimated_days", 0) > 0:
            # Generate a default degradation curve
            days = shelf_life.get("estimated_days", 7)
            quality_score = quality.get("quality_score", 0.8)
            degradation_curve = [
                (day, quality_score * (1 - (day / days) * 0.3))
                for day in np.linspace(0, days, 10)
            ]
        
        return cls(
            fruit_name=result.get("fruit_name", "Unknown"),
            confidence=result.get("confidence", 0.0),
            quality_score=quality.get("quality_score", 0.0),
            freshness_score=quality.get("freshness_score", quality.get("quality_score", 0.0)),
            shelf_life_days=shelf_life.get("estimated_days", 0.0),
            quality_grade=quality.get("quality_grade", "unknown"),
            freshness_level=quality.get("freshness_level", "unknown"),
            defects=quality.get("defects", []),
            metrics={
                "min_days": shelf_life.get("min_days", 0),
                "max_days": shelf_life.get("max_days", 0),
                "defect_count": len(quality.get("defects", [])),
            },
            degradation_curve=degradation_curve,
            timestamp=datetime.now(),
        )


# ============================================================
# Chart Components
# ============================================================

class Charts:
    """
    Professional chart component for Streamlit using Plotly.
    
    This class provides methods for creating various interactive charts
    for displaying fruit analysis metrics and predictions.
    
    Example:
        >>> chart_data = ChartData.from_analysis_result(result)
        >>> charts = Charts()
        >>> charts.render_confidence_chart(chart_data)
        >>> charts.render_shelf_life_chart(chart_data)
    """
    
    def __init__(self, theme: Optional[ChartTheme] = None) -> None:
        """
        Initialize the charts component.
        
        Args:
            theme: Optional theme override
        """
        self._theme = theme or ChartTheme()
    
    def render_confidence_chart(
        self,
        data: ChartData,
        title: str = "Confidence Scores",
        height: int = 400,
    ) -> None:
        """
        Render a confidence score chart.
        
        Args:
            data: Chart data
            title: Chart title
            height: Chart height in pixels
        """
        try:
            # Prepare data
            metrics = {
                "Overall Confidence": data.confidence,
                "Quality Score": data.quality_score,
                "Freshness Score": data.freshness_score,
            }
            
            # Add additional metrics
            for key, value in data.metrics.items():
                if isinstance(value, (int, float)) and 0 <= value <= 1:
                    metrics[key.replace("_", " ").title()] = value
            
            # Create chart
            fig = go.Figure()
            
            # Add bar chart
            fig.add_trace(go.Bar(
                x=list(metrics.keys()),
                y=list(metrics.values()),
                marker_color=[
                    self._get_color_by_value(v)
                    for v in metrics.values()
                ],
                text=[f"{v:.1%}" for v in metrics.values()],
                textposition="outside",
                textfont=dict(size=12),
                hovertemplate="%{x}<br>Score: %{y:.1%}<extra></extra>",
            ))
            
            # Add threshold line
            fig.add_hline(
                y=0.7,
                line_dash="dash",
                line_color="gray",
                annotation_text="Good Threshold",
                annotation_position="bottom right",
            )
            
            # Update layout
            fig.update_layout(
                title=dict(text=title, font=dict(size=18)),
                xaxis=dict(title="Metric", tickangle=45),
                yaxis=dict(
                    title="Confidence Score",
                    range=[0, 1],
                    tickformat=".0%",
                ),
                height=height,
                showlegend=False,
                **self._theme.LAYOUT,
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
        except Exception as e:
            st.error(f"Failed to render confidence chart: {str(e)}")
    
    def render_shelf_life_chart(
        self,
        data: ChartData,
        title: str = "Shelf Life Prediction",
        height: int = 400,
    ) -> None:
        """
        Render a shelf life timeline chart.
        
        Args:
            data: Chart data
            title: Chart title
            height: Chart height in pixels
        """
        try:
            # Create figure with subplots
            fig = make_subplots(
                rows=1, cols=2,
                subplot_titles=("Quality Over Time", "Shelf Life Range"),
                specs=[[{"type": "scatter"}, {"type": "indicator"}]],
            )
            
            # Quality over time (degradation curve)
            if data.degradation_curve:
                days, quality = zip(*data.degradation_curve)
                
                fig.add_trace(
                    go.Scatter(
                        x=days,
                        y=quality,
                        mode="lines+markers",
                        name="Quality",
                        line=dict(color=self._theme.COLORS["primary"], width=3),
                        marker=dict(size=6),
                        hovertemplate="Day %{x:.1f}<br>Quality: %{y:.1%}<extra></extra>",
                    ),
                    row=1, col=1,
                )
                
                # Add threshold line
                fig.add_hline(
                    y=0.5,
                    line_dash="dash",
                    line_color="red",
                    annotation_text="Minimum Acceptable",
                    annotation_position="bottom right",
                    row=1, col=1,
                )
                
                fig.update_xaxes(
                    title_text="Days",
                    row=1, col=1,
                )
                fig.update_yaxes(
                    title_text="Quality Score",
                    range=[0, 1],
                    tickformat=".0%",
                    row=1, col=1,
                )
            else:
                # Show estimated shelf life only
                fig.add_trace(
                    go.Scatter(
                        x=[0, data.shelf_life_days],
                        y=[1, 0.5],
                        mode="lines",
                        name="Quality Projection",
                        line=dict(color=self._theme.COLORS["primary"], width=3),
                    ),
                    row=1, col=1,
                )
                fig.add_annotation(
                    text=f"Est. Shelf Life: {data.shelf_life_days:.1f} days",
                    x=data.shelf_life_days / 2,
                    y=0.75,
                    row=1, col=1,
                    showarrow=False,
                )
            
            # Shelf life range indicator
            min_days = data.metrics.get("min_days", data.shelf_life_days * 0.7)
            max_days = data.metrics.get("max_days", data.shelf_life_days * 1.3)
            
            fig.add_trace(
                go.Indicator(
                    mode="gauge+number+delta",
                    value=data.shelf_life_days,
                    title=dict(text="Est. Days"),
                    delta=dict(
                        reference=data.shelf_life_days,
                        increasing=dict(color="green"),
                        decreasing=dict(color="red"),
                    ),
                    gauge=dict(
                        axis=dict(range=[0, max_days * 1.2]),
                        bar=dict(color=self._theme.COLORS["primary"]),
                        steps=[
                            dict(range=[0, min_days], color="rgba(244, 67, 54, 0.3)"),
                            dict(range=[min_days, max_days], color="rgba(76, 175, 80, 0.3)"),
                            dict(range=[max_days, max_days * 1.2], color="rgba(255, 193, 7, 0.3)"),
                        ],
                        threshold=dict(
                            line=dict(color="red", width=4),
                            thickness=0.75,
                            value=min_days,
                        ),
                    ),
                ),
                row=1, col=2,
            )
            
            # Update layout
            fig.update_layout(
                title=dict(text=title, font=dict(size=18)),
                height=height,
                showlegend=False,
                **self._theme.LAYOUT,
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
        except Exception as e:
            st.error(f"Failed to render shelf life chart: {str(e)}")
    
    def render_quality_gauge(
        self,
        data: ChartData,
        title: str = "Quality Score",
        height: int = 350,
    ) -> None:
        """
        Render a quality gauge chart.
        
        Args:
            data: Chart data
            title: Chart title
            height: Chart height in pixels
        """
        try:
            # Create gauge chart
            fig = go.Figure()
            
            # Determine color
            color = self._get_grade_color(data.quality_grade)
            grade_display = data.quality_grade.title() if data.quality_grade else "Unknown"
            
            fig.add_trace(
                go.Indicator(
                    mode="gauge+number+delta",
                    value=data.quality_score * 100,
                    title=dict(
                        text=f"{grade_display}<br><span style='font-size:14px;color:gray;'>{title}</span>",
                        font=dict(size=16),
                    ),
                    delta=dict(
                        reference=70,
                        increasing=dict(color="green"),
                        decreasing=dict(color="red"),
                    ),
                    gauge=dict(
                        axis=dict(
                            range=[0, 100],
                            tickwidth=1,
                            tickcolor="darkgray",
                        ),
                        bar=dict(color=color),
                        bgcolor="white",
                        borderwidth=2,
                        bordercolor="gray",
                        steps=[
                            dict(range=[0, 30], color="rgba(244, 67, 54, 0.3)"),
                            dict(range=[30, 50], color="rgba(255, 193, 7, 0.3)"),
                            dict(range=[50, 70], color="rgba(255, 193, 7, 0.3)"),
                            dict(range=[70, 85], color="rgba(139, 195, 74, 0.3)"),
                            dict(range=[85, 100], color="rgba(76, 175, 80, 0.3)"),
                        ],
                        threshold=dict(
                            line=dict(color="red", width=4),
                            thickness=0.75,
                            value=70,
                        ),
                    ),
                )
            )
            
            fig.update_layout(
                title=dict(text=title, font=dict(size=18)),
                height=height,
                **self._theme.LAYOUT,
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
        except Exception as e:
            st.error(f"Failed to render quality gauge: {str(e)}")
    
    def render_freshness_meter(
        self,
        data: ChartData,
        title: str = "Freshness Level",
        height: int = 350,
    ) -> None:
        """
        Render a freshness meter chart.
        
        Args:
            data: Chart data
            title: Chart title
            height: Chart height in pixels
        """
        try:
            # Create gauge chart for freshness
            fig = go.Figure()
            
            # Determine color
            color = self._get_freshness_color(data.freshness_level)
            freshness_display = data.freshness_level.replace("_", " ").title() if data.freshness_level else "Unknown"
            
            # Score mapping for freshness levels
            score_mapping = {
                "excellent": 90,
                "fresh": 75,
                "partially_fresh": 55,
                "stale": 35,
                "rotten": 15,
                "unknown": 50,
            }
            score = score_mapping.get(data.freshness_level, data.freshness_score * 100)
            
            fig.add_trace(
                go.Indicator(
                    mode="gauge+number+delta",
                    value=score,
                    title=dict(
                        text=f"{freshness_display}<br><span style='font-size:14px;color:gray;'>{title}</span>",
                        font=dict(size=16),
                    ),
                    gauge=dict(
                        axis=dict(
                            range=[0, 100],
                            tickwidth=1,
                            tickcolor="darkgray",
                            tickvals=[0, 25, 50, 75, 100],
                            ticktext=["Rotten", "Stale", "Partially Fresh", "Fresh", "Excellent"],
                        ),
                        bar=dict(color=color),
                        bgcolor="white",
                        borderwidth=2,
                        bordercolor="gray",
                        steps=[
                            dict(range=[0, 20], color="rgba(158, 158, 158, 0.3)"),
                            dict(range=[20, 40], color="rgba(239, 83, 80, 0.3)"),
                            dict(range=[40, 60], color="rgba(255, 167, 38, 0.3)"),
                            dict(range=[60, 80], color="rgba(67, 160, 71, 0.3)"),
                            dict(range=[80, 100], color="rgba(46, 125, 50, 0.3)"),
                        ],
                    ),
                )
            )
            
            fig.update_layout(
                title=dict(text=title, font=dict(size=18)),
                height=height,
                **self._theme.LAYOUT,
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
        except Exception as e:
            st.error(f"Failed to render freshness meter: {str(e)}")
    
    def render_prediction_summary(
        self,
        data: ChartData,
        title: str = "Prediction Summary",
        height: int = 500,
    ) -> None:
        """
        Render a comprehensive prediction summary dashboard.
        
        Args:
            data: Chart data
            title: Chart title
            height: Chart height in pixels
        """
        try:
            # Create subplot grid
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=(
                    "Quality Score",
                    "Freshness Score",
                    "Shelf Life",
                    "Confidence Breakdown"
                ),
                specs=[
                    [{"type": "indicator"}, {"type": "indicator"}],
                    [{"type": "indicator"}, {"type": "pie"}],
                ],
                vertical_spacing=0.15,
                horizontal_spacing=0.15,
            )
            
            # Quality Score (gauge)
            quality_color = self._get_grade_color(data.quality_grade)
            fig.add_trace(
                go.Indicator(
                    mode="gauge+number",
                    value=data.quality_score * 100,
                    title=dict(text=f"{data.quality_grade.title()}", font=dict(size=14)),
                    gauge=dict(
                        axis=dict(range=[0, 100], tickwidth=1),
                        bar=dict(color=quality_color),
                        steps=[
                            dict(range=[0, 30], color="rgba(244, 67, 54, 0.2)"),
                            dict(range=[30, 50], color="rgba(255, 193, 7, 0.2)"),
                            dict(range=[50, 70], color="rgba(255, 193, 7, 0.2)"),
                            dict(range=[70, 85], color="rgba(139, 195, 74, 0.2)"),
                            dict(range=[85, 100], color="rgba(76, 175, 80, 0.2)"),
                        ],
                    ),
                ),
                row=1, col=1,
            )
            
            # Freshness Score (gauge)
            freshness_color = self._get_freshness_color(data.freshness_level)
            freshness_display = data.freshness_level.replace("_", " ").title()
            score_mapping = {
                "excellent": 90,
                "fresh": 75,
                "partially_fresh": 55,
                "stale": 35,
                "rotten": 15,
                "unknown": 50,
            }
            freshness_score = score_mapping.get(data.freshness_level, data.freshness_score * 100)
            
            fig.add_trace(
                go.Indicator(
                    mode="gauge+number",
                    value=freshness_score,
                    title=dict(text=f"{freshness_display}", font=dict(size=14)),
                    gauge=dict(
                        axis=dict(range=[0, 100], tickwidth=1),
                        bar=dict(color=freshness_color),
                        steps=[
                            dict(range=[0, 20], color="rgba(158, 158, 158, 0.2)"),
                            dict(range=[20, 40], color="rgba(239, 83, 80, 0.2)"),
                            dict(range=[40, 60], color="rgba(255, 167, 38, 0.2)"),
                            dict(range=[60, 80], color="rgba(67, 160, 71, 0.2)"),
                            dict(range=[80, 100], color="rgba(46, 125, 50, 0.2)"),
                        ],
                    ),
                ),
                row=1, col=2,
            )
            
            # Shelf Life (indicator)
            fig.add_trace(
                go.Indicator(
                    mode="number+gauge",
                    value=data.shelf_life_days,
                    title=dict(text="Days", font=dict(size=14)),
                    gauge=dict(
                        axis=dict(
                            range=[0, max(10, data.shelf_life_days * 1.2)],
                            tickvals=[],
                        ),
                        bar=dict(color=self._theme.COLORS["primary"]),
                        steps=[
                            dict(
                                range=[0, data.shelf_life_days * 0.3],
                                color="rgba(244, 67, 54, 0.2)",
                            ),
                            dict(
                                range=[data.shelf_life_days * 0.3, data.shelf_life_days * 0.7],
                                color="rgba(255, 193, 7, 0.2)",
                            ),
                            dict(
                                range=[data.shelf_life_days * 0.7, data.shelf_life_days * 1.0],
                                color="rgba(76, 175, 80, 0.2)",
                            ),
                        ],
                    ),
                ),
                row=2, col=1,
            )
            
            # Confidence Breakdown (pie chart)
            confidence_data = {
                "Detection": data.metrics.get("detection_confidence", data.confidence * 0.9),
                "Quality": data.metrics.get("quality_confidence", data.confidence * 0.85),
                "Shelf Life": data.metrics.get("shelf_life_confidence", data.confidence * 0.8),
                "Recommendations": data.metrics.get("recommendation_confidence", data.confidence * 0.75),
            }
            
            fig.add_trace(
                go.Pie(
                    labels=list(confidence_data.keys()),
                    values=[v * 100 for v in confidence_data.values()],
                    hole=0.4,
                    marker=dict(
                        colors=[
                            self._theme.COLORS["primary"],
                            self._theme.COLORS["secondary"],
                            self._theme.COLORS["info"],
                            self._theme.COLORS["purple"],
                        ]
                    ),
                    textinfo="label+percent",
                    textposition="inside",
                    hoverinfo="label+value",
                ),
                row=2, col=2,
            )
            
            # Update layout
            fig.update_layout(
                title=dict(text=title, font=dict(size=20)),
                height=height,
                showlegend=False,
                **self._theme.LAYOUT,
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
        except Exception as e:
            st.error(f"Failed to render prediction summary: {str(e)}")
    
    def render_metrics_radar(
        self,
        data: ChartData,
        title: str = "Metrics Radar",
        height: int = 400,
    ) -> None:
        """
        Render a radar chart of multiple metrics.
        
        Args:
            data: Chart data
            title: Chart title
            height: Chart height in pixels
        """
        try:
            # Prepare metrics
            metrics = {
                "Quality": data.quality_score,
                "Freshness": data.freshness_score,
                "Confidence": data.confidence,
                "Shelf Life": min(1.0, data.shelf_life_days / 30),  # Normalize to 30 days
            }
            
            # Add additional metrics
            for key, value in data.metrics.items():
                if isinstance(value, (int, float)) and 0 <= value <= 1:
                    metrics[key.replace("_", " ").title()] = value
            
            # Create radar chart
            fig = go.Figure()
            
            fig.add_trace(go.Scatterpolar(
                r=list(metrics.values()),
                theta=list(metrics.keys()),
                fill='toself',
                name=data.fruit_name or "Fruit",
                line_color=self._theme.COLORS["primary"],
                fillcolor=f"rgba(46, 125, 50, 0.3)",
                hovertemplate="%{theta}<br>Score: %{r:.1%}<extra></extra>",
            ))
            
            fig.update_layout(
                title=dict(text=title, font=dict(size=18)),
                polar=dict(
                    radialaxis=dict(
                        visible=True,
                        range=[0, 1],
                        tickformat=".0%",
                    ),
                    angularaxis=dict(
                        tickfont=dict(size=12),
                    ),
                ),
                height=height,
                showlegend=True,
                **self._theme.LAYOUT,
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
        except Exception as e:
            st.error(f"Failed to render metrics radar: {str(e)}")
    
    def render_defect_distribution(
        self,
        data: ChartData,
        title: str = "Defect Distribution",
        height: int = 350,
    ) -> None:
        """
        Render a defect distribution chart.
        
        Args:
            data: Chart data
            title: Chart title
            height: Chart height in pixels
        """
        try:
            if not data.defects:
                st.info("No defects detected")
                return
            
            # Count defect types
            defect_counts = {}
            defect_severities = {}
            
            for defect in data.defects:
                defect_type = defect.get("type", "Unknown").title()
                severity = defect.get("severity", 0.5)
                
                defect_counts[defect_type] = defect_counts.get(defect_type, 0) + 1
                if defect_type in defect_severities:
                    defect_severities[defect_type].append(severity)
                else:
                    defect_severities[defect_type] = [severity]
            
            # Create figure with subplots
            fig = make_subplots(
                rows=1, cols=2,
                subplot_titles=("Count", "Average Severity"),
                specs=[[{"type": "bar"}, {"type": "bar"}]],
            )
            
            # Count bar chart
            fig.add_trace(
                go.Bar(
                    x=list(defect_counts.keys()),
                    y=list(defect_counts.values()),
                    name="Count",
                    marker_color=self._theme.COLORS["danger"],
                    text=list(defect_counts.values()),
                    textposition="outside",
                    hovertemplate="%{x}<br>Count: %{y}<extra></extra>",
                ),
                row=1, col=1,
            )
            
            # Severity bar chart
            avg_severities = {
                k: sum(v) / len(v) for k, v in defect_severities.items()
            }
            
            fig.add_trace(
                go.Bar(
                    x=list(avg_severities.keys()),
                    y=list(avg_severities.values()),
                    name="Avg Severity",
                    marker_color=self._theme.COLORS["warning"],
                    text=[f"{v:.1%}" for v in avg_severities.values()],
                    textposition="outside",
                    hovertemplate="%{x}<br>Avg Severity: %{y:.1%}<extra></extra>",
                ),
                row=1, col=2,
            )
            
            fig.update_yaxes(
                title_text="Count",
                row=1, col=1,
            )
            fig.update_yaxes(
                title_text="Severity",
                range=[0, 1],
                tickformat=".0%",
                row=1, col=2,
            )
            
            fig.update_xaxes(
                tickangle=45,
                row=1, col=1,
            )
            fig.update_xaxes(
                tickangle=45,
                row=1, col=2,
            )
            
            fig.update_layout(
                title=dict(text=title, font=dict(size=18)),
                height=height,
                showlegend=False,
                **self._theme.LAYOUT,
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
        except Exception as e:
            st.error(f"Failed to render defect distribution: {str(e)}")
    
    def _get_color_by_value(self, value: float) -> str:
        """
        Get color based on value.
        
        Args:
            value: Score value (0-1)
            
        Returns:
            str: Color hex code
        """
        if value >= 0.7:
            return self._theme.COLORS["success"]
        elif value >= 0.4:
            return self._theme.COLORS["warning"]
        else:
            return self._theme.COLORS["danger"]
    
    def _get_grade_color(self, grade: str) -> str:
        """
        Get color for quality grade.
        
        Args:
            grade: Quality grade
            
        Returns:
            str: Color hex code
        """
        return self._theme.QUALITY_GRADES.get(grade.lower(), "#666666")
    
    def _get_freshness_color(self, level: str) -> str:
        """
        Get color for freshness level.
        
        Args:
            level: Freshness level
            
        Returns:
            str: Color hex code
        """
        return self._theme.FRESHNESS_LEVELS.get(level.lower(), "#666666")


# ============================================================
# Convenience Functions
# ============================================================

def render_confidence_chart(
    data: Union[ChartData, Dict[str, Any]],
    title: str = "Confidence Scores",
    height: int = 400,
) -> None:
    """
    Convenience function to render a confidence chart.
    
    Args:
        data: ChartData or analysis result dictionary
        title: Chart title
        height: Chart height in pixels
    """
    if isinstance(data, dict):
        data = ChartData.from_analysis_result(data)
    
    charts = Charts()
    charts.render_confidence_chart(data, title, height)


def render_shelf_life_chart(
    data: Union[ChartData, Dict[str, Any]],
    title: str = "Shelf Life Prediction",
    height: int = 400,
) -> None:
    """
    Convenience function to render a shelf life chart.
    
    Args:
        data: ChartData or analysis result dictionary
        title: Chart title
        height: Chart height in pixels
    """
    if isinstance(data, dict):
        data = ChartData.from_analysis_result(data)
    
    charts = Charts()
    charts.render_shelf_life_chart(data, title, height)


def render_quality_gauge(
    data: Union[ChartData, Dict[str, Any]],
    title: str = "Quality Score",
    height: int = 350,
) -> None:
    """
    Convenience function to render a quality gauge.
    
    Args:
        data: ChartData or analysis result dictionary
        title: Chart title
        height: Chart height in pixels
    """
    if isinstance(data, dict):
        data = ChartData.from_analysis_result(data)
    
    charts = Charts()
    charts.render_quality_gauge(data, title, height)


def render_freshness_meter(
    data: Union[ChartData, Dict[str, Any]],
    title: str = "Freshness Level",
    height: int = 350,
) -> None:
    """
    Convenience function to render a freshness meter.
    
    Args:
        data: ChartData or analysis result dictionary
        title: Chart title
        height: Chart height in pixels
    """
    if isinstance(data, dict):
        data = ChartData.from_analysis_result(data)
    
    charts = Charts()
    charts.render_freshness_meter(data, title, height)


def render_prediction_summary(
    data: Union[ChartData, Dict[str, Any]],
    title: str = "Prediction Summary",
    height: int = 500,
) -> None:
    """
    Convenience function to render a prediction summary.
    
    Args:
        data: ChartData or analysis result dictionary
        title: Chart title
        height: Chart height in pixels
    """
    if isinstance(data, dict):
        data = ChartData.from_analysis_result(data)
    
    charts = Charts()
    charts.render_prediction_summary(data, title, height)


def render_metrics_radar(
    data: Union[ChartData, Dict[str, Any]],
    title: str = "Metrics Radar",
    height: int = 400,
) -> None:
    """
    Convenience function to render a metrics radar chart.
    
    Args:
        data: ChartData or analysis result dictionary
        title: Chart title
        height: Chart height in pixels
    """
    if isinstance(data, dict):
        data = ChartData.from_analysis_result(data)
    
    charts = Charts()
    charts.render_metrics_radar(data, title, height)


def render_defect_distribution(
    data: Union[ChartData, Dict[str, Any]],
    title: str = "Defect Distribution",
    height: int = 350,
) -> None:
    """
    Convenience function to render a defect distribution chart.
    
    Args:
        data: ChartData or analysis result dictionary
        title: Chart title
        height: Chart height in pixels
    """
    if isinstance(data, dict):
        data = ChartData.from_analysis_result(data)
    
    charts = Charts()
    charts.render_defect_distribution(data, title, height)


def create_chart_data_from_result(result: Dict[str, Any]) -> ChartData:
    """
    Create ChartData from API result.
    
    Args:
        result: API result dictionary
        
    Returns:
        ChartData: Populated chart data
    """
    return ChartData.from_analysis_result(result)


# ============================================================
# Component Registration
# ============================================================

__all__ = [
    # Main class
    "Charts",
    "ChartData",
    "ChartType",
    "ChartTheme",
    
    # Chart renderers
    "render_confidence_chart",
    "render_shelf_life_chart",
    "render_quality_gauge",
    "render_freshness_meter",
    "render_prediction_summary",
    "render_metrics_radar",
    "render_defect_distribution",
    
    # Utility
    "create_chart_data_from_result",
]



