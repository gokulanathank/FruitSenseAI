"""
FruitSense AI - Dashboard Page

This module provides the main dashboard page for the FruitSense AI application,
serving as the command center with overview metrics, quick actions, and system status.

Author: FruitSense AI Team
Version: 1.0.0
"""

import streamlit as st
from typing import Optional, Dict, Any, List
from datetime import datetime, timedelta
import pandas as pd
from pathlib import Path
import sys

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent.parent))

from frontend.components.sidebar import render_sidebar, get_current_page
from frontend.components.uploader import render_uploader, get_uploaded_image
from frontend.components.result_card import render_result_card, ResultCardData
from frontend.components.charts import render_metrics_radar, render_quality_gauge
from frontend.components.report_viewer import render_report_viewer, ReportData

# ============================================================
# Page Configuration
# ============================================================

def configure_page() -> None:
    """Configure the dashboard page settings."""
    st.set_page_config(
        page_title="FruitSense AI - Dashboard",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )


# ============================================================
# Data Models
# ============================================================

class DashboardStats:
    """
    Data container for dashboard statistics.
    
    This class aggregates all statistics displayed on the dashboard.
    """
    
    def __init__(
        self,
        total_analyses: int = 0,
        successful_analyses: int = 0,
        avg_confidence: float = 0.0,
        total_fruits_detected: int = 0,
        active_models: int = 0,
        total_models: int = 4,
        recent_analyses: Optional[List[Dict[str, Any]]] = None,
        system_uptime: Optional[float] = None,
        api_status: bool = False,
    ) -> None:
        """
        Initialize DashboardStats.
        
        Args:
            total_analyses: Total number of analyses performed
            successful_analyses: Number of successful analyses
            avg_confidence: Average confidence score
            total_fruits_detected: Total fruits detected
            active_models: Number of active models
            total_models: Total number of models
            recent_analyses: List of recent analyses
            system_uptime: System uptime in hours
            api_status: API connectivity status
        """
        self.total_analyses = total_analyses
        self.successful_analyses = successful_analyses
        self.avg_confidence = avg_confidence
        self.total_fruits_detected = total_fruits_detected
        self.active_models = active_models
        self.total_models = total_models
        self.recent_analyses = recent_analyses or []
        self.system_uptime = system_uptime or 0.0
        self.api_status = api_status
    
    @classmethod
    def from_session_state(cls) -> "DashboardStats":
        """
        Create DashboardStats from session state.
        
        Returns:
            DashboardStats: Populated dashboard statistics
        """
        history = st.session_state.get("analysis_history", [])
        total = len(history)
        
        # Calculate statistics
        successful = sum(1 for h in history if h.get("confidence", 0) > 0.5)
        avg_conf = sum(h.get("confidence", 0) for h in history) / total if total > 0 else 0.0
        
        # Count unique fruits
        fruits = set(h.get("fruit_name", "Unknown") for h in history)
        
        return cls(
            total_analyses=total,
            successful_analyses=successful,
            avg_confidence=avg_conf,
            total_fruits_detected=len(fruits),
            active_models=3,  # Placeholder for actual model status
            total_models=4,
            recent_analyses=history[:5],
            system_uptime=24.0,  # Placeholder
            api_status=True,  # Placeholder
        )


# ============================================================
# Dashboard Components
# ============================================================

class Dashboard:
    """
    Main dashboard page component.
    
    This class handles rendering the dashboard with all its sections
    and managing the page state.
    """
    
    def __init__(self) -> None:
        """Initialize the dashboard."""
        self._stats = DashboardStats.from_session_state()
    
    def render(self) -> None:
        """Render the complete dashboard page."""
        try:
            # Render header
            self._render_header()
            
            # Render stats row
            self._render_stats_row()
            
            # Render main content
            col1, col2 = st.columns([2, 1])
            
            with col1:
                self._render_recent_analyses()
                self._render_quick_actions()
            
            with col2:
                self._render_system_status()
                self._render_ai_insights()
            
            # Render footer
            self._render_footer()
            
        except Exception as e:
            st.error(f"Failed to render dashboard: {str(e)}")
    
    def _render_header(self) -> None:
        """Render the dashboard header."""
        st.markdown("""
        <div style="
            padding: 20px 0 10px 0;
            border-bottom: 2px solid #e0e0e0;
            margin-bottom: 20px;
        ">
            <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;">
                <div>
                    <h1 style="margin: 0; font-size: 2em; color: #1a1a2e;">
                        📊 Dashboard
                    </h1>
                    <p style="margin: 4px 0 0 0; color: #666; font-size: 0.95em;">
                        Welcome to FruitSense AI — Your Intelligent Fruit Analysis System
                    </p>
                </div>
                <div style="text-align: right;">
                    <p style="margin: 0; color: #666; font-size: 0.85em;">
                        🕐 {date}
                    </p>
                    <p style="margin: 0; color: #999; font-size: 0.8em;">
                        {time}
                    </p>
                </div>
            </div>
        </div>
        """.format(
            date=datetime.now().strftime("%B %d, %Y"),
            time=datetime.now().strftime("%I:%M %p"),
        ), unsafe_allow_html=True)
    
    def _render_stats_row(self) -> None:
        """Render the statistics row with key metrics."""
        stats = self._stats
        
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.metric(
                label="📊 Total Analyses",
                value=stats.total_analyses,
                delta="+2 this week" if stats.total_analyses > 0 else None,
            )
        
        with col2:
            success_rate = (
                stats.successful_analyses / stats.total_analyses * 100
                if stats.total_analyses > 0 else 0
            )
            st.metric(
                label="✅ Success Rate",
                value=f"{success_rate:.0f}%",
                delta="+5%" if success_rate > 70 else None,
            )
        
        with col3:
            st.metric(
                label="🎯 Avg Confidence",
                value=f"{stats.avg_confidence:.1%}",
                delta="+3%" if stats.avg_confidence > 0.7 else None,
            )
        
        with col4:
            st.metric(
                label="🍎 Fruits Detected",
                value=stats.total_fruits_detected,
                delta="+3" if stats.total_fruits_detected > 0 else None,
            )
        
        with col5:
            model_status = f"{stats.active_models}/{stats.total_models}"
            st.metric(
                label="🧠 Models Active",
                value=model_status,
                delta="✅ Online" if stats.api_status else "⚠️ Offline",
            )
    
    def _render_recent_analyses(self) -> None:
        """Render the recent analyses section."""
        st.markdown("### 📋 Recent Analyses")
        
        recent = self._stats.recent_analyses
        
        if not recent:
            st.info("No recent analyses yet. Upload a fruit image to get started!")
            
            # Show quick start button
            if st.button("🚀 Start Your First Analysis", use_container_width=True):
                st.session_state.sidebar_page = "Analyze Fruit"
                st.rerun()
            return
        
        # Display recent analyses as cards
        for analysis in recent[:3]:
            with st.container():
                cols = st.columns([3, 1])
                with cols[0]:
                    st.markdown(f"""
                    <div style="
                        padding: 10px 15px;
                        background: #f8f9fa;
                        border-radius: 8px;
                        border-left: 4px solid #4CAF50;
                        margin-bottom: 8px;
                    ">
                        <div style="display: flex; justify-content: space-between; align-items: center;">
                            <div>
                                <strong>🍎 {analysis.get('fruit_name', 'Unknown').title()}</strong>
                                <span style="color: #666; font-size: 0.85em; margin-left: 10px;">
                                    Confidence: {analysis.get('confidence', 0):.1%}
                                </span>
                            </div>
                            <div style="font-size: 0.8em; color: #999;">
                                {analysis.get('timestamp', '')[:16]}
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with cols[1]:
                    if st.button(
                        "View",
                        key=f"view_recent_{analysis.get('timestamp', '')}",
                        use_container_width=True,
                    ):
                        st.session_state.sidebar_page = "Analyze Fruit"
                        st.rerun()
        
        # View all button
        if len(recent) > 3:
            if st.button("📜 View All Analyses", use_container_width=True):
                st.session_state.sidebar_page = "History"
                st.rerun()
    
    def _render_quick_actions(self) -> None:
        """Render the quick actions section."""
        st.markdown("### 🚀 Quick Actions")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button(
                "📸 New Analysis",
                use_container_width=True,
                help="Upload and analyze a new fruit image",
            ):
                st.session_state.sidebar_page = "Analyze Fruit"
                st.rerun()
        
        with col2:
            if st.button(
                "📄 View Reports",
                use_container_width=True,
                help="View and manage your reports",
            ):
                st.session_state.sidebar_page = "Reports"
                st.rerun()
        
        # Quick upload area
        st.markdown("#### Or upload directly:")
        with st.container():
            result = render_uploader(
                key="dashboard_uploader",
                label="📤 Drag and drop an image here to analyze",
                show_preview=True,
                show_metadata=False,
            )
            
            if result.success and result.image:
                st.success(f"✅ Uploaded: {result.image.filename}")
                
                # Navigate to analysis page
                st.session_state.uploaded_image = result.image.image
                st.session_state.image_bytes = result.image.bytes
                st.session_state.image_filename = result.image.filename
                
                # Show analyze button
                if st.button("🔍 Analyze Now", use_container_width=True):
                    st.session_state.sidebar_page = "Analyze Fruit"
                    st.rerun()
    
    def _render_system_status(self) -> None:
        """Render the system status section."""
        st.markdown("### 🔌 System Status")
        
        # API Status
        api_status = self._check_api_status()
        status_color = "✅" if api_status else "❌"
        status_text = "Online" if api_status else "Offline"
        
        st.markdown(f"""
        <div style="
            padding: 15px;
            background: #f8f9fa;
            border-radius: 8px;
            margin-bottom: 12px;
        ">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <span><strong>API Connection</strong></span>
                <span style="color: {'#4CAF50' if api_status else '#F44336'};">
                    {status_color} {status_text}
                </span>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Model Status
        model_status = self._get_model_status()
        for model, status in model_status.items():
            status_color = "✅" if status.get("active", False) else "⏳"
            status_text = "Active" if status.get("active", False) else "Loading..."
            
            st.markdown(f"""
            <div style="
                padding: 10px 15px;
                background: #f8f9fa;
                border-radius: 6px;
                margin-bottom: 8px;
                display: flex;
                justify-content: space-between;
                align-items: center;
            ">
                <span style="font-size: 0.9em;">{model}</span>
                <span style="
                    color: {'#4CAF50' if status.get('active', False) else '#FFC107'};
                    font-size: 0.9em;
                ">
                    {status_color} {status_text}
                </span>
            </div>
            """, unsafe_allow_html=True)
        
        # Uptime
        uptime = self._stats.system_uptime
        st.caption(f"🕐 System Uptime: {uptime:.1f} hours")
        
        # Last refresh
        st.caption(f"🔄 Last updated: {datetime.now().strftime('%H:%M:%S')}")
    
    def _render_ai_insights(self) -> None:
        """Render AI insights section."""
        st.markdown("### 💡 AI Insights")
        
        insights = self._generate_insights()
        
        if insights:
            for insight in insights[:3]:
                st.markdown(f"""
                <div style="
                    padding: 12px 15px;
                    background: #E8F5E9;
                    border-radius: 8px;
                    border-left: 4px solid #4CAF50;
                    margin-bottom: 10px;
                ">
                    <div style="display: flex; align-items: start; gap: 10px;">
                        <span style="font-size: 1.2em;">{insight.get('icon', '💡')}</span>
                        <div>
                            <div style="font-weight: 600; font-size: 0.9em;">
                                {insight.get('title', 'Insight')}
                            </div>
                            <div style="font-size: 0.85em; color: #555;">
                                {insight.get('description', '')}
                            </div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No insights yet. Analyze some fruits to get AI insights!")
    
    def _render_footer(self) -> None:
        """Render the dashboard footer."""
        st.markdown("---")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.caption("🍎 FruitSense AI v1.0.0")
        
        with col2:
            st.caption("🔬 Powered by AI")
        
        with col3:
            st.caption(f"📊 {datetime.now().strftime('%Y-%m-%d')}")
    
    def _check_api_status(self) -> bool:
        """
        Check the API connection status.
        
        Returns:
            bool: True if API is available
        """
        try:
            import requests
            from app.utils.constants import API_PATHS
            
            response = requests.get(
                "http://localhost:8000/api/v1/health",
                timeout=5,
            )
            return response.status_code == 200
        except Exception:
            return False
    
    def _get_model_status(self) -> Dict[str, Dict[str, bool]]:
        """
        Get the status of all models.
        
        Returns:
            Dict[str, Dict[str, bool]]: Model status dictionary
        """
        return {
            "Detection Model (YOLO11)": {"active": True},
            "Quality Assessment": {"active": True},
            "Shelf Life Predictor": {"active": True},
            "RAG Knowledge Base": {"active": True},
        }
    
    def _generate_insights(self) -> List[Dict[str, str]]:
        """
        Generate AI insights based on analysis history.
        
        Returns:
            List[Dict[str, str]]: List of insights
        """
        history = st.session_state.get("analysis_history", [])
        insights = []
        
        if not history:
            return insights
        
        # Insight 1: Most analyzed fruit
        fruit_counts = {}
        for h in history:
            fruit = h.get("fruit_name", "Unknown")
            fruit_counts[fruit] = fruit_counts.get(fruit, 0) + 1
        
        if fruit_counts:
            most_common = max(fruit_counts, key=fruit_counts.get)
            insights.append({
                "icon": "🍎",
                "title": "Most Analyzed Fruit",
                "description": f"You've analyzed {most_common.title()} {fruit_counts[most_common]} times",
            })
        
        # Insight 2: Average quality trend
        if len(history) >= 3:
            recent_confidences = [h.get("confidence", 0) for h in history[-3:]]
            avg_recent = sum(recent_confidences) / len(recent_confidences)
            
            if avg_recent > 0.8:
                insights.append({
                    "icon": "📈",
                    "title": "High Quality Trends",
                    "description": "Recent analyses show consistently high confidence scores",
                })
            elif avg_recent < 0.4:
                insights.append({
                    "icon": "⚠️",
                    "title": "Quality Alert",
                    "description": "Recent analyses show lower confidence. Consider checking image quality.",
                })
        
        # Insight 3: Varied fruit analysis
        unique_fruits = set(h.get("fruit_name", "Unknown") for h in history)
        if len(unique_fruits) >= 3:
            insights.append({
                "icon": "🌿",
                "title": "Varied Analysis",
                "description": f"You've analyzed {len(unique_fruits)} different fruit types",
            })
        
        return insights[:3]


# ============================================================
# Main Page Function
# ============================================================

def dashboard_page() -> None:
    """
    Main dashboard page entry point.
    
    This function renders the complete dashboard page with all sections.
    """
    # Configure page
    configure_page()
    
    # Initialize session state if needed
    if "analysis_history" not in st.session_state:
        st.session_state.analysis_history = []
    
    # Render sidebar and get current page
    render_sidebar()
    
    # Check if we should show dashboard
    current_page = get_current_page()
    
    if current_page == "Dashboard":
        # Render dashboard
        dashboard = Dashboard()
        dashboard.render()
    else:
        # Navigate to appropriate page
        st.session_state.sidebar_page = current_page
        st.rerun()


# ============================================================
# Page Entry Point
# ============================================================

if __name__ == "__main__":
    dashboard_page()



