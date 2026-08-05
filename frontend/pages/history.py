"""
FruitSense AI - History Page

This module provides the history page for viewing and managing past fruit analyses,
with search, filtering, pagination, and export capabilities.

Author: FruitSense AI Team
Version: 1.0.0
"""

import streamlit as st
from typing import Optional, Dict, Any, List, Tuple
from datetime import datetime, timedelta
import pandas as pd
import json
from pathlib import Path
import sys

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent.parent))

from frontend.components.sidebar import render_sidebar, get_current_page
from frontend.components.result_card import render_result_card, ResultCardData
from frontend.components.report_viewer import render_report_viewer, ReportData
from frontend.components.charts import (
    render_confidence_chart,
    render_quality_gauge,
    render_metrics_radar,
    ChartData,
)

# ============================================================
# Page Configuration
# ============================================================

def configure_page() -> None:
    """Configure the history page settings."""
    st.set_page_config(
        page_title="FruitSense AI - History",
        page_icon="📜",
        layout="wide",
        initial_sidebar_state="expanded",
    )


# ============================================================
# Data Models
# ============================================================

class HistoryEntry:
    """
    Data container for a single history entry.
    
    This class represents a single analysis record in the history.
    """
    
    def __init__(
        self,
        timestamp: str,
        fruit_name: str,
        confidence: float,
        quality_grade: str = "unknown",
        freshness_level: str = "unknown",
        quality_score: float = 0.0,
        shelf_life_days: float = 0.0,
        filename: str = "",
        report_id: Optional[str] = None,
        analysis_data: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Initialize HistoryEntry.
        
        Args:
            timestamp: Analysis timestamp
            fruit_name: Name of the fruit
            confidence: Overall confidence score
            quality_grade: Quality grade
            freshness_level: Freshness level
            quality_score: Quality score
            shelf_life_days: Estimated shelf life
            filename: Original filename
            report_id: Associated report ID
            analysis_data: Full analysis data
        """
        self.timestamp = timestamp
        self.fruit_name = fruit_name
        self.confidence = confidence
        self.quality_grade = quality_grade
        self.freshness_level = freshness_level
        self.quality_score = quality_score
        self.shelf_life_days = shelf_life_days
        self.filename = filename
        self.report_id = report_id
        self.analysis_data = analysis_data or {}
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HistoryEntry":
        """
        Create HistoryEntry from dictionary.
        
        Args:
            data: Dictionary containing history entry data
            
        Returns:
            HistoryEntry: Populated history entry
        """
        return cls(
            timestamp=data.get("timestamp", datetime.now().isoformat()),
            fruit_name=data.get("fruit_name", "Unknown"),
            confidence=data.get("confidence", 0.0),
            quality_grade=data.get("quality_grade", "unknown"),
            freshness_level=data.get("freshness_level", "unknown"),
            quality_score=data.get("quality_score", 0.0),
            shelf_life_days=data.get("shelf_life_days", 0.0),
            filename=data.get("filename", ""),
            report_id=data.get("report_id"),
            analysis_data=data.get("analysis_data", {}),
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert to dictionary.
        
        Returns:
            Dict[str, Any]: Dictionary representation
        """
        return {
            "timestamp": self.timestamp,
            "fruit_name": self.fruit_name,
            "confidence": self.confidence,
            "quality_grade": self.quality_grade,
            "freshness_level": self.freshness_level,
            "quality_score": self.quality_score,
            "shelf_life_days": self.shelf_life_days,
            "filename": self.filename,
            "report_id": self.report_id,
            "analysis_data": self.analysis_data,
        }
    
    def get_date(self) -> datetime:
        """
        Get the datetime of the entry.
        
        Returns:
            datetime: Entry timestamp
        """
        try:
            return datetime.fromisoformat(self.timestamp)
        except (ValueError, TypeError):
            return datetime.now()
    
    def get_display_date(self) -> str:
        """
        Get formatted display date.
        
        Returns:
            str: Formatted date string
        """
        dt = self.get_date()
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    
    def get_short_date(self) -> str:
        """
        Get short formatted date.
        
        Returns:
            str: Short date string
        """
        dt = self.get_date()
        return dt.strftime("%b %d, %Y")
    
    def get_grade_color(self) -> str:
        """Get color for quality grade."""
        colors = {
            "excellent": "#4CAF50",
            "good": "#8BC34A",
            "fair": "#FFC107",
            "poor": "#FF5722",
            "rotten": "#9E9E9E",
            "unknown": "#666666",
        }
        return colors.get(self.quality_grade.lower(), "#666666")
    
    def get_grade_icon(self) -> str:
        """Get icon for quality grade."""
        icons = {
            "excellent": "🌟",
            "good": "👍",
            "fair": "👌",
            "poor": "⚠️",
            "rotten": "💀",
            "unknown": "❓",
        }
        return icons.get(self.quality_grade.lower(), "❓")


class HistoryManager:
    """
    Manager for history operations.
    
    This class handles loading, filtering, and managing history entries.
    """
    
    def __init__(self) -> None:
        """Initialize the history manager."""
        self._history = self._load_history()
    
    def _load_history(self) -> List[HistoryEntry]:
        """
        Load history from session state.
        
        Returns:
            List[HistoryEntry]: List of history entries
        """
        history_data = st.session_state.get("analysis_history", [])
        return [HistoryEntry.from_dict(entry) for entry in history_data]
    
    def get_all(self) -> List[HistoryEntry]:
        """
        Get all history entries.
        
        Returns:
            List[HistoryEntry]: All history entries
        """
        return self._history
    
    def filter_by_fruit(
        self,
        entries: List[HistoryEntry],
        fruit_name: Optional[str],
    ) -> List[HistoryEntry]:
        """
        Filter entries by fruit name.
        
        Args:
            entries: List of entries
            fruit_name: Fruit name to filter by
            
        Returns:
            List[HistoryEntry]: Filtered entries
        """
        if not fruit_name:
            return entries
        
        return [e for e in entries if fruit_name.lower() in e.fruit_name.lower()]
    
    def filter_by_date(
        self,
        entries: List[HistoryEntry],
        start_date: Optional[datetime],
        end_date: Optional[datetime],
    ) -> List[HistoryEntry]:
        """
        Filter entries by date range.
        
        Args:
            entries: List of entries
            start_date: Start date
            end_date: End date
            
        Returns:
            List[HistoryEntry]: Filtered entries
        """
        if not start_date and not end_date:
            return entries
        
        filtered = entries
        if start_date:
            filtered = [e for e in filtered if e.get_date() >= start_date]
        if end_date:
            filtered = [e for e in filtered if e.get_date() <= end_date]
        
        return filtered
    
    def filter_by_confidence(
        self,
        entries: List[HistoryEntry],
        min_confidence: Optional[float],
        max_confidence: Optional[float],
    ) -> List[HistoryEntry]:
        """
        Filter entries by confidence range.
        
        Args:
            entries: List of entries
            min_confidence: Minimum confidence
            max_confidence: Maximum confidence
            
        Returns:
            List[HistoryEntry]: Filtered entries
        """
        if min_confidence is None and max_confidence is None:
            return entries
        
        filtered = entries
        if min_confidence is not None:
            filtered = [e for e in filtered if e.confidence >= min_confidence]
        if max_confidence is not None:
            filtered = [e for e in filtered if e.confidence <= max_confidence]
        
        return filtered
    
    def filter_by_quality(
        self,
        entries: List[HistoryEntry],
        quality_grades: Optional[List[str]],
    ) -> List[HistoryEntry]:
        """
        Filter entries by quality grade.
        
        Args:
            entries: List of entries
            quality_grades: List of quality grades
            
        Returns:
            List[HistoryEntry]: Filtered entries
        """
        if not quality_grades:
            return entries
        
        return [e for e in entries if e.quality_grade.lower() in [g.lower() for g in quality_grades]]
    
    def search(
        self,
        entries: List[HistoryEntry],
        query: Optional[str],
    ) -> List[HistoryEntry]:
        """
        Search entries by query string.
        
        Args:
            entries: List of entries
            query: Search query
            
        Returns:
            List[HistoryEntry]: Matched entries
        """
        if not query:
            return entries
        
        query_lower = query.lower()
        results = []
        
        for entry in entries:
            # Search in fruit name
            if query_lower in entry.fruit_name.lower():
                results.append(entry)
                continue
            
            # Search in filename
            if query_lower in entry.filename.lower():
                results.append(entry)
                continue
            
            # Search in quality grade
            if query_lower in entry.quality_grade.lower():
                results.append(entry)
                continue
        
        return results
    
    def delete_entry(self, index: int) -> bool:
        """
        Delete a history entry by index.
        
        Args:
            index: Index of the entry to delete
            
        Returns:
            bool: True if deleted successfully
        """
        try:
            history = st.session_state.get("analysis_history", [])
            if 0 <= index < len(history):
                del history[index]
                st.session_state.analysis_history = history
                self._history = self._load_history()
                return True
        except Exception:
            pass
        return False
    
    def clear_all(self) -> bool:
        """
        Clear all history entries.
        
        Returns:
            bool: True if cleared successfully
        """
        try:
            st.session_state.analysis_history = []
            self._history = []
            return True
        except Exception:
            return False
    
    def get_unique_fruits(self) -> List[str]:
        """
        Get list of unique fruit names from history.
        
        Returns:
            List[str]: Unique fruit names
        """
        fruits = set(e.fruit_name.title() for e in self._history)
        return sorted(fruits)
    
    def get_available_years(self) -> List[int]:
        """
        Get available years from history.
        
        Returns:
            List[int]: Available years
        """
        years = set(e.get_date().year for e in self._history)
        return sorted(years, reverse=True)
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get history statistics.
        
        Returns:
            Dict[str, Any]: Statistics
        """
        total = len(self._history)
        
        if total == 0:
            return {
                "total": 0,
                "avg_confidence": 0.0,
                "total_fruits": 0,
                "most_common_fruit": None,
                "best_quality": None,
            }
        
        # Calculate statistics
        confidences = [e.confidence for e in self._history]
        avg_conf = sum(confidences) / total
        
        # Fruit counts
        fruit_counts = {}
        for e in self._history:
            fruit_counts[e.fruit_name] = fruit_counts.get(e.fruit_name, 0) + 1
        
        most_common = max(fruit_counts, key=fruit_counts.get)
        
        # Quality distribution
        quality_counts = {}
        for e in self._history:
            quality_counts[e.quality_grade] = quality_counts.get(e.quality_grade, 0) + 1
        
        return {
            "total": total,
            "avg_confidence": avg_conf,
            "total_fruits": len(fruit_counts),
            "most_common_fruit": most_common,
            "best_quality": max(quality_counts, key=quality_counts.get) if quality_counts else None,
        }


# ============================================================
# History Page Components
# ============================================================

class HistoryPage:
    """
    Main history page component.
    
    This class handles rendering the history page with all its sections
    and managing the page state.
    """
    
    def __init__(self) -> None:
        """Initialize the history page."""
        self._manager = HistoryManager()
        self._initialize_session_state()
    
    def _initialize_session_state(self) -> None:
        """Initialize session state for history page."""
        if "history_page" not in st.session_state:
            st.session_state.history_page = 0
        
        if "history_filters" not in st.session_state:
            st.session_state.history_filters = {
                "fruit": "",
                "start_date": None,
                "end_date": None,
                "min_confidence": None,
                "max_confidence": None,
                "quality_grades": [],
                "search_query": "",
            }
        
        if "history_view_mode" not in st.session_state:
            st.session_state.history_view_mode = "list"
    
    def render(self) -> None:
        """Render the complete history page."""
        try:
            # Render header
            self._render_header()
            
            # Render filters
            filtered_entries = self._render_filters()
            
            # Render stats summary
            self._render_stats_summary()
            
            # Render entries
            self._render_entries(filtered_entries)
            
        except Exception as e:
            st.error(f"Failed to render history page: {str(e)}")
    
    def _render_header(self) -> None:
        """Render the history page header."""
        stats = self._manager.get_stats()
        
        st.markdown("""
        <div style="
            padding: 20px 0 10px 0;
            border-bottom: 2px solid #e0e0e0;
            margin-bottom: 20px;
        ">
            <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;">
                <div>
                    <h1 style="margin: 0; font-size: 2em; color: #1a1a2e;">
                        📜 Analysis History
                    </h1>
                    <p style="margin: 4px 0 0 0; color: #666; font-size: 0.95em;">
                        View and manage your past fruit analyses
                    </p>
                </div>
                <div style="text-align: right;">
                    <span style="
                        background: #E8F5E9;
                        color: #2E7D32;
                        padding: 6px 14px;
                        border-radius: 20px;
                        font-weight: 600;
                        font-size: 0.9em;
                    ">
                        {total} Analyses
                    </span>
                </div>
            </div>
        </div>
        """.format(total=stats["total"]), unsafe_allow_html=True)
    
    def _render_filters(self) -> List[HistoryEntry]:
        """
        Render the filter section and return filtered entries.
        
        Returns:
            List[HistoryEntry]: Filtered entries
        """
        st.markdown("### 🔍 Filters")
        
        # Create filter row
        col1, col2, col3, col4 = st.columns([2, 2, 2, 1])
        
        with col1:
            # Search query
            search_query = st.text_input(
                "🔎 Search",
                value=st.session_state.history_filters["search_query"],
                placeholder="Search by fruit, file, or grade...",
                help="Search across fruit names, filenames, and quality grades",
                key="history_search",
            )
            st.session_state.history_filters["search_query"] = search_query
        
        with col2:
            # Fruit filter
            fruits = [""] + self._manager.get_unique_fruits()
            selected_fruit = st.selectbox(
                "🍎 Fruit",
                options=fruits,
                index=0,
                help="Filter by fruit name",
                key="history_fruit_filter",
            )
            st.session_state.history_filters["fruit"] = selected_fruit
        
        with col3:
            # Quality grade filter
            quality_options = ["excellent", "good", "fair", "poor", "rotten"]
            selected_grades = st.multiselect(
                "📊 Quality Grade",
                options=quality_options,
                default=st.session_state.history_filters["quality_grades"],
                help="Filter by quality grade",
                key="history_quality_filter",
            )
            st.session_state.history_filters["quality_grades"] = selected_grades
        
        with col4:
            # Clear filters button
            if st.button(
                "🗑️ Clear Filters",
                use_container_width=True,
                help="Reset all filters",
                key="history_clear_filters",
            ):
                st.session_state.history_filters = {
                    "fruit": "",
                    "start_date": None,
                    "end_date": None,
                    "min_confidence": None,
                    "max_confidence": None,
                    "quality_grades": [],
                    "search_query": "",
                }
                st.rerun()
        
        # Date filter row
        col1, col2, col3, col4 = st.columns([2, 2, 2, 1])
        
        with col1:
            start_date = st.date_input(
                "📅 From",
                value=st.session_state.history_filters["start_date"],
                help="Filter entries from this date",
                key="history_start_date",
            )
            st.session_state.history_filters["start_date"] = start_date
        
        with col2:
            end_date = st.date_input(
                "📅 To",
                value=st.session_state.history_filters["end_date"],
                help="Filter entries to this date",
                key="history_end_date",
            )
            st.session_state.history_filters["end_date"] = end_date
        
        with col3:
            # Confidence filter
            confidence_range = st.slider(
                "🎯 Confidence",
                min_value=0.0,
                max_value=1.0,
                value=(
                    st.session_state.history_filters.get("min_confidence", 0.0),
                    st.session_state.history_filters.get("max_confidence", 1.0),
                ),
                step=0.05,
                help="Filter by confidence score range",
                key="history_confidence_filter",
            )
            st.session_state.history_filters["min_confidence"] = confidence_range[0]
            st.session_state.history_filters["max_confidence"] = confidence_range[1]
        
        with col4:
            # View mode toggle
            view_mode = st.radio(
                "View Mode",
                options=["List", "Grid"],
                index=0 if st.session_state.history_view_mode == "list" else 1,
                horizontal=True,
                help="Switch between list and grid view",
                key="history_view_mode_radio",
            )
            st.session_state.history_view_mode = view_mode.lower()
        
        # Apply filters
        entries = self._manager.get_all()
        
        # Apply search
        entries = self._manager.search(entries, search_query)
        
        # Apply fruit filter
        entries = self._manager.filter_by_fruit(entries, selected_fruit)
        
        # Apply date filter
        entries = self._manager.filter_by_date(
            entries,
            start_date,
            end_date,
        )
        
        # Apply confidence filter
        entries = self._manager.filter_by_confidence(
            entries,
            confidence_range[0],
            confidence_range[1],
        )
        
        # Apply quality filter
        entries = self._manager.filter_by_quality(entries, selected_grades)
        
        return entries
    
    def _render_stats_summary(self) -> None:
        """Render statistics summary."""
        stats = self._manager.get_stats()
        
        if stats["total"] == 0:
            st.info("📭 No analyses in history yet. Upload and analyze some fruits!")
            return
        
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.metric("📊 Total", stats["total"])
        
        with col2:
            st.metric("🎯 Avg Confidence", f"{stats['avg_confidence']:.1%}")
        
        with col3:
            st.metric("🍎 Fruits", stats["total_fruits"])
        
        with col4:
            st.metric("🏆 Best Grade", stats["best_quality"].title() if stats["best_quality"] else "N/A")
        
        with col5:
            st.metric("📌 Most Common", stats["most_common_fruit"].title() if stats["most_common_fruit"] else "N/A")
    
    def _render_entries(self, entries: List[HistoryEntry]) -> None:
        """
        Render the history entries with pagination.
        
        Args:
            entries: List of entries to display
        """
        if not entries:
            st.info("No entries match the current filters")
            return
        
        # Pagination
        items_per_page = 5
        total_pages = (len(entries) + items_per_page - 1) // items_per_page
        
        if total_pages > 1:
            col1, col2, col3 = st.columns([1, 2, 1])
            with col1:
                if st.button("◀ Previous", key="history_prev"):
                    st.session_state.history_page = max(0, st.session_state.history_page - 1)
                    st.rerun()
            
            with col2:
                st.caption(f"Page {st.session_state.history_page + 1} of {total_pages}")
            
            with col3:
                if st.button("Next ▶", key="history_next"):
                    st.session_state.history_page = min(
                        total_pages - 1,
                        st.session_state.history_page + 1
                    )
                    st.rerun()
        
        # Get current page entries
        start_idx = st.session_state.history_page * items_per_page
        end_idx = min(start_idx + items_per_page, len(entries))
        page_entries = entries[start_idx:end_idx]
        
        # Render entries
        if st.session_state.history_view_mode == "list":
            self._render_list_view(page_entries)
        else:
            self._render_grid_view(page_entries)
    
    def _render_list_view(self, entries: List[HistoryEntry]) -> None:
        """
        Render entries in list view.
        
        Args:
            entries: List of entries to display
        """
        for idx, entry in enumerate(entries):
            with st.container():
                col1, col2, col3, col4, col5 = st.columns([3, 2, 2, 1.5, 1])
                
                with col1:
                    # Fruit name with icon and grade
                    grade_icon = entry.get_grade_icon()
                    grade_color = entry.get_grade_color()
                    st.markdown(f"""
                    <div>
                        <span style="font-size: 1.2em;">{grade_icon}</span>
                        <strong style="font-size: 1.1em;">{entry.fruit_name.title()}</strong>
                        <br>
                        <span style="font-size: 0.8em; color: #999;">
                            {entry.filename or 'No filename'}
                        </span>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    st.markdown(f"""
                    <div>
                        <div style="font-size: 1em;">
                            🎯 {entry.confidence:.1%}
                        </div>
                        <div style="font-size: 0.8em; color: #666;">
                            Score: {entry.quality_score:.1%}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col3:
                    st.markdown(f"""
                    <div>
                        <span style="
                            background: {grade_color};
                            color: white;
                            padding: 2px 10px;
                            border-radius: 12px;
                            font-size: 0.8em;
                            font-weight: 600;
                        ">
                            {entry.quality_grade.title()}
                        </span>
                        <br>
                        <span style="font-size: 0.8em; color: #666;">
                            ⏳ {entry.shelf_life_days:.1f} days
                        </span>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col4:
                    st.markdown(f"""
                    <div style="font-size: 0.85em; color: #666;">
                        {entry.get_short_date()}
                        <br>
                        <span style="font-size: 0.8em; color: #999;">
                            {entry.get_date().strftime('%H:%M')}
                        </span>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col5:
                    # Action buttons
                    if st.button(
                        "📄 View",
                        key=f"view_history_{idx}_{entry.timestamp}",
                        use_container_width=True,
                    ):
                        self._show_entry_detail(entry)
                    
                    if st.button(
                        "🗑️",
                        key=f"delete_history_{idx}_{entry.timestamp}",
                        help="Delete this entry",
                        use_container_width=True,
                    ):
                        if self._manager.delete_entry(start_idx + idx):
                            st.success("✅ Entry deleted")
                            st.rerun()
                        else:
                            st.error("❌ Failed to delete entry")
                
                st.divider()
    
    def _render_grid_view(self, entries: List[HistoryEntry]) -> None:
        """
        Render entries in grid view.
        
        Args:
            entries: List of entries to display
        """
        cols = st.columns(3)
        
        for idx, entry in enumerate(entries):
            with cols[idx % 3]:
                grade_color = entry.get_grade_color()
                grade_icon = entry.get_grade_icon()
                
                st.markdown(f"""
                <div style="
                    padding: 15px;
                    background: #f8f9fa;
                    border-radius: 10px;
                    border: 1px solid #e0e0e0;
                    border-top: 4px solid {grade_color};
                    margin-bottom: 12px;
                    height: 180px;
                    display: flex;
                    flex-direction: column;
                    justify-content: space-between;
                ">
                    <div>
                        <div style="display: flex; justify-content: space-between; align-items: center;">
                            <span style="font-size: 1.5em;">{grade_icon}</span>
                            <span style="
                                background: {grade_color};
                                color: white;
                                padding: 2px 10px;
                                border-radius: 12px;
                                font-size: 0.7em;
                                font-weight: 600;
                            ">
                                {entry.quality_grade.title()}
                            </span>
                        </div>
                        <h4 style="margin: 8px 0 4px 0; color: #1a1a2e;">
                            {entry.fruit_name.title()}
                        </h4>
                        <p style="margin: 0; font-size: 0.85em; color: #666;">
                            🎯 {entry.confidence:.1%} Confidence
                        </p>
                        <p style="margin: 0; font-size: 0.85em; color: #666;">
                            ⏳ {entry.shelf_life_days:.1f} days
                        </p>
                    </div>
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <span style="font-size: 0.75em; color: #999;">
                            {entry.get_short_date()}
                        </span>
                        <div>
                            <button 
                                class="stButton" 
                                style="padding: 2px 8px; font-size: 0.8em;"
                                onclick="window.location.href='?view={idx}'"
                            >
                                📄 View
                            </button>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                if st.button(
                    "📄 View",
                    key=f"view_grid_{idx}_{entry.timestamp}",
                    use_container_width=True,
                ):
                    self._show_entry_detail(entry)
    
    def _show_entry_detail(self, entry: HistoryEntry) -> None:
        """
        Show detailed view of an entry.
        
        Args:
            entry: History entry to display
        """
        with st.expander(
            f"📊 Detailed Analysis: {entry.fruit_name.title()}",
            expanded=True,
        ):
            # Create ResultCardData
            result_data = {
                "fruit_name": entry.fruit_name,
                "confidence": entry.confidence,
                "data": {
                    "quality": {
                        "quality_grade": entry.quality_grade,
                        "freshness_level": entry.freshness_level,
                        "quality_score": entry.quality_score,
                    },
                    "shelf_life": {
                        "estimated_days": entry.shelf_life_days,
                    },
                    "recommendations": {
                        "overall_priority": "medium",
                        "selling_recommendations": [],
                    },
                },
            }
            
            # Show result card
            render_result_card(result_data, expanded=False)
            
            # Show report if available
            if entry.report_id:
                if st.button("📄 View Report", key=f"view_report_{entry.report_id}"):
                    # Create report data
                    report_data = ReportData(
                        content=entry.analysis_data.get("report", {}),
                        title=f"{entry.fruit_name.title()} Analysis Report",
                        format="html",
                        metadata={
                            "Report ID": entry.report_id,
                            "Fruit": entry.fruit_name,
                            "Date": entry.get_display_date(),
                            "Confidence": f"{entry.confidence:.1%}",
                        },
                        report_id=entry.report_id,
                        fruit_name=entry.fruit_name,
                    )
                    render_report_viewer(report_data, show_export=True)
            
            # Export options
            st.markdown("#### 📥 Export")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                if st.button("📋 Copy Summary", key=f"copy_summary_{entry.timestamp}"):
                    summary = f"""
                    Fruit: {entry.fruit_name.title()}
                    Confidence: {entry.confidence:.1%}
                    Quality Grade: {entry.quality_grade.title()}
                    Freshness: {entry.freshness_level.replace('_', ' ').title()}
                    Shelf Life: {entry.shelf_life_days:.1f} days
                    Date: {entry.get_display_date()}
                    """
                    st.info("📋 Summary copied to clipboard!")
                    st.code(summary, language="text")
            
            with col2:
                # Export as JSON
                json_data = json.dumps(entry.to_dict(), indent=2, default=str)
                st.download_button(
                    label="📥 Download JSON",
                    data=json_data,
                    file_name=f"{entry.fruit_name}_{entry.timestamp[:10]}.json",
                    mime="application/json",
                    use_container_width=True,
                )
            
            with col3:
                # Delete button
                if st.button("🗑️ Delete Entry", key=f"delete_detail_{entry.timestamp}"):
                    if self._manager.delete_entry(self._get_entry_index(entry)):
                        st.success("✅ Entry deleted")
                        st.rerun()
    
    def _get_entry_index(self, entry: HistoryEntry) -> int:
        """
        Get the index of a history entry.
        
        Args:
            entry: History entry
            
        Returns:
            int: Index of the entry
        """
        entries = self._manager.get_all()
        for i, e in enumerate(entries):
            if e.timestamp == entry.timestamp:
                return i
        return -1


# ============================================================
# Main Page Function
# ============================================================

def history_page() -> None:
    """
    Main history page entry point.
    
    This function renders the complete history page with all sections.
    """
    # Configure page
    configure_page()
    
    # Initialize session state if needed
    if "analysis_history" not in st.session_state:
        st.session_state.analysis_history = []
    
    # Render sidebar and get current page
    render_sidebar()
    
    # Check if we should show history page
    current_page = get_current_page()
    
    if current_page == "History":
        # Render history page
        history = HistoryPage()
        history.render()
    else:
        # Navigate to appropriate page
        st.session_state.sidebar_page = current_page
        st.rerun()


# ============================================================
# Page Entry Point
# ============================================================

if __name__ == "__main__":
    history_page()



