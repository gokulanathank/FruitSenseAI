"""
FruitSense AI - Reports Page

This module provides the reports page for viewing, managing, and downloading
generated analysis reports with search, filtering, and preview capabilities.

Author: FruitSense AI Team
Version: 1.0.0
"""

import streamlit as st
from typing import Optional, Dict, Any, List, Tuple
from datetime import datetime, timedelta
import pandas as pd
import json
import base64
from pathlib import Path
import sys
import re

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent.parent))

from frontend.components.sidebar import render_sidebar, get_current_page
from frontend.components.report_viewer import render_report_viewer, ReportData, ReportFormat
from frontend.components.result_card import render_result_card, ResultCardData

# ============================================================
# Page Configuration
# ============================================================

def configure_page() -> None:
    """Configure the reports page settings."""
    st.set_page_config(
        page_title="FruitSense AI - Reports",
        page_icon="📄",
        layout="wide",
        initial_sidebar_state="expanded",
    )


# ============================================================
# Data Models
# ============================================================

class ReportEntry:
    """
    Data container for a single report entry.
    
    This class represents a single report in the reports list.
    """
    
    def __init__(
        self,
        report_id: str,
        title: str,
        fruit_name: str,
        format: str,
        created_at: str,
        size_bytes: int,
        content: Any = None,
        metadata: Optional[Dict[str, Any]] = None,
        analysis_data: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Initialize ReportEntry.
        
        Args:
            report_id: Unique report identifier
            title: Report title
            fruit_name: Name of the fruit
            format: Report format
            created_at: Creation timestamp
            size_bytes: Report size in bytes
            content: Report content
            metadata: Report metadata
            analysis_data: Associated analysis data
        """
        self.report_id = report_id
        self.title = title
        self.fruit_name = fruit_name
        self.format = format
        self.created_at = created_at
        self.size_bytes = size_bytes
        self.content = content
        self.metadata = metadata or {}
        self.analysis_data = analysis_data or {}
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ReportEntry":
        """
        Create ReportEntry from dictionary.
        
        Args:
            data: Dictionary containing report data
            
        Returns:
            ReportEntry: Populated report entry
        """
        return cls(
            report_id=data.get("report_id", f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}"),
            title=data.get("title", "Analysis Report"),
            fruit_name=data.get("fruit_name", "Unknown"),
            format=data.get("format", "json"),
            created_at=data.get("created_at", datetime.now().isoformat()),
            size_bytes=data.get("size_bytes", 0),
            content=data.get("content"),
            metadata=data.get("metadata", {}),
            analysis_data=data.get("analysis_data", {}),
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert to dictionary.
        
        Returns:
            Dict[str, Any]: Dictionary representation
        """
        return {
            "report_id": self.report_id,
            "title": self.title,
            "fruit_name": self.fruit_name,
            "format": self.format,
            "created_at": self.created_at,
            "size_bytes": self.size_bytes,
            "content": self.content,
            "metadata": self.metadata,
            "analysis_data": self.analysis_data,
        }
    
    def get_date(self) -> datetime:
        """
        Get the datetime of the report.
        
        Returns:
            datetime: Report creation timestamp
        """
        try:
            return datetime.fromisoformat(self.created_at)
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
    
    def get_size_mb(self) -> float:
        """
        Get report size in megabytes.
        
        Returns:
            float: Size in MB
        """
        return self.size_bytes / (1024 * 1024)
    
    def get_format_display(self) -> str:
        """
        Get formatted format display.
        
        Returns:
            str: Display name for the format
        """
        format_names = {
            "json": "📊 JSON",
            "html": "🌐 HTML",
            "markdown": "📝 Markdown",
            "pdf": "📄 PDF",
            "text": "📄 Text",
        }
        return format_names.get(self.format.lower(), self.format.upper())
    
    def get_format_color(self) -> str:
        """
        Get color for the format.
        
        Returns:
            str: Color hex code
        """
        colors = {
            "json": "#FF6F00",
            "html": "#E65100",
            "markdown": "#00695C",
            "pdf": "#D32F2F",
            "text": "#455A64",
        }
        return colors.get(self.format.lower(), "#666666")


class ReportManager:
    """
    Manager for report operations.
    
    This class handles loading, filtering, and managing reports.
    """
    
    def __init__(self) -> None:
        """Initialize the report manager."""
        self._reports = self._load_reports()
    
    def _load_reports(self) -> List[ReportEntry]:
        """
        Load reports from session state.
        
        Returns:
            List[ReportEntry]: List of report entries
        """
        reports_data = st.session_state.get("reports", [])
        return [ReportEntry.from_dict(report) for report in reports_data]
    
    def get_all(self) -> List[ReportEntry]:
        """
        Get all report entries.
        
        Returns:
            List[ReportEntry]: All reports
        """
        return self._reports
    
    def get_by_id(self, report_id: str) -> Optional[ReportEntry]:
        """
        Get a report by ID.
        
        Args:
            report_id: Report ID
            
        Returns:
            Optional[ReportEntry]: Report entry or None
        """
        for report in self._reports:
            if report.report_id == report_id:
                return report
        return None
    
    def search(
        self,
        entries: List[ReportEntry],
        query: Optional[str],
    ) -> List[ReportEntry]:
        """
        Search reports by query string.
        
        Args:
            entries: List of entries
            query: Search query
            
        Returns:
            List[ReportEntry]: Matched entries
        """
        if not query:
            return entries
        
        query_lower = query.lower()
        results = []
        
        for entry in entries:
            # Search in title
            if query_lower in entry.title.lower():
                results.append(entry)
                continue
            
            # Search in fruit name
            if query_lower in entry.fruit_name.lower():
                results.append(entry)
                continue
            
            # Search in report ID
            if query_lower in entry.report_id.lower():
                results.append(entry)
                continue
        
        return results
    
    def filter_by_fruit(
        self,
        entries: List[ReportEntry],
        fruit_name: Optional[str],
    ) -> List[ReportEntry]:
        """
        Filter entries by fruit name.
        
        Args:
            entries: List of entries
            fruit_name: Fruit name to filter by
            
        Returns:
            List[ReportEntry]: Filtered entries
        """
        if not fruit_name:
            return entries
        
        return [e for e in entries if fruit_name.lower() in e.fruit_name.lower()]
    
    def filter_by_date(
        self,
        entries: List[ReportEntry],
        start_date: Optional[datetime],
        end_date: Optional[datetime],
    ) -> List[ReportEntry]:
        """
        Filter entries by date range.
        
        Args:
            entries: List of entries
            start_date: Start date
            end_date: End date
            
        Returns:
            List[ReportEntry]: Filtered entries
        """
        if not start_date and not end_date:
            return entries
        
        filtered = entries
        if start_date:
            filtered = [e for e in filtered if e.get_date() >= start_date]
        if end_date:
            filtered = [e for e in filtered if e.get_date() <= end_date]
        
        return filtered
    
    def filter_by_format(
        self,
        entries: List[ReportEntry],
        formats: Optional[List[str]],
    ) -> List[ReportEntry]:
        """
        Filter entries by format.
        
        Args:
            entries: List of entries
            formats: List of formats
            
        Returns:
            List[ReportEntry]: Filtered entries
        """
        if not formats:
            return entries
        
        return [e for e in entries if e.format.lower() in [f.lower() for f in formats]]
    
    def delete_report(self, report_id: str) -> bool:
        """
        Delete a report by ID.
        
        Args:
            report_id: Report ID
            
        Returns:
            bool: True if deleted successfully
        """
        try:
            reports = st.session_state.get("reports", [])
            for i, report in enumerate(reports):
                if report.get("report_id") == report_id:
                    del reports[i]
                    st.session_state.reports = reports
                    self._reports = self._load_reports()
                    return True
        except Exception:
            pass
        return False
    
    def delete_all(self) -> bool:
        """
        Delete all reports.
        
        Returns:
            bool: True if cleared successfully
        """
        try:
            st.session_state.reports = []
            self._reports = []
            return True
        except Exception:
            return False
    
    def get_unique_fruits(self) -> List[str]:
        """
        Get list of unique fruit names from reports.
        
        Returns:
            List[str]: Unique fruit names
        """
        fruits = set(e.fruit_name.title() for e in self._reports)
        return sorted(fruits)
    
    def get_unique_formats(self) -> List[str]:
        """
        Get list of unique formats from reports.
        
        Returns:
            List[str]: Unique formats
        """
        formats = set(e.format.lower() for e in self._reports)
        return sorted(formats)
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get report statistics.
        
        Returns:
            Dict[str, Any]: Statistics
        """
        total = len(self._reports)
        
        if total == 0:
            return {
                "total": 0,
                "total_size_mb": 0.0,
                "formats": {},
                "most_common_fruit": None,
                "most_common_format": None,
            }
        
        # Calculate statistics
        total_size = sum(e.size_bytes for e in self._reports)
        
        # Format counts
        format_counts = {}
        for e in self._reports:
            format_counts[e.format] = format_counts.get(e.format, 0) + 1
        
        most_common_format = max(format_counts, key=format_counts.get)
        
        # Fruit counts
        fruit_counts = {}
        for e in self._reports:
            fruit_counts[e.fruit_name] = fruit_counts.get(e.fruit_name, 0) + 1
        
        most_common_fruit = max(fruit_counts, key=fruit_counts.get)
        
        return {
            "total": total,
            "total_size_mb": total_size / (1024 * 1024),
            "formats": format_counts,
            "most_common_fruit": most_common_fruit,
            "most_common_format": most_common_format,
        }


# ============================================================
# Reports Page Components
# ============================================================

class ReportsPage:
    """
    Main reports page component.
    
    This class handles rendering the reports page with all its sections
    and managing the page state.
    """
    
    def __init__(self) -> None:
        """Initialize the reports page."""
        self._manager = ReportManager()
        self._initialize_session_state()
    
    def _initialize_session_state(self) -> None:
        """Initialize session state for reports page."""
        if "reports_page" not in st.session_state:
            st.session_state.reports_page = 0
        
        if "reports_filters" not in st.session_state:
            st.session_state.reports_filters = {
                "search": "",
                "fruit": "",
                "formats": [],
                "start_date": None,
                "end_date": None,
            }
        
        if "selected_report" not in st.session_state:
            st.session_state.selected_report = None
    
    def render(self) -> None:
        """Render the complete reports page."""
        try:
            # Render header
            self._render_header()
            
            # Render filters
            filtered_entries = self._render_filters()
            
            # Render stats summary
            self._render_stats_summary()
            
            # Render reports
            self._render_reports(filtered_entries)
            
            # Render selected report detail
            if st.session_state.selected_report:
                self._render_report_detail()
            
        except Exception as e:
            st.error(f"Failed to render reports page: {str(e)}")
    
    def _render_header(self) -> None:
        """Render the reports page header."""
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
                        📄 Reports
                    </h1>
                    <p style="margin: 4px 0 0 0; color: #666; font-size: 0.95em;">
                        View, manage, and download your analysis reports
                    </p>
                </div>
                <div style="text-align: right;">
                    <span style="
                        background: #E3F2FD;
                        color: #0D47A1;
                        padding: 6px 14px;
                        border-radius: 20px;
                        font-weight: 600;
                        font-size: 0.9em;
                    ">
                        {total} Reports • {size:.1f} MB
                    </span>
                </div>
            </div>
        </div>
        """.format(
            total=stats["total"],
            size=stats["total_size_mb"],
        ), unsafe_allow_html=True)
    
    def _render_filters(self) -> List[ReportEntry]:
        """
        Render the filter section and return filtered entries.
        
        Returns:
            List[ReportEntry]: Filtered entries
        """
        st.markdown("### 🔍 Filters")
        
        # Create filter row
        col1, col2, col3, col4 = st.columns([2, 2, 2, 1])
        
        with col1:
            # Search query
            search_query = st.text_input(
                "🔎 Search",
                value=st.session_state.reports_filters["search"],
                placeholder="Search by title, fruit, or ID...",
                help="Search across report titles, fruit names, and report IDs",
                key="reports_search",
            )
            st.session_state.reports_filters["search"] = search_query
        
        with col2:
            # Fruit filter
            fruits = [""] + self._manager.get_unique_fruits()
            selected_fruit = st.selectbox(
                "🍎 Fruit",
                options=fruits,
                index=0,
                help="Filter by fruit name",
                key="reports_fruit_filter",
            )
            st.session_state.reports_filters["fruit"] = selected_fruit
        
        with col3:
            # Format filter
            formats = self._manager.get_unique_formats()
            selected_formats = st.multiselect(
                "📊 Format",
                options=formats,
                default=st.session_state.reports_filters["formats"],
                help="Filter by report format",
                key="reports_format_filter",
            )
            st.session_state.reports_filters["formats"] = selected_formats
        
        with col4:
            # Clear filters button
            if st.button(
                "🗑️ Clear",
                use_container_width=True,
                help="Reset all filters",
                key="reports_clear_filters",
            ):
                st.session_state.reports_filters = {
                    "search": "",
                    "fruit": "",
                    "formats": [],
                    "start_date": None,
                    "end_date": None,
                }
                st.rerun()
        
        # Date filter row
        col1, col2 = st.columns(2)
        
        with col1:
            start_date = st.date_input(
                "📅 From",
                value=st.session_state.reports_filters["start_date"],
                help="Filter reports from this date",
                key="reports_start_date",
            )
            st.session_state.reports_filters["start_date"] = start_date
        
        with col2:
            end_date = st.date_input(
                "📅 To",
                value=st.session_state.reports_filters["end_date"],
                help="Filter reports to this date",
                key="reports_end_date",
            )
            st.session_state.reports_filters["end_date"] = end_date
        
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
        
        # Apply format filter
        entries = self._manager.filter_by_format(entries, selected_formats)
        
        return entries
    
    def _render_stats_summary(self) -> None:
        """Render statistics summary."""
        stats = self._manager.get_stats()
        
        if stats["total"] == 0:
            st.info("📭 No reports generated yet. Analyze some fruits and generate reports!")
            return
        
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.metric("📄 Total Reports", stats["total"])
        
        with col2:
            st.metric("📦 Total Size", f"{stats['total_size_mb']:.1f} MB")
        
        with col3:
            format_display = stats["most_common_format"].upper() if stats["most_common_format"] else "N/A"
            st.metric("📊 Most Common Format", format_display)
        
        with col4:
            st.metric("🍎 Most Common Fruit", stats["most_common_fruit"].title() if stats["most_common_fruit"] else "N/A")
        
        with col5:
            # Format distribution quick view
            if stats["formats"]:
                most = max(stats["formats"].values())
                st.metric("📈 Max Reports", f"{most}")
    
    def _render_reports(self, entries: List[ReportEntry]) -> None:
        """
        Render the reports list with pagination.
        
        Args:
            entries: List of entries to display
        """
        if not entries:
            st.info("No reports match the current filters")
            return
        
        # Pagination
        items_per_page = 5
        total_pages = (len(entries) + items_per_page - 1) // items_per_page
        
        if total_pages > 1:
            col1, col2, col3 = st.columns([1, 2, 1])
            with col1:
                if st.button("◀ Previous", key="reports_prev"):
                    st.session_state.reports_page = max(0, st.session_state.reports_page - 1)
                    st.rerun()
            
            with col2:
                st.caption(f"Page {st.session_state.reports_page + 1} of {total_pages}")
            
            with col3:
                if st.button("Next ▶", key="reports_next"):
                    st.session_state.reports_page = min(
                        total_pages - 1,
                        st.session_state.reports_page + 1
                    )
                    st.rerun()
        
        # Get current page entries
        start_idx = st.session_state.reports_page * items_per_page
        end_idx = min(start_idx + items_per_page, len(entries))
        page_entries = entries[start_idx:end_idx]
        
        # Render entries
        for idx, entry in enumerate(page_entries):
            self._render_report_item(entry, idx)
    
    def _render_report_item(self, entry: ReportEntry, idx: int) -> None:
        """
        Render a single report item.
        
        Args:
            entry: Report entry
            idx: Index in the current page
        """
        format_color = entry.get_format_color()
        format_display = entry.get_format_display()
        
        with st.container():
            # Main report card
            col1, col2, col3, col4 = st.columns([3, 2, 1.5, 1])
            
            with col1:
                st.markdown(f"""
                <div>
                    <div style="display: flex; align-items: center; gap: 8px;">
                        <span style="font-size: 1.2em;">📄</span>
                        <strong style="font-size: 1.05em; color: #1a1a2e;">
                            {entry.title}
                        </strong>
                    </div>
                    <div style="margin-top: 4px;">
                        <span style="font-size: 0.9em; color: #666;">
                            🍎 {entry.fruit_name.title()}
                        </span>
                        <span style="font-size: 0.85em; color: #999; margin-left: 12px;">
                            ID: {entry.report_id[:8]}...
                        </span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                st.markdown(f"""
                <div>
                    <span style="
                        background: {format_color};
                        color: white;
                        padding: 2px 12px;
                        border-radius: 12px;
                        font-size: 0.8em;
                        font-weight: 600;
                    ">
                        {format_display}
                    </span>
                    <br>
                    <span style="font-size: 0.8em; color: #666;">
                        📦 {entry.get_size_mb():.2f} MB
                    </span>
                </div>
                """, unsafe_allow_html=True)
            
            with col3:
                st.markdown(f"""
                <div style="font-size: 0.85em; color: #666;">
                    {entry.get_display_date()}
                    <br>
                    <span style="font-size: 0.8em; color: #999;">
                        {entry.get_date().strftime('%a, %b %d')}
                    </span>
                </div>
                """, unsafe_allow_html=True)
            
            with col4:
                # Action buttons
                if st.button(
                    "👁️ Preview",
                    key=f"preview_{entry.report_id}_{idx}",
                    use_container_width=True,
                ):
                    st.session_state.selected_report = entry.report_id
                    st.rerun()
            
            # Action buttons row
            col1, col2, col3, col4, col5 = st.columns([1, 1, 1, 1, 4])
            
            with col1:
                # Download button
                if entry.content:
                    download_data = self._prepare_download_data(entry)
                    if download_data:
                        st.download_button(
                            label="📥 Download",
                            data=download_data,
                            file_name=f"{entry.fruit_name}_{entry.report_id[:8]}.{entry.format}",
                            mime=entry.format,
                            key=f"download_{entry.report_id}_{idx}",
                            use_container_width=True,
                        )
            
            with col2:
                # View analysis button
                if st.button(
                    "📊 View Analysis",
                    key=f"view_analysis_{entry.report_id}_{idx}",
                    use_container_width=True,
                ):
                    self._show_associated_analysis(entry)
            
            with col3:
                # Delete button
                if st.button(
                    "🗑️ Delete",
                    key=f"delete_{entry.report_id}_{idx}",
                    use_container_width=True,
                ):
                    if self._manager.delete_report(entry.report_id):
                        st.success("✅ Report deleted")
                        if st.session_state.selected_report == entry.report_id:
                            st.session_state.selected_report = None
                        st.rerun()
                    else:
                        st.error("❌ Failed to delete report")
            
            with col4:
                # Archive button (placeholder)
                if st.button(
                    "📁 Archive",
                    key=f"archive_{entry.report_id}_{idx}",
                    use_container_width=True,
                    disabled=True,
                ):
                    st.info("Archive feature coming soon")
            
            st.divider()
    
    def _prepare_download_data(self, entry: ReportEntry) -> Optional[bytes]:
        """
        Prepare data for download.
        
        Args:
            entry: Report entry
            
        Returns:
            Optional[bytes]: Download data
        """
        try:
            content = entry.content
            
            if isinstance(content, dict):
                return json.dumps(content, indent=2, default=str).encode('utf-8')
            elif isinstance(content, str):
                return content.encode('utf-8')
            elif isinstance(content, bytes):
                return content
            else:
                return str(content).encode('utf-8')
        except Exception:
            return None
    
    def _render_report_detail(self) -> None:
        """Render detailed view of selected report."""
        report_id = st.session_state.selected_report
        entry = self._manager.get_by_id(report_id)
        
        if not entry:
            st.session_state.selected_report = None
            return
        
        with st.expander(
            f"📊 Report Details: {entry.title}",
            expanded=True,
        ):
            # Close button
            if st.button("✖ Close", key="close_report_detail"):
                st.session_state.selected_report = None
                st.rerun()
            
            # Report metadata
            st.markdown("#### 📋 Report Information")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Report ID", entry.report_id)
                st.metric("Fruit", entry.fruit_name.title())
            
            with col2:
                st.metric("Format", entry.format.upper())
                st.metric("Size", f"{entry.get_size_mb():.2f} MB")
            
            with col3:
                st.metric("Created", entry.get_display_date())
                st.metric("Type", entry.metadata.get("report_type", "Standard"))
            
            # Preview the report
            st.markdown("#### 📄 Report Preview")
            
            # Create ReportData
            report_data = ReportData(
                content=entry.content or "No content available",
                title=entry.title,
                format=entry.format,
                metadata=entry.metadata,
                report_id=entry.report_id,
                fruit_name=entry.fruit_name,
                generated_at=entry.get_date(),
            )
            
            # Render report viewer
            render_report_viewer(
                report=report_data,
                show_metadata=True,
                show_export=True,
                expanded=True,
            )
            
            # Download options
            st.markdown("#### 📥 Download Options")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                download_data = self._prepare_download_data(entry)
                if download_data:
                    st.download_button(
                        label="📥 Download Original",
                        data=download_data,
                        file_name=f"{entry.fruit_name}_{entry.report_id[:8]}.{entry.format}",
                        mime=entry.format,
                        use_container_width=True,
                    )
            
            with col2:
                # Convert to JSON if not already
                if entry.format.lower() != "json":
                    json_data = json.dumps(entry.to_dict(), indent=2, default=str)
                    st.download_button(
                        label="📥 Download JSON",
                        data=json_data,
                        file_name=f"{entry.fruit_name}_{entry.report_id[:8]}.json",
                        mime="application/json",
                        use_container_width=True,
                    )
            
            with col3:
                # Export to Markdown
                if entry.format.lower() != "markdown":
                    md_data = self._convert_to_markdown(entry)
                    if md_data:
                        st.download_button(
                            label="📥 Download Markdown",
                            data=md_data,
                            file_name=f"{entry.fruit_name}_{entry.report_id[:8]}.md",
                            mime="text/markdown",
                            use_container_width=True,
                        )
            
            with col4:
                # Delete button
                if st.button("🗑️ Delete Report", use_container_width=True):
                    if self._manager.delete_report(entry.report_id):
                        st.success("✅ Report deleted")
                        st.session_state.selected_report = None
                        st.rerun()
    
    def _show_associated_analysis(self, entry: ReportEntry) -> None:
        """
        Show associated analysis data.
        
        Args:
            entry: Report entry
        """
        with st.expander(
            f"📊 Associated Analysis: {entry.fruit_name.title()}",
            expanded=True,
        ):
            if entry.analysis_data:
                # Create result card data
                result_data = {
                    "fruit_name": entry.fruit_name,
                    "confidence": entry.analysis_data.get("confidence", 0.0),
                    "data": entry.analysis_data,
                }
                render_result_card(result_data, expanded=False)
            else:
                st.info("No associated analysis data available")
    
    def _convert_to_markdown(self, entry: ReportEntry) -> Optional[str]:
        """
        Convert report content to markdown.
        
        Args:
            entry: Report entry
            
        Returns:
            Optional[str]: Markdown content
        """
        try:
            content = entry.content
            
            if isinstance(content, dict):
                # Convert dict to markdown
                md_lines = []
                md_lines.append(f"# {entry.title}")
                md_lines.append("")
                md_lines.append(f"**Fruit:** {entry.fruit_name.title()}")
                md_lines.append(f"**Report ID:** {entry.report_id}")
                md_lines.append(f"**Date:** {entry.get_display_date()}")
                md_lines.append("")
                md_lines.append("## Analysis Results")
                md_lines.append("")
                
                for key, value in content.items():
                    if isinstance(value, dict):
                        md_lines.append(f"### {key.replace('_', ' ').title()}")
                        for k, v in value.items():
                            md_lines.append(f"- **{k.replace('_', ' ').title()}:** {v}")
                        md_lines.append("")
                    elif isinstance(value, list):
                        md_lines.append(f"### {key.replace('_', ' ').title()}")
                        for item in value:
                            if isinstance(item, dict):
                                md_lines.append(f"- {item}")
                            else:
                                md_lines.append(f"- {item}")
                        md_lines.append("")
                    else:
                        md_lines.append(f"**{key.replace('_', ' ').title()}:** {value}")
                
                return "\n".join(md_lines)
            elif isinstance(content, str):
                return content
            else:
                return str(content)
        except Exception:
            return None
    
    def _create_report_summary(self, entry: ReportEntry) -> str:
        """
        Create a summary of the report.
        
        Args:
            entry: Report entry
            
        Returns:
            str: Report summary
        """
        summary = f"""
        📄 Report: {entry.title}
        🍎 Fruit: {entry.fruit_name.title()}
        📊 Format: {entry.format.upper()}
        📅 Created: {entry.get_display_date()}
        📦 Size: {entry.get_size_mb():.2f} MB
        🆔 ID: {entry.report_id}
        """
        return summary.strip()


# ============================================================
# Main Page Function
# ============================================================

def reports_page() -> None:
    """
    Main reports page entry point.
    
    This function renders the complete reports page with all sections.
    """
    # Configure page
    configure_page()
    
    # Initialize session state if needed
    if "reports" not in st.session_state:
        st.session_state.reports = []
    
    # Render sidebar and get current page
    render_sidebar()
    
    # Check if we should show reports page
    current_page = get_current_page()
    
    if current_page == "Reports":
        # Render reports page
        reports = ReportsPage()
        reports.render()
    else:
        # Navigate to appropriate page
        st.session_state.sidebar_page = current_page
        st.rerun()


# ============================================================
# Page Entry Point
# ============================================================

if __name__ == "__main__":
    reports_page()



