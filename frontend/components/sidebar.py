"""
FruitSense AI - Sidebar Component

This module provides a professional, reusable sidebar navigation component
for the FruitSense AI Streamlit application.

Author: FruitSense AI Team
Version: 1.0.0
"""

import streamlit as st
from typing import Dict, Any, Optional, List, Callable
from datetime import datetime
import requests
import os
from enum import Enum

# ============================================================
# Enums and Constants
# ============================================================

class Page(Enum):
    """Application page enumeration."""
    DASHBOARD = "Dashboard"
    ANALYZE = "Analyze Fruit"
    REPORTS = "Reports"
    HISTORY = "History"
    SETTINGS = "Settings"


class SidebarConfig:
    """Configuration for the sidebar component."""
    
    # Application Info
    APP_NAME = "FruitSense AI"
    APP_ICON = "🍎"
    APP_VERSION = "1.0.0"
    
    # Default Pages
    DEFAULT_PAGE = Page.DASHBOARD
    
    # API Status
    API_HEALTH_ENDPOINT = os.getenv("FRUITSENSE_API_URL", "http://localhost:8000") + "/api/v1/health"
    API_TIMEOUT = 5  # seconds
    
    # Navigation Icons
    NAV_ICONS = {
        Page.DASHBOARD: "📊",
        Page.ANALYZE: "🔬",
        Page.REPORTS: "📄",
        Page.HISTORY: "📜",
        Page.SETTINGS: "⚙️",
    }


# ============================================================
# Sidebar Component
# ============================================================

class Sidebar:
    """
    Professional sidebar navigation component for Streamlit applications.
    
    This class handles rendering the sidebar with navigation, status indicators,
    and application information. It manages session state for page selection
    and provides methods for checking API connectivity.
    
    Example:
        >>> sidebar = Sidebar()
        >>> current_page = sidebar.render()
        >>> if current_page == Page.ANALYZE:
        ...     render_analyze_page()
    """
    
    def __init__(self) -> None:
        """Initialize the sidebar component."""
        self._config = SidebarConfig()
        self._initialize_session_state()
    
    def _initialize_session_state(self) -> None:
        """
        Initialize session state for sidebar navigation.
        
        This ensures that navigation state persists across page refreshes
        and reruns of the Streamlit application.
        """
        if "sidebar_page" not in st.session_state:
            st.session_state.sidebar_page = self._config.DEFAULT_PAGE.value
    
    def render(self) -> str:
        """
        Render the sidebar navigation component.
        
        Returns:
            str: The selected page name (from Page enum values)
            
        Raises:
            Exception: If sidebar rendering fails
        """
        try:
            with st.sidebar:
                self._render_header()
                st.divider()
                self._render_navigation()
                st.divider()
                self._render_status_section()
                st.divider()
                self._render_model_info()
                st.divider()
                self._render_footer()
            
            return st.session_state.sidebar_page
            
        except Exception as e:
            st.error(f"❌ Failed to render sidebar: {str(e)}")
            # Return default page on error
            return self._config.DEFAULT_PAGE.value
    
    def _render_header(self) -> None:
        """
        Render the sidebar header with application branding.
        
        This includes the application icon, name, and version information.
        """
        st.markdown(f"""
        <div style="text-align: center; padding: 10px 0 15px 0;">
            <h1 style="font-size: 3em; margin: 0; line-height: 1.2;">{self._config.APP_ICON}</h1>
            <h2 style="margin: 5px 0 0 0; color: #2E7D32; font-size: 1.5em; font-weight: 700;">
                {self._config.APP_NAME}
            </h2>
            <p style="margin: 2px 0 0 0; color: #888; font-size: 0.8em;">
                v{self._config.APP_VERSION}
            </p>
            <p style="margin: 2px 0 0 0; color: #aaa; font-size: 0.7em;">
                Smart Fruit Analysis
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    def _render_navigation(self) -> None:
        """
        Render the navigation menu with icons and page names.
        
        This creates a radio button group for page selection and handles
        automatic page switching when a new selection is made.
        """
        st.markdown("### 📋 Navigation")
        
        # Get all page values
        pages = [p.value for p in Page]
        icons = [self._config.NAV_ICONS[p] for p in Page]
        
        # Create formatted labels
        labels = [f"{icon} {page}" for icon, page in zip(icons, pages)]
        
        # Get current page index
        current_page = st.session_state.sidebar_page
        try:
            current_index = pages.index(current_page)
        except ValueError:
            current_index = 0
        
        # Display navigation
        selected_label = st.radio(
            label="Select Page",
            options=labels,
            index=current_index,
            label_visibility="collapsed",
            key="sidebar_navigation",
        )
        
        # Extract page name from selected label
        selected_page = selected_label.split(" ", 1)[1] if " " in selected_label else selected_label
        
        # Update session state if changed
        if selected_page != st.session_state.sidebar_page:
            st.session_state.sidebar_page = selected_page
            # Rerun to update page content
            st.rerun()
    
    def _render_status_section(self) -> None:
        """
        Render the system status section.
        
        This shows API connectivity status, system health, and other
        operational indicators.
        """
        st.markdown("### 🔌 System Status")
        
        # Check API health
        api_status = self._check_api_health()
        
        if api_status:
            st.success("✅ API Online")
            st.caption("Connected to backend")
        else:
            st.error("❌ API Offline")
            st.caption("Server not responding")
        
        # Session info
        st.caption(f"🕐 {datetime.now().strftime('%H:%M:%S')}")
    
    def _check_api_health(self) -> bool:
        """
        Check if the backend API is healthy.
        
        Returns:
            bool: True if API is healthy, False otherwise
        """
        try:
            response = requests.get(
                self._config.API_HEALTH_ENDPOINT,
                timeout=self._config.API_TIMEOUT,
            )
            return response.status_code == 200
        except Exception:
            return False
    
    def _render_model_info(self) -> None:
        """
        Render model information section.
        
        This displays information about loaded AI models and their status.
        """
        st.markdown("### 🧠 Models")
        
        # Model status (this could be dynamic in production)
        models = [
            {"name": "Detection (YOLO11)", "status": "✅ Loaded"},
            {"name": "Quality Assessment", "status": "✅ Ready"},
            {"name": "Shelf Life Predictor", "status": "✅ Ready"},
            {"name": "RAG Knowledge Base", "status": "✅ Active"},
        ]
        
        for model in models:
            col1, col2 = st.columns([2, 1])
            with col1:
                st.caption(model["name"])
            with col2:
                st.caption(model["status"])
    
    def _render_footer(self) -> None:
        """
        Render the sidebar footer with additional information.
        
        This includes copyright, version, and support links.
        """
        st.markdown(f"""
        <div style="text-align: center; padding: 15px 0 5px 0; color: #999; font-size: 0.75em;">
            <p>Powered by AI</p>
            <p style="margin: 2px 0;">&copy; 2024 FruitSense AI</p>
            <p style="margin: 2px 0; color: #bbb;">v{self._config.APP_VERSION}</p>
        </div>
        """, unsafe_allow_html=True)

    def get_current_page(self) -> str:
        """
        Get the current selected page from session state.
        
        Returns:
            str: The current page name
        """
        return st.session_state.get("sidebar_page", self._config.DEFAULT_PAGE.value)
    
    def set_current_page(self, page: str) -> None:
        """
        Set the current page in session state.
        
        Args:
            page: The page name to set (must be a valid Page enum value)
        """
        if page in [p.value for p in Page]:
            st.session_state.sidebar_page = page
    
    def is_page_active(self, page: str) -> bool:
        """
        Check if a specific page is currently active.
        
        Args:
            page: The page name to check
            
        Returns:
            bool: True if the page is active
        """
        return self.get_current_page() == page


# ============================================================
# Convenience Functions
# ============================================================

def render_sidebar() -> str:
    """
    Convenience function to render the sidebar and get the current page.
    
    This is the primary entry point for using the sidebar in the main application.
    
    Returns:
        str: The selected page name
    """
    sidebar = Sidebar()
    return sidebar.render()


def get_current_page() -> str:
    """
    Get the current page from session state.
    
    Returns:
        str: The current page name
    """
    sidebar = Sidebar()
    return sidebar.get_current_page()


def set_current_page(page: str) -> None:
    """
    Set the current page in session state.
    
    Args:
        page: The page name to set
    """
    sidebar = Sidebar()
    sidebar.set_current_page(page)


def is_page_active(page: str) -> bool:
    """
    Check if a specific page is active.
    
    Args:
        page: The page name to check
        
    Returns:
        bool: True if active
    """
    sidebar = Sidebar()
    return sidebar.is_page_active(page)


# ============================================================
# Component Registration
# ============================================================

__all__ = [
    "Sidebar",
    "Page",
    "SidebarConfig",
    "render_sidebar",
    "get_current_page",
    "set_current_page",
    "is_page_active",
]



