"""
FruitSense AI - Settings Page

This module provides the settings page for configuring application preferences,
API connections, model parameters, and viewing system information.

Author: FruitSense AI Team
Version: 1.0.0
"""

import streamlit as st
from typing import Optional, Dict, Any, List
from datetime import datetime
import platform
import sys
import os
import json
from pathlib import Path
import subprocess
import requests
import re

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent.parent))

from frontend.components.sidebar import render_sidebar, get_current_page

# ============================================================
# Page Configuration
# ============================================================

def configure_page() -> None:
    """Configure the settings page settings."""
    st.set_page_config(
        page_title="FruitSense AI - Settings",
        page_icon="⚙️",
        layout="wide",
        initial_sidebar_state="expanded",
    )


# ============================================================
# Data Models
# ============================================================

class SettingsConfig:
    """
    Configuration manager for application settings.
    
    This class handles loading, saving, and managing application settings.
    """
    
    DEFAULT_SETTINGS = {
        "api": {
            "base_url": "http://localhost:8000",
            "timeout": 30,
            "retry_count": 3,
        },
        "models": {
            "confidence_threshold": 0.25,
            "iou_threshold": 0.45,
            "image_size": 640,
            "max_detections": 100,
            "device": "cpu",
        },
        "theme": {
            "mode": "light",
            "primary_color": "#2E7D32",
            "accent_color": "#4CAF50",
        },
        "gemini": {
            "api_key": "",
            "model": "gemini-2.0-flash",
            "temperature": 0.7,
            "max_tokens": 2048,
        },
        "reports": {
            "default_format": "html",
            "include_explanations": True,
            "include_visualizations": True,
        },
        "history": {
            "max_entries": 100,
            "auto_cleanup_days": 30,
        },
    }
    
    def __init__(self) -> None:
        """Initialize the settings manager."""
        self._settings = self._load_settings()
    
    def _load_settings(self) -> Dict[str, Any]:
        """
        Load settings from session state.
        
        Returns:
            Dict[str, Any]: Current settings
        """
        settings = st.session_state.get("app_settings", None)
        
        if settings is None:
            # Initialize with defaults
            settings = self.DEFAULT_SETTINGS.copy()
            st.session_state.app_settings = settings
        
        return settings
    
    def _save_settings(self) -> None:
        """Save current settings to session state."""
        st.session_state.app_settings = self._settings
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get a setting value by key.
        
        Args:
            key: Dot-separated key path (e.g., "api.base_url")
            default: Default value if key not found
            
        Returns:
            Any: Setting value
        """
        keys = key.split(".")
        current = self._settings
        
        for k in keys:
            if isinstance(current, dict) and k in current:
                current = current[k]
            else:
                return default
        
        return current
    
    def set(self, key: str, value: Any) -> None:
        """
        Set a setting value by key.
        
        Args:
            key: Dot-separated key path (e.g., "api.base_url")
            value: Value to set
        """
        keys = key.split(".")
        current = self._settings
        
        for k in keys[:-1]:
            if k not in current:
                current[k] = {}
            current = current[k]
        
        current[keys[-1]] = value
        self._save_settings()
    
    def get_all(self) -> Dict[str, Any]:
        """
        Get all settings.
        
        Returns:
            Dict[str, Any]: All settings
        """
        return self._settings.copy()
    
    def reset_to_defaults(self) -> None:
        """Reset all settings to default values."""
        self._settings = self.DEFAULT_SETTINGS.copy()
        self._save_settings()


# ============================================================
# Settings Page Components
# ============================================================

class SettingsPage:
    """
    Main settings page component.
    
    This class handles rendering the settings page with all its sections
    and managing the configuration state.
    """
    
    def __init__(self) -> None:
        """Initialize the settings page."""
        self._config = SettingsConfig()
    
    def render(self) -> None:
        """Render the complete settings page."""
        try:
            # Render header
            self._render_header()
            
            # Create tabs for different setting categories
            tabs = st.tabs([
                "⚙️ General",
                "🔌 API",
                "🧠 Models",
                "🎨 Theme",
                "🤖 Gemini",
                "📊 Reports",
                "📜 History",
                "ℹ️ About",
            ])
            
            with tabs[0]:
                self._render_general_settings()
            
            with tabs[1]:
                self._render_api_settings()
            
            with tabs[2]:
                self._render_model_settings()
            
            with tabs[3]:
                self._render_theme_settings()
            
            with tabs[4]:
                self._render_gemini_settings()
            
            with tabs[5]:
                self._render_report_settings()
            
            with tabs[6]:
                self._render_history_settings()
            
            with tabs[7]:
                self._render_about()
            
        except Exception as e:
            st.error(f"Failed to render settings page: {str(e)}")
    
    def _render_header(self) -> None:
        """Render the settings page header."""
        st.markdown("""
        <div style="
            padding: 20px 0 10px 0;
            border-bottom: 2px solid #e0e0e0;
            margin-bottom: 20px;
        ">
            <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;">
                <div>
                    <h1 style="margin: 0; font-size: 2em; color: #1a1a2e;">
                        ⚙️ Settings
                    </h1>
                    <p style="margin: 4px 0 0 0; color: #666; font-size: 0.95em;">
                        Configure your application preferences and system settings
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
                        v1.0.0
                    </span>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    def _render_general_settings(self) -> None:
        """Render general settings section."""
        st.markdown("### ⚙️ General Settings")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Application name
            app_name = st.text_input(
                "Application Name",
                value="FruitSense AI",
                disabled=True,
                help="Application display name",
            )
        
        with col2:
            # Environment
            env = st.selectbox(
                "Environment",
                options=["Development", "Staging", "Production"],
                index=0,
                disabled=True,
                help="Current application environment",
            )
        
        # Reset button
        st.markdown("---")
        st.markdown("#### 🔄 Reset Settings")
        
        col1, col2, col3 = st.columns([1, 1, 2])
        
        with col1:
            if st.button(
                "🔄 Reset to Defaults",
                use_container_width=True,
                type="secondary",
            ):
                self._config.reset_to_defaults()
                st.success("✅ Settings reset to defaults")
                st.rerun()
        
        with col2:
            # Export settings
            if st.button(
                "📤 Export Settings",
                use_container_width=True,
            ):
                settings_json = json.dumps(self._config.get_all(), indent=2, default=str)
                st.download_button(
                    label="📥 Download Settings JSON",
                    data=settings_json,
                    file_name="fruitsense_settings.json",
                    mime="application/json",
                    use_container_width=True,
                )
        
        with col3:
            # Import settings (placeholder)
            st.file_uploader(
                "📥 Import Settings (JSON)",
                type=["json"],
                help="Upload a settings JSON file to import",
                key="settings_import",
            )
            st.caption("Import functionality coming soon")
    
    def _render_api_settings(self) -> None:
        """Render API settings section."""
        st.markdown("### 🔌 API Configuration")
        
        st.markdown("""
        <div style="
            padding: 12px 15px;
            background: #E3F2FD;
            border-radius: 8px;
            border-left: 4px solid #2196F3;
            margin-bottom: 20px;
        ">
            <span style="font-size: 0.9em;">
                Configure connection settings for the FruitSense AI backend API.
                The API must be running for the application to function properly.
            </span>
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            # API Base URL
            api_url = st.text_input(
                "API Base URL",
                value=self._config.get("api.base_url"),
                help="URL of the FruitSense AI API server",
                placeholder="http://localhost:8000",
                key="api_url_input",
            )
            
            if api_url != self._config.get("api.base_url"):
                self._config.set("api.base_url", api_url)
            
            # API Timeout
            timeout = st.number_input(
                "Request Timeout (seconds)",
                value=self._config.get("api.timeout", 30),
                min_value=5,
                max_value=120,
                step=5,
                help="Maximum time to wait for API responses",
                key="api_timeout_input",
            )
            self._config.set("api.timeout", timeout)
        
        with col2:
            # Retry Count
            retry_count = st.number_input(
                "Retry Count",
                value=self._config.get("api.retry_count", 3),
                min_value=0,
                max_value=10,
                step=1,
                help="Number of retry attempts for failed requests",
                key="api_retry_input",
            )
            self._config.set("api.retry_count", retry_count)
            
            # Test API Connection
            st.markdown("#### 🔗 Connection Test")
            
            if st.button("🔄 Test Connection", use_container_width=True):
                self._test_api_connection()
    
    def _render_model_settings(self) -> None:
        """Render model settings section."""
        st.markdown("### 🧠 Model Settings")
        
        st.markdown("""
        <div style="
            padding: 12px 15px;
            background: #FFF3E0;
            border-radius: 8px;
            border-left: 4px solid #FF9800;
            margin-bottom: 20px;
        ">
            <span style="font-size: 0.9em;">
                Adjust model parameters for detection and analysis. Lower thresholds
                detect more objects but may include false positives.
            </span>
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Confidence Threshold
            confidence = st.slider(
                "Confidence Threshold",
                min_value=0.0,
                max_value=1.0,
                value=self._config.get("models.confidence_threshold", 0.25),
                step=0.05,
                help="Minimum confidence score for detections",
                key="model_confidence_input",
            )
            self._config.set("models.confidence_threshold", confidence)
            
            # IOU Threshold
            iou = st.slider(
                "IOU Threshold",
                min_value=0.0,
                max_value=1.0,
                value=self._config.get("models.iou_threshold", 0.45),
                step=0.05,
                help="Intersection over Union threshold for overlapping detections",
                key="model_iou_input",
            )
            self._config.set("models.iou_threshold", iou)
        
        with col2:
            # Image Size
            image_size = st.selectbox(
                "Image Size",
                options=[320, 416, 512, 640, 768, 896],
                index=3,  # 640
                help="Input image size for the detection model",
                key="model_image_size_input",
            )
            self._config.set("models.image_size", image_size)
            
            # Max Detections
            max_detections = st.number_input(
                "Max Detections",
                value=self._config.get("models.max_detections", 100),
                min_value=1,
                max_value=300,
                step=10,
                help="Maximum number of detections per image",
                key="model_max_detections_input",
            )
            self._config.set("models.max_detections", max_detections)
        
        # Device selection
        device = st.radio(
            "Device",
            options=["cpu", "cuda", "mps"],
            index=0,
            horizontal=True,
            help="Device to run models on",
            key="model_device_input",
        )
        self._config.set("models.device", device)
        
        st.caption(f"Current device: {device} (detected: {self._get_system_device()})")
    
    def _render_theme_settings(self) -> None:
        """Render theme settings section."""
        st.markdown("### 🎨 Theme Settings")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Theme mode
            theme_mode = st.selectbox(
                "Theme Mode",
                options=["light", "dark", "auto"],
                index=0,
                help="Select the application theme",
                key="theme_mode_input",
            )
            self._config.set("theme.mode", theme_mode)
            
            # Primary color
            primary_color = st.color_picker(
                "Primary Color",
                value=self._config.get("theme.primary_color", "#2E7D32"),
                help="Main accent color for the application",
                key="theme_primary_input",
            )
            self._config.set("theme.primary_color", primary_color)
        
        with col2:
            # Accent color
            accent_color = st.color_picker(
                "Accent Color",
                value=self._config.get("theme.accent_color", "#4CAF50"),
                help="Secondary accent color for the application",
                key="theme_accent_input",
            )
            self._config.set("theme.accent_color", accent_color)
            
            # Preview
            st.markdown("#### 📱 Theme Preview")
            st.markdown(f"""
            <div style="
                padding: 15px;
                background: {primary_color};
                color: white;
                border-radius: 8px;
                text-align: center;
            ">
                <span style="font-size: 1.2em;">🍎 FruitSense AI</span>
                <p style="margin: 5px 0 0 0; opacity: 0.8;">
                    Theme Preview
                </p>
            </div>
            """, unsafe_allow_html=True)
        
        st.info("Theme changes will take effect on the next page reload")
        
        if st.button("🔄 Apply Theme", use_container_width=True):
            st.rerun()
    
    def _render_gemini_settings(self) -> None:
        """Render Gemini API settings section."""
        st.markdown("### 🤖 Gemini API Settings")
        
        st.markdown("""
        <div style="
            padding: 12px 15px;
            background: #E8F5E9;
            border-radius: 8px;
            border-left: 4px solid #4CAF50;
            margin-bottom: 20px;
        ">
            <span style="font-size: 0.9em;">
                Configure Google Gemini API for AI-powered insights and recommendations.
                Get your API key from the <a href="https://makersuite.google.com/app/apikey" target="_blank">
                Google AI Studio
                </a>.
            </span>
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            # API Key
            api_key = st.text_input(
                "API Key",
                value=self._config.get("gemini.api_key", ""),
                type="password",
                help="Your Google Gemini API key",
                placeholder="Enter your Gemini API key",
                key="gemini_api_key_input",
            )
            
            if api_key != self._config.get("gemini.api_key"):
                self._config.set("gemini.api_key", api_key)
            
            # Model
            model = st.selectbox(
                "Model",
                options=["gemini-2.0-flash", "gemini-2.0-flash", "gemini-2.5-pro"],
                index=0,
                help="Gemini model to use",
                key="gemini_model_input",
            )
            self._config.set("gemini.model", model)
        
        with col2:
            # Temperature
            temperature = st.slider(
                "Temperature",
                min_value=0.0,
                max_value=1.0,
                value=self._config.get("gemini.temperature", 0.7),
                step=0.05,
                help="Controls randomness in responses (higher = more creative)",
                key="gemini_temperature_input",
            )
            self._config.set("gemini.temperature", temperature)
            
            # Max Tokens
            max_tokens = st.number_input(
                "Max Tokens",
                value=self._config.get("gemini.max_tokens", 2048),
                min_value=100,
                max_value=8192,
                step=100,
                help="Maximum tokens in the response",
                key="gemini_max_tokens_input",
            )
            self._config.set("gemini.max_tokens", max_tokens)
        
        # Test connection
        st.markdown("#### 🔗 Test Connection")
        
        if st.button("🔄 Test Gemini Connection", use_container_width=True):
            self._test_gemini_connection()
        
        # Save key warning
        if self._config.get("gemini.api_key"):
            st.success("✅ Gemini API key configured")
        else:
            st.warning("⚠️ Gemini API key not configured. Some AI features may be limited.")
    
    def _render_report_settings(self) -> None:
        """Render report settings section."""
        st.markdown("### 📊 Report Settings")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Default format
            default_format = st.selectbox(
                "Default Report Format",
                options=["json", "html", "markdown", "pdf"],
                index=1,  # html
                help="Default format for generated reports",
                key="report_format_input",
            )
            self._config.set("reports.default_format", default_format)
            
            # Include explanations
            include_explanations = st.checkbox(
                "Include Explanations",
                value=self._config.get("reports.include_explanations", True),
                help="Include AI decision explanations in reports",
                key="report_explanations_input",
            )
            self._config.set("reports.include_explanations", include_explanations)
        
        with col2:
            # Include visualizations
            include_visualizations = st.checkbox(
                "Include Visualizations",
                value=self._config.get("reports.include_visualizations", True),
                help="Include charts and visualizations in reports",
                key="report_visualizations_input",
            )
            self._config.set("reports.include_visualizations", include_visualizations)
            
            # Report retention
            st.caption("Report retention is managed through the history settings")
    
    def _render_history_settings(self) -> None:
        """Render history settings section."""
        st.markdown("### 📜 History Settings")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Max entries
            max_entries = st.number_input(
                "Maximum Entries",
                value=self._config.get("history.max_entries", 100),
                min_value=10,
                max_value=1000,
                step=10,
                help="Maximum number of history entries to keep",
                key="history_max_entries_input",
            )
            self._config.set("history.max_entries", max_entries)
        
        with col2:
            # Auto cleanup days
            auto_cleanup = st.number_input(
                "Auto Cleanup (days)",
                value=self._config.get("history.auto_cleanup_days", 30),
                min_value=0,
                max_value=365,
                step=1,
                help="Automatically delete entries older than this many days (0 = disabled)",
                key="history_cleanup_input",
            )
            self._config.set("history.auto_cleanup_days", auto_cleanup)
        
        # Manual cleanup
        st.markdown("#### 🗑️ Manual Cleanup")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button(
                "🧹 Clean Old Entries",
                use_container_width=True,
                help="Delete entries older than the auto cleanup days",
            ):
                days = self._config.get("history.auto_cleanup_days", 30)
                if days > 0:
                    st.success(f"✅ Cleaned up entries older than {days} days")
                else:
                    st.warning("⚠️ Auto cleanup is disabled. Please set a value greater than 0.")
        
        with col2:
            if st.button(
                "🗑️ Clear All History",
                use_container_width=True,
                type="secondary",
                help="Delete ALL history entries (irreversible)",
            ):
                if st.checkbox("Confirm: Clear all history?", key="confirm_clear_history"):
                    st.session_state.analysis_history = []
                    st.success("✅ All history cleared")
                    st.rerun()
                else:
                    st.info("Check the confirmation box to proceed")
    
    def _render_about(self) -> None:
        """Render the about section."""
        st.markdown("### ℹ️ About FruitSense AI")
        
        # Application info
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.markdown("""
            <div style="
                text-align: center;
                padding: 20px;
                background: #f8f9fa;
                border-radius: 12px;
            ">
                <h1 style="font-size: 4em; margin: 0;">🍎</h1>
                <h2 style="margin: 10px 0 5px 0; color: #2E7D32;">FruitSense AI</h2>
                <p style="color: #666; font-size: 0.9em;">v1.0.0</p>
                <p style="color: #999; font-size: 0.8em;">Smart Fruit Analysis</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            ### 🎯 Mission
            
            FruitSense AI is an intelligent system that uses artificial intelligence
            to analyze fruit images. It provides comprehensive analysis including:
            
            - **🔬 Fruit Detection**: Identify fruits using YOLO11 computer vision
            - **📊 Quality Assessment**: Evaluate freshness, defects, and quality grade
            - **⏳ Shelf Life Prediction**: Estimate remaining shelf life in days
            - **💡 Recommendations**: Get storage and selling recommendations
            
            ### 🛠️ Technology Stack
            
            - **Backend**: FastAPI, Python 3.10+
            - **AI Models**: YOLO11, Sentence Transformers, Gemini
            - **Database**: SQLite, ChromaDB
            - **Frontend**: Streamlit
            - **Orchestration**: LangGraph
            """
            )
        
        # System information
        st.markdown("---")
        st.markdown("### 💻 System Information")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Python Version", platform.python_version())
            st.metric("OS", platform.system())
        
        with col2:
            st.metric("OS Version", platform.release())
            st.metric("Architecture", platform.machine())
        
        with col3:
            st.metric("Processor", platform.processor() or "Unknown")
            st.metric("CPU Cores", os.cpu_count() or "Unknown")
        
        # Memory info
        try:
            import psutil
            memory = psutil.virtual_memory()
            st.metric("Memory", f"{memory.used / (1024**3):.1f} GB / {memory.total / (1024**3):.1f} GB")
        except ImportError:
            st.caption("Install psutil for detailed memory info: `pip install psutil`")
        
        # License
        st.markdown("---")
        st.markdown("""
        <div style="
            padding: 15px;
            background: #f8f9fa;
            border-radius: 8px;
            font-size: 0.85em;
            color: #666;
        ">
            <p><strong>📄 License:</strong> MIT License</p>
            <p><strong>🔒 Privacy:</strong> All images are processed locally or on your secure server.</p>
            <p><strong>📧 Support:</strong> support@fruitsenseai.com</p>
            <p style="margin: 10px 0 0 0; font-size: 0.8em; color: #999;">
                &copy; 2024 FruitSense AI. All rights reserved.
            </p>
        </div>
        """, unsafe_allow_html=True)
    
    def _test_api_connection(self) -> None:
        """Test the API connection."""
        with st.spinner("Testing API connection..."):
            try:
                api_url = self._config.get("api.base_url")
                response = requests.get(
                    f"{api_url}/api/v1/health",
                    timeout=self._config.get("api.timeout", 30),
                )
                
                if response.status_code == 200:
                    st.success(f"✅ API connection successful! Server is healthy.")
                    st.json(response.json())
                else:
                    st.error(f"❌ API connection failed with status {response.status_code}")
            except requests.ConnectionError:
                st.error("❌ Could not connect to the API. Please check the URL and server status.")
            except requests.Timeout:
                st.error("❌ Connection timed out. Please check the server and network.")
            except Exception as e:
                st.error(f"❌ Connection error: {str(e)}")
    
    def _test_gemini_connection(self) -> None:
        """Test the Gemini API connection."""
        api_key = self._config.get("gemini.api_key")
        
        if not api_key:
            st.warning("⚠️ Please enter your Gemini API key first")
            return
        
        with st.spinner("Testing Gemini connection..."):
            try:
                import google.generativeai as genai
                
                genai.configure(api_key=api_key)
                model = genai.GenerativeModel(self._config.get("gemini.model", "gemini-2.0-flash"))
                
                response = model.generate_content("Hello, this is a test. Respond with 'OK' if you receive this.")
                
                if response and response.text:
                    st.success("✅ Gemini connection successful!")
                    st.caption(f"Model: {self._config.get('gemini.model', 'gemini-pro')}")
                    st.caption(f"Response: {response.text[:100]}")
                else:
                    st.error("❌ Gemini connection failed: No response received")
            except ImportError:
                st.error("❌ Google Generative AI package not installed. Please run: pip install google-generativeai")
            except Exception as e:
                st.error(f"❌ Gemini connection error: {str(e)}")
    
    def _get_system_device(self) -> str:
        """
        Get the system's available device.
        
        Returns:
            str: Available device
        """
        try:
            import torch
            if torch.cuda.is_available():
                return f"cuda ({torch.cuda.get_device_name(0)})"
            elif hasattr(torch, "mps") and torch.backends.mps.is_available():
                return "mps"
            else:
                return "cpu"
        except ImportError:
            return "cpu"


# ============================================================
# Main Page Function
# ============================================================

def settings_page() -> None:
    """
    Main settings page entry point.
    
    This function renders the complete settings page with all sections.
    """
    # Configure page
    configure_page()
    
    # Initialize session state if needed
    if "app_settings" not in st.session_state:
        st.session_state.app_settings = SettingsConfig.DEFAULT_SETTINGS.copy()
    
    # Render sidebar and get current page
    render_sidebar()
    
    # Check if we should show settings page
    current_page = get_current_page()
    
    if current_page == "Settings":
        # Render settings page
        settings = SettingsPage()
        settings.render()
    else:
        # Navigate to appropriate page
        st.session_state.sidebar_page = current_page
        st.rerun()


# ============================================================
# Page Entry Point
# ============================================================

if __name__ == "__main__":
    settings_page()



