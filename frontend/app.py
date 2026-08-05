"""
FruitSense AI - Main Streamlit Application

This is the primary entry point for the FruitSense AI web interface.
It provides a professional dashboard for uploading fruit images,
viewing AI analysis results, and generating reports.

Author: FruitSense AI Team
Version: 1.0.0
"""

import streamlit as st
import requests
import json
from pathlib import Path
from typing import Optional, Dict, Any, List
from datetime import datetime
import time
import base64
from PIL import Image
import io
import os

# ============================================================
# Page Configuration
# ============================================================

st.set_page_config(
    page_title="FruitSense AI - Smart Fruit Analysis",
    page_icon="🍎",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# Constants & Configuration
# ============================================================

class AppConfig:
    """Application configuration."""
    
    # API Configuration
    API_BASE_URL = os.getenv("FRUITSENSE_API_URL", "http://localhost:8000")
    API_TIMEOUT = 30  # seconds
    
    # UI Configuration
    MAX_IMAGE_SIZE_MB = 20
    SUPPORTED_FORMATS = ["jpg", "jpeg", "png", "webp", "bmp"]
    
    # Analysis Defaults
    DEFAULT_CONFIDENCE_THRESHOLD = 0.25
    DEFAULT_MAX_DETECTIONS = 10
    
    # Report Formats
    REPORT_FORMATS = ["json", "html", "markdown", "pdf"]


class APIEndpoints:
    """API endpoint definitions."""
    
    HEALTH = f"{AppConfig.API_BASE_URL}/api/v1/health"
    ANALYZE = f"{AppConfig.API_BASE_URL}/api/v1/analyze"
    DETECT = f"{AppConfig.API_BASE_URL}/api/v1/detect"
    FRUITS = f"{AppConfig.API_BASE_URL}/api/v1/analyze/fruits"
    REPORTS_GENERATE = f"{AppConfig.API_BASE_URL}/api/v1/reports/generate"
    REPORTS_DOWNLOAD = f"{AppConfig.API_BASE_URL}/api/v1/reports/{{report_id}}/download"


# ============================================================
# Session State Initialization
# ============================================================

def init_session_state() -> None:
    """Initialize all session state variables."""
    
    defaults = {
        # Navigation
        "current_page": "Analyze",
        
        # Image
        "uploaded_image": None,
        "image_bytes": None,
        "image_filename": None,
        
        # Analysis Results
        "analysis_results": None,
        "analysis_status": "idle",  # idle, loading, success, error
        
        # Report
        "report_data": None,
        "report_id": None,
        
        # Settings
        "confidence_threshold": AppConfig.DEFAULT_CONFIDENCE_THRESHOLD,
        "include_quality": True,
        "include_shelf_life": True,
        "include_recommendations": True,
        "include_explanations": True,
        
        # History
        "analysis_history": [],
        
        # Error Handling
        "error_message": None,
    }
    
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# ============================================================
# API Service Layer
# ============================================================

class APIService:
    """Service layer for backend API communication."""
    
    @staticmethod
    def check_health() -> bool:
        """
        Check if the backend API is healthy.
        
        Returns:
            bool: True if healthy, False otherwise
        """
        try:
            response = requests.get(
                APIEndpoints.HEALTH,
                timeout=AppConfig.API_TIMEOUT
            )
            return response.status_code == 200
        except Exception:
            return False
    
    @staticmethod
    def get_supported_fruits() -> List[str]:
        """
        Get list of supported fruits from the backend.
        
        Returns:
            List[str]: List of fruit names
        """
        try:
            response = requests.get(
                APIEndpoints.FRUITS,
                timeout=AppConfig.API_TIMEOUT
            )
            if response.status_code == 200:
                data = response.json()
                return data.get("fruits", [])
        except Exception:
            pass
        return []
    
    @staticmethod
    def analyze_fruit(
        image_bytes: bytes,
        filename: str = "upload.jpg",
        fruit_name: Optional[str] = None,
        include_quality: bool = True,
        include_shelf_life: bool = True,
        include_recommendations: bool = True,
        include_explanations: bool = True,
    ) -> Dict[str, Any]:
        """
        Send image for comprehensive analysis.
        
        Args:
            image_bytes: Image data
            filename: Original filename
            fruit_name: Optional fruit name hint
            include_quality: Include quality assessment
            include_shelf_life: Include shelf life prediction
            include_recommendations: Include recommendations
            include_explanations: Include AI explanations
            
        Returns:
            Dict[str, Any]: Analysis results
        """
        try:
            # Prepare files
            files = {
                "file": (filename, image_bytes, "image/jpeg"),
            }
            
            # Prepare form data
            data = {
                "include_quality": str(include_quality).lower(),
                "include_shelf_life": str(include_shelf_life).lower(),
                "include_recommendations": str(include_recommendations).lower(),
                "include_explanations": str(include_explanations).lower(),
            }
            
            if fruit_name:
                data["fruit_name"] = fruit_name
            
            # Send request
            response = requests.post(
                APIEndpoints.ANALYZE,
                files=files,
                data=data,
                timeout=AppConfig.API_TIMEOUT,
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                return {
                    "success": False,
                    "error": f"API Error: {response.status_code} - {response.text}",
                }
                
        except requests.Timeout:
            return {
                "success": False,
                "error": "Request timed out. Please try again.",
            }
        except Exception as e:
            return {
                "success": False,
                "error": f"Connection error: {str(e)}",
            }
    
    @staticmethod
    def generate_report(
        fruit_name: str,
        analysis_data: Optional[Dict[str, Any]] = None,
        format: str = "json",
        include_explanations: bool = True,
        include_visualizations: bool = True,
    ) -> Dict[str, Any]:
        """
        Generate a report from analysis results.
        
        Args:
            fruit_name: Name of the fruit
            analysis_data: Analysis results
            format: Report format
            include_explanations: Include explanations
            include_visualizations: Include visualizations
            
        Returns:
            Dict[str, Any]: Report generation response
        """
        try:
            # Prepare data
            data = {
                "fruit_name": fruit_name,
                "format": format,
                "include_explanations": str(include_explanations).lower(),
                "include_visualizations": str(include_visualizations).lower(),
            }
            
            # If analysis data is provided, send as JSON
            if analysis_data:
                data["analysis_data"] = json.dumps(analysis_data)
            
            response = requests.post(
                APIEndpoints.REPORTS_GENERATE,
                data=data,
                timeout=AppConfig.API_TIMEOUT,
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                return {
                    "success": False,
                    "error": f"Report generation failed: {response.status_code}",
                }
                
        except Exception as e:
            return {
                "success": False,
                "error": f"Report generation error: {str(e)}",
            }
    
    @staticmethod
    def download_report(report_id: str) -> Optional[bytes]:
        """
        Download a report file.
        
        Args:
            report_id: Report ID
            
        Returns:
            Optional[bytes]: Report content or None
        """
        try:
            url = APIEndpoints.REPORTS_DOWNLOAD.format(report_id=report_id)
            response = requests.get(
                url,
                timeout=AppConfig.API_TIMEOUT,
                stream=True,
            )
            
            if response.status_code == 200:
                return response.content
            else:
                return None
                
        except Exception:
            return None


# ============================================================
# UI Components
# ============================================================

def render_sidebar() -> None:
    """Render the sidebar navigation and settings."""
    
    with st.sidebar:
        # Logo and title
        st.markdown("""
        <div style="text-align: center; padding: 10px 0;">
            <h1 style="font-size: 2.5em; margin: 0;">🍎</h1>
            <h2 style="margin: 0; color: #2E7D32;">FruitSense AI</h2>
            <p style="color: #666; margin: 5px 0;">Smart Fruit Analysis</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.divider()
        
        # Navigation
        st.markdown("### 📋 Navigation")
        
        nav_options = ["Analyze", "History", "Settings", "About"]
        current_page = st.radio(
            "Select Page",
            nav_options,
            index=nav_options.index(st.session_state.current_page),
            label_visibility="collapsed",
        )
        
        if current_page != st.session_state.current_page:
            st.session_state.current_page = current_page
            st.rerun()
        
        st.divider()
        
        # Status
        st.markdown("### 🔌 Status")
        
        # Check backend health
        is_healthy = APIService.check_health()
        if is_healthy:
            st.success("✅ Backend Online")
        else:
            st.error("❌ Backend Offline")
            st.warning("Please ensure the FastAPI server is running.")
        
        st.divider()
        
        # Settings
        st.markdown("### ⚙️ Settings")
        
        # Confidence threshold
        st.session_state.confidence_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.0,
            max_value=1.0,
            value=st.session_state.confidence_threshold,
            step=0.05,
            help="Minimum confidence score for detections",
        )
        
        # Analysis options
        st.markdown("#### Analysis Options")
        
        st.session_state.include_quality = st.checkbox(
            "Quality Assessment",
            value=st.session_state.include_quality,
            help="Include fruit quality assessment",
        )
        
        st.session_state.include_shelf_life = st.checkbox(
            "Shelf Life Prediction",
            value=st.session_state.include_shelf_life,
            help="Include shelf life prediction",
        )
        
        st.session_state.include_recommendations = st.checkbox(
            "Recommendations",
            value=st.session_state.include_recommendations,
            help="Include storage and selling recommendations",
        )
        
        st.session_state.include_explanations = st.checkbox(
            "AI Explanations",
            value=st.session_state.include_explanations,
            help="Include AI decision explanations",
        )
        
        st.divider()
        
        # Footer
        st.markdown("""
        <div style="text-align: center; color: #999; font-size: 0.8em; margin-top: 20px;">
            <p>FruitSense AI v1.0.0</p>
            <p>Powered by AI</p>
        </div>
        """, unsafe_allow_html=True)


def render_analyze_page() -> None:
    """Render the main analysis page."""
    
    st.markdown("""
    <div style="text-align: center; padding: 10px 0 20px 0;">
        <h1>🍎 Fruit Analysis</h1>
        <p style="color: #666;">Upload a fruit image for AI-powered analysis</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Create two columns for layout
    col1, col2 = st.columns([1, 1])
    
    with col1:
        render_upload_section()
    
    with col2:
        render_analysis_section()


def render_upload_section() -> None:
    """Render the image upload section."""
    
    st.markdown("### 📤 Upload Image")
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Choose an image",
        type=AppConfig.SUPPORTED_FORMATS,
        help=f"Supported formats: {', '.join(AppConfig.SUPPORTED_FORMATS)}",
    )
    
    if uploaded_file is not None:
        # Read image
        image_bytes = uploaded_file.getvalue()
        image = Image.open(io.BytesIO(image_bytes))
        
        # Store in session
        st.session_state.uploaded_image = image
        st.session_state.image_bytes = image_bytes
        st.session_state.image_filename = uploaded_file.name
        
        # Display image
        st.markdown("#### 📷 Uploaded Image")
        st.image(image, use_container_width=True)
        
        # Image info
        st.markdown("#### ℹ️ Image Info")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Width", f"{image.width}px")
        with col2:
            st.metric("Height", f"{image.height}px")
        with col3:
            size_mb = len(image_bytes) / (1024 * 1024)
            st.metric("Size", f"{size_mb:.2f} MB")
        
        # Fruit name input (optional)
        fruit_name = st.text_input(
            "Fruit Name (Optional)",
            placeholder="e.g., apple, banana, orange",
            help="Provide fruit name for better accuracy",
        )
        
        # Analyze button
        if st.button(
            "🔍 Analyze Fruit",
            type="primary",
            use_container_width=True,
        ):
            analyze_fruit_image(fruit_name if fruit_name else None)
    
    else:
        # Empty state
        st.info("👆 Upload an image to start analysis")
        st.markdown("""
        <div style="text-align: center; padding: 40px 0; color: #999;">
            <p style="font-size: 3em;">📸</p>
            <p>Drop an image here or click to browse</p>
            <p style="font-size: 0.8em;">Supported: JPG, PNG, WEBP, BMP</p>
        </div>
        """, unsafe_allow_html=True)


def render_analysis_section() -> None:
    """Render the analysis results section."""
    
    st.markdown("### 📊 Analysis Results")
    
    status = st.session_state.analysis_status
    
    if status == "idle":
        st.info("🔄 Upload an image and click 'Analyze Fruit' to get results")
        
    elif status == "loading":
        with st.spinner("🧠 Analyzing fruit image..."):
            st.progress(0.5, "Processing with AI...")
            # The actual analysis happens in analyze_fruit_image()
            # This is just a placeholder for the loading state
            
    elif status == "success":
        render_analysis_results()
        
    elif status == "error":
        st.error(st.session_state.error_message or "Analysis failed")
        st.button(
            "🔄 Try Again",
            on_click=lambda: reset_analysis_state(),
        )


def render_analysis_results() -> None:
    """Render the analysis results when available."""
    
    results = st.session_state.analysis_results
    if not results:
        st.warning("No analysis results available. Please upload and analyze an image.")
        return
    
    # ✅ DEBUG: Show raw response to see what backend is returning
    st.subheader("🔍 Debug - Raw API Response")
    st.json(results)
    
    # Get all data with safe defaults
    detection_data = results.get("detection", {})
    quality_data = results.get("quality", {})
    shelf_life_data = results.get("shelf_life", {})
    recommendations_data = results.get("recommendations", {})
    report_data = results.get("report", {})
    
    # Get summary and confidence
    summary = results.get("summary", "Analysis completed")
    confidence = results.get("confidence", 0.0)
    fruit_name = results.get("fruit_name", "Unknown Fruit")
    
    # Ensure fruit_name is not None
    if fruit_name is None:
        fruit_name = "Unknown Fruit"
    
    # Success header
    st.success(f"✅ Analysis Complete: {fruit_name.title()}")
    
    # Display metrics in columns
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Confidence", f"{confidence:.1%}")
    with col2:
        st.metric("Fruit", fruit_name.title())
    
    # Summary
    st.markdown(f"**📝 Summary:** {summary}")
    
    # Create tabs for different views
    tabs = st.tabs([
        "🔬 Detection",
        "📊 Quality",
        "⏳ Shelf Life",
        "💡 Recommendations",
        "📄 Report",
    ])
    
    with tabs[0]:
        render_detection_tab(detection_data)
    
    with tabs[1]:
        render_quality_tab(quality_data)
    
    with tabs[2]:
        render_shelf_life_tab(shelf_life_data)
    
    with tabs[3]:
        render_recommendations_tab(recommendations_data)
    
    with tabs[4]:
        render_report_tab(report_data, fruit_name, results)


def render_detection_tab(detection_data: Dict[str, Any]) -> None:
    """Render the detection tab."""
    
    if not detection_data:
        st.info("No detection data available")
        return
    
    # 🔧 FIX: Use correct key names from backend
    # Backend returns: detected_fruits, num_fruits, inference_time_ms
    num_fruits = detection_data.get("num_fruits", 0)
    detected_fruits = detection_data.get("detected_fruits", [])
    inference_time = detection_data.get("inference_time_ms", 0)
    
    if not detected_fruits:
        st.info("No fruits detected in the image")
        return
    
    st.markdown("#### 🎯 Detection Results")
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Fruits Detected", num_fruits)
    with col2:
        st.metric("Inference Time", f"{inference_time:.1f} ms")
    
    if detected_fruits:
        st.markdown("**Detected Fruits:**")
        
        for i, fruit in enumerate(detected_fruits):
            with st.container():
                col1, col2, col3 = st.columns([2, 1, 1])
                with col1:
                    fruit_name = fruit.get('fruit_name', 'Unknown')
                    st.markdown(f"**{fruit_name.title()}**")
                with col2:
                    st.markdown(f"Confidence: {fruit.get('confidence', 0):.1%}")
                with col3:
                    bbox = fruit.get("bounding_box", [])
                    if bbox and len(bbox) >= 4:
                        st.markdown(f"Position: ({int(bbox[0])}, {int(bbox[1])})")
                st.divider()


def render_quality_tab(quality_data: Dict[str, Any]) -> None:
    """Render the quality assessment tab."""
    
    if not quality_data:
        st.info("No quality data available")
        return
    
    # 🔧 FIX: Use correct key names from backend
    # Backend returns: grade, score, confidence, freshness, defects
    grade = quality_data.get("grade", "unknown")
    freshness = quality_data.get("freshness", "unknown")
    score = quality_data.get("score", 0.0)
    defects = quality_data.get("defects", [])
    confidence = quality_data.get("confidence", 0.0)
    
    st.markdown("#### 📊 Quality Assessment")
    
    # Quality grade with color coding
    grade_colors = {
        "excellent": "#4CAF50",
        "good": "#8BC34A",
        "fair": "#FFC107",
        "poor": "#FF5722",
        "rotten": "#9E9E9E",
        "unknown": "#666666",
    }
    color = grade_colors.get(grade.lower(), "#666")
    
    st.markdown(f"""
    <div style="background: {color}; padding: 15px; border-radius: 8px; color: white; text-align: center;">
        <h3 style="margin: 0;">{grade.upper()}</h3>
        <p style="margin: 5px 0;">Quality Grade</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Quality Score", f"{score:.1%}")
    with col2:
        freshness_display = freshness.replace("_", " ").title() if freshness else "Unknown"
        st.metric("Freshness", freshness_display)
    with col3:
        st.metric("Defects", len(defects))
    
    # Confidence
    if confidence > 0:
        st.progress(confidence, text=f"Confidence: {confidence:.1%}")
    
    # Defects list
    if defects:
        st.markdown("#### 🚨 Detected Defects")
        for defect in defects[:5]:
            defect_type = defect.get("type", "Unknown")
            severity = defect.get("severity", 0)
            st.warning(f"• {defect_type} (Severity: {severity:.1%})")


def render_shelf_life_tab(shelf_life_data: Dict[str, Any]) -> None:
    """Render the shelf life prediction tab."""
    
    if not shelf_life_data:
        st.info("No shelf life data available")
        return
    
    # 🔧 FIX: Use correct key names from backend
    # Backend returns: estimated_days, confidence, recommendation
    days = shelf_life_data.get("estimated_days", 0.0)
    confidence = shelf_life_data.get("confidence", 0.0)
    recommendation = shelf_life_data.get("recommendation", "")
    
    # Calculate min/max if not provided
    min_days = shelf_life_data.get("min_days", days * 0.7)
    max_days = shelf_life_data.get("max_days", days * 1.3)
    
    st.markdown("#### ⏳ Shelf Life Prediction")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Estimated Days", f"{days:.1f}")
    with col2:
        st.metric("Range", f"{min_days:.1f} - {max_days:.1f}")
    with col3:
        st.metric("Confidence", f"{confidence:.1%}")
    
    if recommendation:
        st.markdown("#### 📦 Storage Recommendation")
        st.info(recommendation)


def render_recommendations_tab(recommendation_data: Dict[str, Any]) -> None:
    """Render the recommendations tab."""
    
    if not recommendation_data:
        st.info("No recommendations available")
        return
    
    # 🔧 FIX: Use correct key names from backend
    # Backend returns: storage, selling, summary, priority, confidence
    storage = recommendation_data.get("storage", {})
    selling = recommendation_data.get("selling", {})
    summary = recommendation_data.get("summary", "")
    priority = recommendation_data.get("priority", "medium")
    confidence = recommendation_data.get("confidence", 0.0)
    
    # Handle storage recommendations if it's a string
    if isinstance(storage, str):
        storage = {"recommendations": [storage]}
    
    st.markdown("#### 💡 Recommendations")
    
    # Priority badge
    priority_colors = {
        "critical": "#D32F2F",
        "high": "#F57C00",
        "medium": "#FFC107",
        "low": "#388E3C",
    }
    color = priority_colors.get(priority.lower(), "#666")
    
    st.markdown(f"""
    <div style="background: {color}; padding: 10px; border-radius: 5px; color: white; text-align: center;">
        <strong>Priority: {priority.upper()}</strong>
    </div>
    """, unsafe_allow_html=True)
    
    if summary:
        st.markdown(f"**Summary:** {summary}")
    
    if confidence > 0:
        st.progress(confidence, text=f"Recommendation Confidence: {confidence:.1%}")
    
    # Storage recommendations
    if isinstance(storage, dict):
        storage_recs = storage.get("recommendations", [])
        if storage_recs:
            st.markdown("#### 🏠 Storage Recommendations")
            for rec in storage_recs:
                st.write(f"• {rec}")
    
    # Selling recommendations
    if isinstance(selling, dict):
        selling_recs = selling.get("recommendations", [])
        if selling_recs:
            st.markdown("#### 💰 Selling Recommendations")
            for rec in selling_recs:
                st.write(f"• {rec}")


def render_report_tab(
    report_data: Dict[str, Any],
    fruit_name: str,
    results: Dict[str, Any],
) -> None:
    """Render the report generation tab."""
    
    st.markdown("#### 📄 Report Generation")
    
    # Report format selection
    report_format = st.selectbox(
        "Report Format",
        AppConfig.REPORT_FORMATS,
        help="Select the output format for the report",
    )
    
    include_explanations = st.checkbox(
        "Include Explanations",
        value=True,
        help="Include AI decision explanations",
    )
    
    include_visualizations = st.checkbox(
        "Include Visualizations",
        value=True,
        help="Include visualizations in the report",
    )
    
    # Generate report button
    if st.button(
        "📊 Generate Report",
        type="primary",
        use_container_width=True,
    ):
        generate_and_download_report(
            fruit_name=fruit_name,
            analysis_data=results,
            format=report_format,
            include_explanations=include_explanations,
            include_visualizations=include_visualizations,
        )


def analyze_fruit_image(fruit_name: Optional[str] = None) -> None:
    """
    Analyze the uploaded fruit image.
    
    Args:
        fruit_name: Optional fruit name hint
    """
    
    # Check if image is uploaded
    if st.session_state.image_bytes is None:
        st.error("Please upload an image first")
        return
    
    # Check backend health
    if not APIService.check_health():
        st.error("Backend service is offline. Please check the server.")
        return
    
    # Update status
    st.session_state.analysis_status = "loading"
    st.session_state.analysis_results = None
    st.session_state.error_message = None
    
    try:
        # Call API
        results = APIService.analyze_fruit(
            image_bytes=st.session_state.image_bytes,
            filename=st.session_state.image_filename or "upload.jpg",
            fruit_name=fruit_name,
            include_quality=st.session_state.include_quality,
            include_shelf_life=st.session_state.include_shelf_life,
            include_recommendations=st.session_state.include_recommendations,
            include_explanations=st.session_state.include_explanations,
        )
        
        if results.get("success", False):
            st.session_state.analysis_results = results
            st.session_state.analysis_status = "success"
            
            # Ensure fruit_name is not None before adding to history
            fruit_name_result = results.get("fruit_name", "Unknown")
            if fruit_name_result is None:
                fruit_name_result = "Unknown"
            
            # Add to history
            history_entry = {
                "timestamp": datetime.now().isoformat(),
                "fruit_name": fruit_name_result,
                "confidence": results.get("confidence", 0.0),
                "filename": st.session_state.image_filename,
            }
            st.session_state.analysis_history.insert(0, history_entry)
            
        else:
            st.session_state.analysis_status = "error"
            st.session_state.error_message = results.get("error", "Analysis failed")
            
    except Exception as e:
        st.session_state.analysis_status = "error"
        st.session_state.error_message = f"Error: {str(e)}"
    
    st.rerun()


def generate_and_download_report(
    fruit_name: str,
    analysis_data: Optional[Dict[str, Any]] = None,
    format: str = "json",
    include_explanations: bool = True,
    include_visualizations: bool = True,
) -> None:
    """
    Generate and download a report.
    
    Args:
        fruit_name: Name of the fruit
        analysis_data: Analysis results
        format: Report format
        include_explanations: Include explanations
        include_visualizations: Include visualizations
    """
    
    with st.spinner("📊 Generating report..."):
        # Generate report
        response = APIService.generate_report(
            fruit_name=fruit_name,
            analysis_data=analysis_data,
            format=format,
            include_explanations=include_explanations,
            include_visualizations=include_visualizations,
        )
        
        if response.get("success", False):
            report_id = response.get("report_id")
            st.session_state.report_id = report_id
            
            # Download report
            st.success(f"✅ Report generated! (ID: {report_id})")
            
            # Create download button
            download_report(
                report_id=report_id,
                format=format,
            )
        else:
            st.error(response.get("error", "Report generation failed"))


def download_report(report_id: str, format: str) -> None:
    """
    Download a report file.
    
    Args:
        report_id: Report ID
        format: Report format
    """
    
    content = APIService.download_report(report_id)
    
    if content:
        st.download_button(
            label=f"📥 Download Report ({format.upper()})",
            data=content,
            file_name=f"fruit_analysis_report_{report_id}.{format}",
            mime=f"application/{format}",
            use_container_width=True,
        )
    else:
        st.error("Failed to download report")


def reset_analysis_state() -> None:
    """Reset the analysis state."""
    st.session_state.analysis_results = None
    st.session_state.analysis_status = "idle"
    st.session_state.error_message = None


def render_history_page() -> None:
    """Render the history page."""
    
    st.markdown("""
    <div style="text-align: center; padding: 10px 0 20px 0;">
        <h1>📜 Analysis History</h1>
        <p style="color: #666;">View your past fruit analyses</p>
    </div>
    """, unsafe_allow_html=True)
    
    history = st.session_state.analysis_history
    
    if not history:
        st.info("No analysis history yet. Upload an image and analyze it!")
        return
    
    # Display history
    for entry in history:
        with st.container():
            col1, col2, col3, col4 = st.columns([2, 2, 2, 1])
            with col1:
                fruit_name = entry.get('fruit_name', 'Unknown')
                if fruit_name is None:
                    fruit_name = 'Unknown'
                st.markdown(f"**🍎 {fruit_name.title()}**")
            with col2:
                st.markdown(f"Confidence: {entry.get('confidence', 0):.1%}")
            with col3:
                st.markdown(f"📁 {entry.get('filename', 'unknown')}")
            with col4:
                st.markdown(entry.get("timestamp", "")[:16])
            st.divider()


def render_settings_page() -> None:
    """Render the settings page."""
    
    st.markdown("""
    <div style="text-align: center; padding: 10px 0 20px 0;">
        <h1>⚙️ Settings</h1>
        <p style="color: #666;">Configure application settings</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### API Configuration")
    api_url = st.text_input(
        "API Base URL",
        value=AppConfig.API_BASE_URL,
        help="URL of the FastAPI backend",
    )
    
    if api_url != AppConfig.API_BASE_URL:
        # Update config
        AppConfig.API_BASE_URL = api_url
        # Update endpoints
        APIEndpoints.HEALTH = f"{api_url}/api/v1/health"
        APIEndpoints.ANALYZE = f"{api_url}/api/v1/analyze"
        APIEndpoints.DETECT = f"{api_url}/api/v1/detect"
        APIEndpoints.FRUITS = f"{api_url}/api/v1/analyze/fruits"
        APIEndpoints.REPORTS_GENERATE = f"{api_url}/api/v1/reports/generate"
        APIEndpoints.REPORTS_DOWNLOAD = f"{api_url}/api/v1/reports/{{report_id}}/download"
        st.success("✅ API configuration updated")
        st.rerun()
    
    st.divider()
    
    st.markdown("### Display Settings")
    theme = st.selectbox(
        "Theme",
        ["Light", "Dark"],
        help="Select application theme",
    )
    
    st.divider()
    
    st.markdown("### Application Info")
    st.markdown(f"**Version:** 1.0.0")
    st.markdown(f"**Build:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    st.markdown(f"**Python Version:** {os.sys.version}")


def render_about_page() -> None:
    """Render the about page."""
    
    st.markdown("""
    <div style="text-align: center; padding: 10px 0 20px 0;">
        <h1>🍎 About FruitSense AI</h1>
        <p style="color: #666;">AI-powered fruit analysis system</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    ### 🎯 What is FruitSense AI?
    
    FruitSense AI is an intelligent system that uses artificial intelligence to analyze fruit images.
    It provides comprehensive analysis including:
    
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
    
    ### 📚 How It Works
    
    1. Upload a fruit image
    2. AI analyzes the image
    3. Results displayed instantly
    4. Download comprehensive reports
    
    ### 🔒 Privacy
    
    All images are processed locally or on your secure server.
    No data is sent to external services unless configured.
    
    ### 📄 License
    
    MIT License - Free for personal and commercial use.
    """)

# ============================================================
# Main Application
# ============================================================

def main() -> None:
    """Main application entry point."""
    
    # Initialize session state
    init_session_state()
    
    # Render sidebar
    render_sidebar()
    
    # Render current page
    page = st.session_state.current_page
    
    if page == "Analyze":
        render_analyze_page()
    elif page == "History":
        render_history_page()
    elif page == "Settings":
        render_settings_page()
    elif page == "About":
        render_about_page()


if __name__ == "__main__":
    main()