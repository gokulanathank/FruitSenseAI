"""
FruitSense AI - Report Viewer Component

This module provides a professional, interactive report viewer component
for displaying AI-generated analysis reports in multiple formats.

Author: FruitSense AI Team
Version: 1.0.0
"""

import streamlit as st
from typing import Optional, Dict, Any, Union, List, Callable
from datetime import datetime
import json
import base64
import re
from pathlib import Path
import markdown
from enum import Enum

# ============================================================
# Enums and Constants
# ============================================================

class ReportFormat(str, Enum):
    """Supported report formats."""
    MARKDOWN = "markdown"
    HTML = "html"
    JSON = "json"
    TEXT = "text"
    
    @property
    def display_name(self) -> str:
        """Get display name for the format."""
        names = {
            "markdown": "📝 Markdown",
            "html": "🌐 HTML",
            "json": "📊 JSON",
            "text": "📄 Text",
        }
        return names.get(self.value, self.value.title())
    
    @property
    def file_extension(self) -> str:
        """Get file extension for the format."""
        extensions = {
            "markdown": "md",
            "html": "html",
            "json": "json",
            "text": "txt",
        }
        return extensions.get(self.value, "txt")
    
    @property
    def mime_type(self) -> str:
        """Get MIME type for the format."""
        mime_types = {
            "markdown": "text/markdown",
            "html": "text/html",
            "json": "application/json",
            "text": "text/plain",
        }
        return mime_types.get(self.value, "text/plain")


class ReportViewerConfig:
    """Configuration for the report viewer component."""
    
    # Display limits
    MAX_PREVIEW_LENGTH = 5000
    MAX_TABS = 5
    
    # Default settings
    DEFAULT_FORMAT = ReportFormat.HTML
    DEFAULT_EXPANDED = True
    
    # Export options
    EXPORT_FORMATS = [ReportFormat.MARKDOWN, ReportFormat.HTML, ReportFormat.JSON, ReportFormat.TEXT]
    
    # Styling
    HTML_THEME = "light"
    CODE_HIGHLIGHT = True


# ============================================================
# Data Models
# ============================================================

class ReportData:
    """
    Data container for report information.
    
    This class aggregates all data needed to render a report viewer.
    """
    
    def __init__(
        self,
        content: Union[str, Dict[str, Any]],
        title: str = "Analysis Report",
        format: Union[ReportFormat, str] = ReportFormat.HTML,
        metadata: Optional[Dict[str, Any]] = None,
        report_id: Optional[str] = None,
        fruit_name: Optional[str] = None,
        generated_at: Optional[datetime] = None,
    ) -> None:
        """
        Initialize ReportData.
        
        Args:
            content: Report content (string or JSON)
            title: Report title
            format: Report format
            metadata: Report metadata
            report_id: Unique report identifier
            fruit_name: Name of the analyzed fruit
            generated_at: Report generation timestamp
        """
        self.content = content
        self.title = title
        self.format = format if isinstance(format, ReportFormat) else ReportFormat(format)
        self.metadata = metadata or {}
        self.report_id = report_id or f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.fruit_name = fruit_name
        self.generated_at = generated_at or datetime.now()
    
    @classmethod
    def from_api_response(cls, response: Dict[str, Any]) -> "ReportData":
        """
        Create ReportData from an API response.
        
        Args:
            response: API response dictionary
            
        Returns:
            ReportData: Populated report data
        """
        data = response.get("data", {})
        report_data = data.get("report", {})
        
        # Determine content based on format
        content = report_data.get("content", response.get("content", ""))
        format_str = report_data.get("format", response.get("format", "html"))
        
        return cls(
            content=content,
            title=report_data.get("title", "Analysis Report"),
            format=format_str,
            metadata=report_data.get("metadata", {}),
            report_id=report_data.get("report_id", response.get("report_id")),
            fruit_name=data.get("fruit_name", response.get("fruit_name")),
            generated_at=datetime.now(),
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "report_id": self.report_id,
            "title": self.title,
            "fruit_name": self.fruit_name,
            "format": self.format.value,
            "content": self.content,
            "metadata": self.metadata,
            "generated_at": self.generated_at.isoformat(),
        }
    
    def get_content_preview(self, max_length: int = 500) -> str:
        """
        Get a preview of the report content.
        
        Args:
            max_length: Maximum preview length
            
        Returns:
            str: Content preview
        """
        content_str = str(self.content)
        if len(content_str) <= max_length:
            return content_str
        return content_str[:max_length] + "..."


# ============================================================
# Report Viewer Component
# ============================================================

class ReportViewer:
    """
    Professional report viewer component for Streamlit.
    
    This class renders an interactive report viewer with support for
    multiple formats, export options, and metadata display.
    
    Example:
        >>> report_data = ReportData(
        ...     content="<h1>Analysis Report</h1><p>Fruit: Apple</p>",
        ...     title="Apple Analysis",
        ...     format=ReportFormat.HTML,
        ... )
        >>> viewer = ReportViewer()
        >>> viewer.render(report_data)
    """
    
    def __init__(self, config: Optional[ReportViewerConfig] = None) -> None:
        """
        Initialize the report viewer component.
        
        Args:
            config: Optional configuration override
        """
        self._config = config or ReportViewerConfig()
        self._format_handlers = {
            ReportFormat.MARKDOWN: self._render_markdown,
            ReportFormat.HTML: self._render_html,
            ReportFormat.JSON: self._render_json,
            ReportFormat.TEXT: self._render_text,
        }
    
    def render(
        self,
        report: ReportData,
        show_metadata: bool = True,
        show_export: bool = True,
        expanded: bool = True,
        key: Optional[str] = None,
    ) -> None:
        """
        Render the report viewer.
        
        Args:
            report: Report data
            show_metadata: Whether to show metadata section
            show_export: Whether to show export options
            expanded: Whether the viewer starts expanded
            key: Optional unique key for the viewer
        """
        try:
            viewer_key = key or f"report_viewer_{report.report_id}"
            
            # Render report header
            self._render_header(report)
            
            # Render report content
            with st.expander("📄 View Report", expanded=expanded):
                self._render_content(report)
            
            # Render metadata
            if show_metadata and report.metadata:
                with st.expander("📋 Report Metadata", expanded=False):
                    self._render_metadata(report)
            
            # Render export options
            if show_export:
                with st.expander("📥 Export Options", expanded=False):
                    self._render_export_options(report)
            
        except Exception as e:
            st.error(f"Failed to render report viewer: {str(e)}")
    
    def _render_header(self, report: ReportData) -> None:
        """
        Render the report header.
        
        Args:
            report: Report data
        """
        # Create header HTML
        header_html = f"""
        <div style="
            padding: 20px;
            background: linear-gradient(135deg, #f8f9fa 0%, #ffffff 100%);
            border-radius: 12px;
            border-left: 4px solid #2E7D32;
            margin-bottom: 16px;
        ">
            <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;">
                <div>
                    <h2 style="margin: 0; font-size: 1.5em; color: #1a1a2e;">
                        📄 {report.title}
                    </h2>
                    {f'<p style="margin: 4px 0 0 0; color: #666; font-size: 0.9em;">🍎 {report.fruit_name.title()}</p>' if report.fruit_name else ''}
                </div>
                <div style="text-align: right;">
                    <span style="
                        background: #E8F5E9;
                        color: #2E7D32;
                        padding: 4px 12px;
                        border-radius: 20px;
                        font-size: 0.8em;
                        font-weight: 600;
                    ">
                        {report.format.display_name}
                    </span>
                    <div style="font-size: 0.75em; color: #999; margin-top: 4px;">
                        ID: {report.report_id[:8]}...
                    </div>
                </div>
            </div>
        </div>
        """
        
        st.markdown(header_html, unsafe_allow_html=True)
    
    def _render_content(self, report: ReportData) -> None:
        """
        Render the report content based on format.
        
        Args:
            report: Report data
        """
        # Get the appropriate renderer
        renderer = self._format_handlers.get(report.format)
        
        if renderer:
            renderer(report)
        else:
            # Fallback to text rendering
            self._render_text(report)
    
    def _render_markdown(self, report: ReportData) -> None:
        """
        Render markdown content.
        
        Args:
            report: Report data
        """
        content = str(report.content)
        
        # Convert markdown to HTML for rich rendering
        try:
            html_content = markdown.markdown(
                content,
                extensions=[
                    'extra',
                    'codehilite',
                    'tables',
                    'fenced_code',
                    'sane_lists',
                ],
                output_format='html',
            )
            st.markdown(html_content, unsafe_allow_html=True)
        except Exception:
            # Fallback to raw markdown
            st.markdown(content)
        
        # Show raw markdown option
        with st.expander("📝 View Raw Markdown", expanded=False):
            st.code(content, language="markdown")
    
    def _render_html(self, report: ReportData) -> None:
        """
        Render HTML content.
        
        Args:
            report: Report data
        """
        content = str(report.content)
        
        # Clean and render HTML
        try:
            # Basic security: remove scripts and potentially dangerous tags
            content = self._sanitize_html(content)
            
            # Render with safe styling
            st.markdown(
                f"""
                <div style="
                    padding: 20px;
                    background: white;
                    border-radius: 8px;
                    border: 1px solid #e0e0e0;
                    max-height: 600px;
                    overflow-y: auto;
                ">
                    {content}
                </div>
                """,
                unsafe_allow_html=True,
            )
        except Exception as e:
            st.warning(f"Unable to render HTML content: {e}")
            st.code(content, language="html")
    
    def _render_json(self, report: ReportData) -> None:
        """
        Render JSON content.
        
        Args:
            report: Report data
        """
        content = report.content
        
        # Format JSON for display
        if isinstance(content, str):
            try:
                content = json.loads(content)
            except json.JSONDecodeError:
                pass
        
        # Display formatted JSON
        if isinstance(content, dict):
            st.json(content)
        else:
            st.code(str(content), language="json")
        
        # Show raw JSON option
        with st.expander("📝 View Raw JSON", expanded=False):
            json_str = json.dumps(content, indent=2, default=str) if isinstance(content, dict) else str(content)
            st.code(json_str, language="json")
    
    def _render_text(self, report: ReportData) -> None:
        """
        Render text content.
        
        Args:
            report: Report data
        """
        content = str(report.content)
        
        # Display text
        st.markdown(f"""
        <div style="
            padding: 20px;
            background: #f8f9fa;
            border-radius: 8px;
            border: 1px solid #e0e0e0;
            font-family: 'Courier New', monospace;
            white-space: pre-wrap;
            max-height: 500px;
            overflow-y: auto;
        ">
            {content}
        </div>
        """, unsafe_allow_html=True)
    
    def _render_metadata(self, report: ReportData) -> None:
        """
        Render report metadata.
        
        Args:
            report: Report data
        """
        metadata = report.metadata.copy()
        
        # Add standard metadata fields
        metadata.update({
            "Report ID": report.report_id,
            "Format": report.format.display_name,
            "Generated": report.generated_at.strftime('%Y-%m-%d %H:%M:%S'),
        })
        
        if report.fruit_name:
            metadata["Fruit"] = report.fruit_name.title()
        
        # Create two columns for metadata
        items = list(metadata.items())
        cols = st.columns(min(2, len(items)))
        
        for i, (key, value) in enumerate(items):
            with cols[i % 2]:
                if isinstance(value, (dict, list)):
                    st.caption(f"**{key}:**")
                    st.json(value)
                else:
                    st.caption(f"**{key}:** {value}")
    
    def _render_export_options(self, report: ReportData) -> None:
        """
        Render export options.
        
        Args:
            report: Report data
        """
        st.markdown("#### Export Report")
        
        # Format selection
        col1, col2 = st.columns([3, 1])
        
        with col1:
            export_format = st.selectbox(
                "Select format",
                options=self._config.EXPORT_FORMATS,
                format_func=lambda x: x.display_name,
                key=f"export_format_{report.report_id}",
            )
        
        with col2:
            # Export button
            export_key = f"export_btn_{report.report_id}_{export_format.value}"
            if st.button("📥 Download", key=export_key, use_container_width=True):
                self._export_report(report, export_format)
        
        # Additional export options
        st.caption(f"Report ID: {report.report_id}")
        st.caption(f"Size: {len(str(report.content))} characters")
    
    def _export_report(self, report: ReportData, format: ReportFormat) -> None:
        """
        Export report in the specified format.
        
        Args:
            report: Report data
            format: Target format
        """
        try:
            # Convert content to target format
            content = self._convert_report_content(report, format)
            
            # Generate filename
            filename = f"{report.fruit_name or 'report'}_{report.report_id[:8]}.{format.file_extension}"
            
            # Create download button
            if format == ReportFormat.JSON:
                content = json.dumps(content, indent=2, default=str)
            elif isinstance(content, (dict, list)):
                content = json.dumps(content, indent=2, default=str)
            else:
                content = str(content)
            
            # Use Streamlit's download button
            st.download_button(
                label=f"📥 Download {format.display_name}",
                data=content.encode('utf-8'),
                file_name=filename,
                mime=format.mime_type,
                key=f"download_{report.report_id}_{format.value}",
                use_container_width=True,
            )
            
            st.success(f"✅ Report ready for download: {filename}")
            
        except Exception as e:
            st.error(f"Failed to export report: {str(e)}")
    
    def _convert_report_content(self, report: ReportData, target_format: ReportFormat) -> Any:
        """
        Convert report content to target format.
        
        Args:
            report: Report data
            target_format: Target format
            
        Returns:
            Any: Converted content
        """
        content = report.content
        
        # If target format matches current format, return as is
        if report.format == target_format:
            return content
        
        # Convert from current format to target
        if report.format == ReportFormat.JSON:
            # Convert JSON to other formats
            if target_format == ReportFormat.MARKDOWN:
                return self._json_to_markdown(content)
            elif target_format == ReportFormat.HTML:
                return self._json_to_html(content)
            elif target_format == ReportFormat.TEXT:
                return self._json_to_text(content)
        
        elif report.format in [ReportFormat.MARKDOWN, ReportFormat.HTML, ReportFormat.TEXT]:
            # Convert text-based formats
            content_str = str(content)
            
            if target_format == ReportFormat.JSON:
                try:
                    # Try to parse as JSON
                    return json.loads(content_str)
                except json.JSONDecodeError:
                    # Wrap in JSON
                    return {"report": content_str, "format": report.format.value}
            elif target_format == ReportFormat.MARKDOWN:
                # Convert HTML to Markdown (basic)
                if report.format == ReportFormat.HTML:
                    return self._html_to_markdown(content_str)
                return content_str
            elif target_format == ReportFormat.HTML:
                # Convert Markdown to HTML
                if report.format == ReportFormat.MARKDOWN:
                    try:
                        return markdown.markdown(content_str, extensions=['extra'])
                    except:
                        return f"<pre>{content_str}</pre>"
                return content_str
            elif target_format == ReportFormat.TEXT:
                # Convert HTML or Markdown to plain text
                if report.format == ReportFormat.HTML:
                    return self._html_to_text(content_str)
                elif report.format == ReportFormat.MARKDOWN:
                    return self._markdown_to_text(content_str)
                return content_str
        
        # Fallback: return as string
        return str(content)
    
    def _sanitize_html(self, html: str) -> str:
        """
        Sanitize HTML content for safe rendering.
        
        Args:
            html: Raw HTML string
            
        Returns:
            str: Sanitized HTML
        """
        # Remove script tags
        html = re.sub(r'<script.*?</script>', '', html, flags=re.DOTALL)
        
        # Remove on* event attributes
        html = re.sub(r'\s+on\w+="[^"]*"', '', html)
        html = re.sub(r"\s+on\w+='[^']*'", '', html)
        
        # Remove dangerous attributes
        html = re.sub(r'\s+src="javascript:[^"]*"', '', html)
        html = re.sub(r"\s+src='javascript:[^']*'", '', html)
        
        # Limit to safe HTML elements
        allowed_tags = [
            'h1', 'h2', 'h3', 'h4', 'h5', 'h6',
            'p', 'div', 'span', 'br', 'hr',
            'ul', 'ol', 'li',
            'table', 'thead', 'tbody', 'tr', 'td', 'th',
            'strong', 'em', 'b', 'i', 'u', 'strike', 'del',
            'blockquote', 'pre', 'code',
            'img', 'a', 'button',
        ]
        
        # Simple tag filter
        for tag in re.findall(r'<(\w+)', html):
            if tag.lower() not in allowed_tags:
                html = re.sub(f'<{tag}[^>]*>', '', html, flags=re.DOTALL)
                html = re.sub(f'</{tag}>', '', html, flags=re.DOTALL)
        
        return html
    
    def _json_to_markdown(self, json_data: Any) -> str:
        """Convert JSON data to markdown."""
        if isinstance(json_data, dict):
            lines = []
            for key, value in json_data.items():
                if isinstance(value, dict):
                    lines.append(f"## {key}")
                    lines.append(self._json_to_markdown(value))
                elif isinstance(value, list):
                    lines.append(f"### {key}")
                    for item in value:
                        lines.append(f"- {item}")
                else:
                    lines.append(f"**{key}:** {value}")
            return "\n".join(lines)
        elif isinstance(json_data, list):
            return "\n".join(f"- {item}" for item in json_data)
        else:
            return str(json_data)
    
    def _json_to_html(self, json_data: Any) -> str:
        """Convert JSON data to HTML."""
        if isinstance(json_data, dict):
            html = "<div style='padding: 10px;'>"
            for key, value in json_data.items():
                html += f"<h3>{key}</h3>"
                if isinstance(value, dict):
                    html += self._json_to_html(value)
                elif isinstance(value, list):
                    html += "<ul>"
                    for item in value:
                        html += f"<li>{item}</li>"
                    html += "</ul>"
                else:
                    html += f"<p>{value}</p>"
            html += "</div>"
            return html
        elif isinstance(json_data, list):
            html = "<ul>"
            for item in json_data:
                html += f"<li>{item}</li>"
            html += "</ul>"
            return html
        else:
            return f"<p>{json_data}</p>"
    
    def _json_to_text(self, json_data: Any) -> str:
        """Convert JSON data to plain text."""
        if isinstance(json_data, dict):
            lines = []
            for key, value in json_data.items():
                if isinstance(value, dict):
                    lines.append(f"{key}:")
                    lines.append(self._json_to_text(value))
                elif isinstance(value, list):
                    lines.append(f"{key}:")
                    for item in value:
                        lines.append(f"  - {item}")
                else:
                    lines.append(f"{key}: {value}")
            return "\n".join(lines)
        elif isinstance(json_data, list):
            return "\n".join(f"- {item}" for item in json_data)
        else:
            return str(json_data)
    
    def _html_to_markdown(self, html: str) -> str:
        """Convert HTML to markdown (basic)."""
        # Remove HTML tags
        text = re.sub(r'<[^>]+>', '', html)
        # Clean up whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    def _html_to_text(self, html: str) -> str:
        """Convert HTML to plain text."""
        # Remove HTML tags
        text = re.sub(r'<[^>]+>', '', html)
        # Decode HTML entities
        text = re.sub(r'&nbsp;', ' ', text)
        text = re.sub(r'&lt;', '<', text)
        text = re.sub(r'&gt;', '>', text)
        text = re.sub(r'&amp;', '&', text)
        # Clean up whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    def _markdown_to_text(self, md: str) -> str:
        """Convert markdown to plain text."""
        # Remove markdown formatting
        text = re.sub(r'#{1,6}\s+', '', md)  # Headers
        text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)  # Bold
        text = re.sub(r'\*([^*]+)\*', r'\1', text)  # Italic
        text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)  # Links
        text = re.sub(r'`([^`]+)`', r'\1', text)  # Code
        text = re.sub(r'^\s*[-*+]\s+', '• ', text, flags=re.MULTILINE)  # Lists
        text = re.sub(r'\n\s*\n', '\n\n', text)  # Clean up whitespace
        return text.strip()


# ============================================================
# Convenience Functions
# ============================================================

def render_report_viewer(
    report: Union[ReportData, Dict[str, Any]],
    show_metadata: bool = True,
    show_export: bool = True,
    expanded: bool = True,
    key: Optional[str] = None,
) -> None:
    """
    Convenience function to render a report viewer.
    
    Args:
        report: ReportData or API response dictionary
        show_metadata: Whether to show metadata section
        show_export: Whether to show export options
        expanded: Whether the viewer starts expanded
        key: Optional unique key for the viewer
    """
    if isinstance(report, dict):
        report = ReportData.from_api_response(report)
    
    viewer = ReportViewer()
    viewer.render(
        report=report,
        show_metadata=show_metadata,
        show_export=show_export,
        expanded=expanded,
        key=key,
    )


def create_report_data_from_content(
    content: Union[str, Dict[str, Any]],
    title: str = "Analysis Report",
    format: str = "html",
    metadata: Optional[Dict[str, Any]] = None,
    **kwargs,
) -> ReportData:
    """
    Create ReportData from content.
    
    Args:
        content: Report content
        title: Report title
        format: Report format
        metadata: Report metadata
        **kwargs: Additional fields
        
    Returns:
        ReportData: Populated report data
    """
    return ReportData(
        content=content,
        title=title,
        format=format,
        metadata=metadata or {},
        **kwargs,
    )


# ============================================================
# Component Registration
# ============================================================

__all__ = [
    "ReportViewer",
    "ReportViewerConfig",
    "ReportData",
    "ReportFormat",
    "render_report_viewer",
    "create_report_data_from_content",
]



