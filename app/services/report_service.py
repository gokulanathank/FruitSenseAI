"""
FruitSense AI - Report Service Module

This service provides comprehensive report generation and management capabilities
for the FruitSense AI system, supporting multiple output formats including
JSON, HTML, Markdown, and PDF.
"""

import asyncio
from typing import Any, Dict, List, Optional, Union
from pathlib import Path
import json
import hashlib
import base64
from datetime import datetime, timedelta
import io
from loguru import logger
from pydantic import BaseModel, Field, validator

# Optional imports with fallbacks
try:
    import markdown
    MARKDOWN_AVAILABLE = True
except ImportError:
    MARKDOWN_AVAILABLE = False

try:
    from jinja2 import Environment, FileSystemLoader, Template, TemplateNotFound
    JINJA_AVAILABLE = True
except ImportError:
    JINJA_AVAILABLE = False

try:
    from weasyprint import HTML
    WEASYPRINT_AVAILABLE = True
except (ImportError, OSError):
    HTML = None
    WEASYPRINT_AVAILABLE = False


class ReportConfig(BaseModel):
    """Configuration for report service."""
    
    report_dir: Path = Field(Path("reports"), description="Report storage directory")
    default_format: str = Field("json", description="Default report format")
    include_timestamps: bool = Field(True, description="Include timestamps in reports")
    include_metadata: bool = Field(True, description="Include metadata in reports")
    max_report_size_mb: int = Field(10, description="Maximum report size in MB")
    template_dir: Optional[Path] = Field(None, description="Custom template directory")
    cache_enabled: bool = Field(True, description="Enable report caching")
    cache_ttl_seconds: int = Field(3600, description="Cache TTL in seconds")
    max_cache_size: int = Field(100, description="Maximum cached reports")
    auto_archive_days: int = Field(30, description="Days before auto-archiving")
    
    @validator("default_format")
    def validate_format(cls, v: str) -> str:
        """Validate that the default format is supported."""
        valid_formats = ["json", "html", "markdown", "pdf"]
        if v not in valid_formats:
            raise ValueError(f"Unsupported format: {v}. Must be one of {valid_formats}")
        return v
    
    class Config:
        arbitrary_types_allowed = True


class ReportData(BaseModel):
    """Model for report data."""
    
    id: str = Field(..., description="Report ID")
    title: str = Field(..., description="Report title")
    content: Any = Field(..., description="Report content")
    format: str = Field(..., description="Report format")
    created_at: datetime = Field(default_factory=datetime.now, description="Creation timestamp")
    updated_at: datetime = Field(default_factory=datetime.now, description="Last update timestamp")
    version: str = Field("1.0.0", description="Report version")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Report metadata")
    size_bytes: int = Field(0, description="Report size in bytes")
    checksum: Optional[str] = Field(None, description="Report checksum")
    archived: bool = Field(False, description="Whether report is archived")
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat(),
            Path: lambda v: str(v),
        }


class ReportSummary(BaseModel):
    """Summary information for a report."""
    
    id: str = Field(..., description="Report ID")
    title: str = Field(..., description="Report title")
    format: str = Field(..., description="Report format")
    created_at: datetime = Field(..., description="Creation timestamp")
    size_bytes: int = Field(..., description="Report size in bytes")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Report metadata")
    archived: bool = Field(False, description="Whether report is archived")


class ReportService:
    """
    Service for report generation and management.
    
    This service handles generating, storing, retrieving, and managing reports
    in various formats for the FruitSense AI system.
    """
    
    def __init__(self, config: Optional[Union[Dict[str, Any], ReportConfig]] = None) -> None:
        """
        Initialize the report service.
        
        Args:
            config: Optional configuration dictionary or ReportConfig
        """
        if isinstance(config, dict):
            self._config = ReportConfig(**config)
        elif config is None:
            self._config = ReportConfig()
        else:
            self._config = config
        
        # Create report directories
        self._config.report_dir.mkdir(parents=True, exist_ok=True)
        
        # Create format-specific directories
        for fmt in ["json", "html", "markdown", "pdf"]:
            (self._config.report_dir / fmt).mkdir(parents=True, exist_ok=True)
        
        # Initialize template engine if available
        self._template_env = None
        if JINJA_AVAILABLE:
            template_dir = self._config.template_dir or Path("templates/reports")
            if template_dir.exists():
                self._template_env = Environment(
                    loader=FileSystemLoader(str(template_dir)),
                    autoescape=True,
                    trim_blocks=True,
                    lstrip_blocks=True,
                )
                logger.info("Template engine initialized")
        
        # Report cache
        self._cache: Dict[str, tuple[ReportData, datetime]] = {}
        self._cache_hits = 0
        self._cache_misses = 0
        
        # Report index
        self._index: Dict[str, ReportSummary] = {}
        self._load_index()
        
        # Statistics
        self._stats = {
            "total_reports_generated": 0,
            "total_reports_loaded": 0,
            "total_reports_deleted": 0,
            "total_reports_exported": 0,
            "total_errors": 0,
            "average_generation_ms": 0.0,
            "total_storage_mb": 0.0,
        }
        
        logger.info(
            f"ReportService initialized with base directory: {self._config.report_dir}"
        )
    
    def _load_index(self) -> None:
        """Load the report index from disk."""
        index_path = self._config.report_dir / "report_index.json"
        
        if index_path.exists():
            try:
                with open(index_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                for key, value in data.items():
                    # Convert datetime strings back to datetime
                    value["created_at"] = datetime.fromisoformat(value["created_at"])
                    self._index[key] = ReportSummary(**value)
                
                logger.info(f"Loaded {len(self._index)} reports from index")
                
            except Exception as e:
                logger.error(f"Failed to load report index: {e}")
                self._index = {}
    
    def _save_index(self) -> None:
        """Save the report index to disk."""
        try:
            index_path = self._config.report_dir / "report_index.json"
            
            # Convert to serializable format
            data = {}
            for key, value in self._index.items():
                data[key] = {
                    "id": value.id,
                    "title": value.title,
                    "format": value.format,
                    "created_at": value.created_at.isoformat(),
                    "size_bytes": value.size_bytes,
                    "metadata": value.metadata,
                    "archived": value.archived,
                }
            
            with open(index_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2)
                
        except Exception as e:
            logger.error(f"Failed to save report index: {e}")
    
    async def generate_report(
        self,
        title: str,
        content: Dict[str, Any],
        format: str = "json",
        metadata: Optional[Dict[str, Any]] = None,
        template_name: Optional[str] = None,
        save_to_disk: bool = True
    ) -> ReportData:
        """
        Generate a report from content.
        
        Args:
            title: Report title
            content: Report content data
            format: Output format (json, html, markdown, pdf)
            metadata: Optional report metadata
            template_name: Optional template name for HTML
            save_to_disk: Whether to save report to disk
            
        Returns:
            ReportData: Generated report data
            
        Raises:
            ValueError: If generation fails
        """
        start_time = datetime.now()
        self._stats["total_reports_generated"] += 1
        
        try:
            # Validate content
            if not content:
                raise ValueError("Report content cannot be empty")
            
            # Validate format
            format = format.lower()
            if format not in ["json", "html", "markdown", "pdf"]:
                raise ValueError(f"Unsupported format: {format}")
            
            # Generate report ID
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            content_hash = hashlib.md5(
                f"{title}{json.dumps(content, sort_keys=True)}".encode()
            ).hexdigest()[:8]
            report_id = f"{timestamp}_{content_hash}"
            
            # Format content
            formatted_content = await self._format_content(
                content, format, template_name
            )
            
            # Calculate size and checksum
            content_str = str(formatted_content)
            size_bytes = len(content_str.encode('utf-8'))
            checksum = hashlib.md5(content_str.encode('utf-8')).hexdigest()
            
            # Create report data
            report_data = ReportData(
                id=report_id,
                title=title,
                content=formatted_content,
                format=format,
                metadata=metadata or {},
                created_at=datetime.now(),
                updated_at=datetime.now(),
                size_bytes=size_bytes,
                checksum=checksum,
            )
            
            # Add additional metadata
            if self._config.include_metadata:
                report_data.metadata.update({
                    "generated_at": datetime.now().isoformat(),
                    "content_size": size_bytes,
                    "format_version": "1.0.0",
                    "generator": "FruitSense AI",
                })
            
            # Save to disk if requested
            if save_to_disk:
                await self._save_report(report_data)
            
            # Update index
            self._update_index(report_data)
            
            # Update cache
            if self._config.cache_enabled:
                self._add_to_cache(report_id, report_data)
            
            # Update statistics
            elapsed_ms = (datetime.now() - start_time).total_seconds() * 1000
            self._update_stats(elapsed_ms, True)
            
            logger.info(f"Generated report: {title} ({report_id}) in {format} format")
            
            return report_data
            
        except Exception as e:
            self._stats["total_errors"] += 1
            elapsed_ms = (datetime.now() - start_time).total_seconds() * 1000
            self._update_stats(elapsed_ms, False)
            logger.error(f"Report generation failed: {e}")
            raise ValueError(f"Report generation failed: {e}")
    
    async def _format_content(
        self,
        content: Dict[str, Any],
        format: str,
        template_name: Optional[str] = None
    ) -> Any:
        """
        Format content for the specified format.
        
        Args:
            content: Raw content
            format: Output format
            template_name: Template name for HTML/PDF
            
        Returns:
            Any: Formatted content
            
        Raises:
            ValueError: If formatting fails
        """
        format = format.lower()
        
        if format == "json":
            return content
        
        elif format == "html":
            return await self._format_html(content, template_name)
        
        elif format == "markdown":
            return await self._format_markdown(content)
        
        elif format == "pdf":
            return await self._format_pdf(content, template_name)
        
        else:
            raise ValueError(f"Unsupported format: {format}")
    
    async def _format_html(
        self,
        content: Dict[str, Any],
        template_name: Optional[str] = None
    ) -> str:
        """
        Format content as HTML.
        
        Args:
            content: Content data
            template_name: Template name
            
        Returns:
            str: HTML content
        """
        # Try to use template if available
        if self._template_env and template_name:
            try:
                template = self._template_env.get_template(template_name)
                return template.render(**content)
            except TemplateNotFound:
                logger.warning(f"Template not found: {template_name}")
            except Exception as e:
                logger.warning(f"Template rendering failed: {e}")
        
        # Fallback HTML generation
        html = self._generate_html(content)
        return html
    
    def _generate_html(self, content: Dict[str, Any]) -> str:
        """
        Generate HTML from content.
        
        Args:
            content: Content data
            
        Returns:
            str: HTML
        """
        # Extract key values for summary
        fruit_name = content.get("fruit_name", "Unknown Fruit")
        quality_grade = content.get("quality_grade", "N/A")
        freshness_level = content.get("freshness_level", "N/A")
        quality_score = content.get("quality_score", 0.0)
        shelf_life = content.get("estimated_shelf_life_days", 0)
        
        # Determine badge class
        if quality_grade.lower() in ["excellent", "good"]:
            badge_class = "badge-good"
        elif quality_grade.lower() in ["fair"]:
            badge_class = "badge-fair"
        elif quality_grade.lower() in ["poor", "rotten"]:
            badge_class = "badge-poor"
        else:
            badge_class = "badge-unknown"
        
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>FruitSense AI Report - {fruit_name}</title>
            <style>
                * {{ margin: 0; padding: 0; box-sizing: border-box; }}
                body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 0; padding: 40px; background: #f0f2f5; }}
                .container {{ max-width: 1200px; margin: 0 auto; background: white; padding: 40px; border-radius: 12px; box-shadow: 0 2px 12px rgba(0,0,0,0.1); }}
                
                .header {{ border-bottom: 3px solid #2E7D32; padding-bottom: 20px; margin-bottom: 30px; display: flex; justify-content: space-between; align-items: center; }}
                .header h1 {{ color: #1B5E20; margin: 0; font-size: 28px; }}
                .header .timestamp {{ color: #666; font-size: 0.9em; }}
                
                .summary {{ background: #E8F5E9; padding: 20px; border-radius: 8px; margin-bottom: 30px; }}
                .summary-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; }}
                .metric {{ background: white; padding: 15px; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
                .metric .label {{ color: #666; font-size: 0.85em; text-transform: uppercase; }}
                .metric .value {{ font-size: 1.8em; font-weight: bold; color: #2E7D32; margin-top: 5px; }}
                
                .badge {{ display: inline-block; padding: 4px 12px; border-radius: 4px; font-size: 0.85em; font-weight: 600; }}
                .badge-good {{ background: #4CAF50; color: white; }}
                .badge-fair {{ background: #FFC107; color: black; }}
                .badge-poor {{ background: #FF5722; color: white; }}
                .badge-unknown {{ background: #9E9E9E; color: white; }}
                .badge-excellent {{ background: #2196F3; color: white; }}
                
                .section {{ margin: 30px 0; padding: 20px; background: #f8f9fa; border-radius: 8px; }}
                .section h2 {{ color: #333; border-bottom: 2px solid #e0e0e0; padding-bottom: 10px; margin-bottom: 15px; }}
                
                .recommendations {{ background: #E3F2FD; padding: 20px; border-radius: 8px; margin: 20px 0; }}
                .recommendations ul {{ margin: 10px 0; padding-left: 20px; }}
                .recommendations li {{ margin: 8px 0; }}
                
                .priority-high {{ color: #D32F2F; font-weight: bold; }}
                .priority-medium {{ color: #F57C00; font-weight: bold; }}
                .priority-low {{ color: #388E3C; font-weight: bold; }}
                
                .explanations {{ background: #FFF3E0; padding: 20px; border-radius: 8px; margin: 20px 0; }}
                .explanation {{ margin: 10px 0; padding: 10px; background: white; border-left: 4px solid #FF9800; border-radius: 4px; }}
                
                .footer {{ margin-top: 40px; padding-top: 20px; border-top: 2px solid #e0e0e0; color: #666; font-size: 0.9em; display: flex; justify-content: space-between; }}
                .footer .version {{ color: #999; }}
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <div>
                        <h1>🍎 FruitSense AI Report</h1>
                        <div style="margin-top: 5px; color: #666;">
                            {fruit_name.title()} Analysis Report
                        </div>
                    </div>
                    <div class="timestamp">
                        Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
                    </div>
                </div>
                
                <div class="summary">
                    <div class="summary-grid">
                        <div class="metric">
                            <div class="label">Quality Grade</div>
                            <div class="value">
                                <span class="badge {badge_class}">{quality_grade.upper()}</span>
                            </div>
                        </div>
                        <div class="metric">
                            <div class="label">Freshness Level</div>
                            <div class="value">{freshness_level.upper()}</div>
                        </div>
                        <div class="metric">
                            <div class="label">Quality Score</div>
                            <div class="value">{quality_score:.1%}</div>
                        </div>
                        <div class="metric">
                            <div class="label">Shelf Life</div>
                            <div class="value">{shelf_life} days</div>
                        </div>
                    </div>
                </div>
                
                <div id="sections">
        """
        
        # Add sections
        for key, value in content.items():
            if isinstance(value, dict) and key not in ["fruit_name", "quality_grade", "freshness_level", "quality_score", "estimated_shelf_life_days"]:
                html += f'<div class="section">'
                html += f'<h2>{key.replace("_", " ").title()}</h2>'
                html += self._dict_to_html(value)
                html += '</div>'
        
        html += """
                </div>
                
                <div class="footer">
                    <span>FruitSense AI v1.0</span>
                    <span class="version">Report ID: {report_id}</span>
                </div>
            </div>
        </body>
        </html>
        """
        
        return html
    
    def _dict_to_html(self, data: Dict[str, Any], indent: int = 0) -> str:
        """
        Convert a dictionary to HTML.
        
        Args:
            data: Dictionary data
            indent: Indentation level
            
        Returns:
            str: HTML
        """
        html = ""
        indent_style = f"margin-left: {indent * 20}px;"
        
        for key, value in data.items():
            if isinstance(value, dict):
                html += f'<div style="{indent_style}"><strong>{key.replace("_", " ").title()}:</strong></div>'
                html += self._dict_to_html(value, indent + 1)
            elif isinstance(value, list):
                html += f'<div style="{indent_style}"><strong>{key.replace("_", " ").title()}:</strong></div>'
                html += '<ul>'
                for item in value:
                    if isinstance(item, dict):
                        html += '<li>' + self._dict_to_html(item, indent + 1) + '</li>'
                    else:
                        html += f'<li>{item}</li>'
                html += '</ul>'
            else:
                html += f'<div style="{indent_style}">'
                html += f'<strong>{key.replace("_", " ").title()}:</strong> {value}'
                html += '</div>'
        
        return html
    
    async def _format_markdown(self, content: Dict[str, Any]) -> str:
        """
        Format content as Markdown.
        
        Args:
            content: Content data
            
        Returns:
            str: Markdown content
        """
        md = f"# FruitSense AI Analysis Report\n\n"
        md += f"**Fruit:** {content.get('fruit_name', 'Unknown')}\n"
        md += f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        md += "---\n\n"
        
        # Add sections
        for key, value in content.items():
            if key in ["fruit_name", "quality_grade", "freshness_level", "quality_score", "estimated_shelf_life_days"]:
                continue
            
            md += f"## {key.replace('_', ' ').title()}\n\n"
            md += self._dict_to_markdown(value)
            md += "\n"
        
        return md
    
    def _dict_to_markdown(self, data: Dict[str, Any], indent: int = 0) -> str:
        """
        Convert a dictionary to Markdown.
        
        Args:
            data: Dictionary data
            indent: Indentation level
            
        Returns:
            str: Markdown
        """
        md = ""
        prefix = "  " * indent
        
        for key, value in data.items():
            if isinstance(value, dict):
                md += f"{prefix}**{key.replace('_', ' ').title()}:**\n"
                md += self._dict_to_markdown(value, indent + 1)
            elif isinstance(value, list):
                md += f"{prefix}**{key.replace('_', ' ').title()}:**\n"
                for item in value:
                    if isinstance(item, dict):
                        md += f"{prefix}  * " + self._dict_to_markdown(item, indent + 1).replace('\n', '\n  ')
                    else:
                        md += f"{prefix}  * {item}\n"
            else:
                md += f"{prefix}**{key.replace('_', ' ').title()}:** {value}\n"
        
        return md
    
    async def _format_pdf(
        self,
        content: Dict[str, Any],
        template_name: Optional[str] = None
    ) -> str:
        """
        Format content as PDF (returns HTML that will be converted to PDF).
        
        Args:
            content: Content data
            template_name: Template name
            
        Returns:
            str: HTML content for PDF conversion
            
        Raises:
            RuntimeError: If WeasyPrint is not available
        """
        if not WEASYPRINT_AVAILABLE:
            logger.warning("WeasyPrint not available, generating HTML instead")
            return await self._format_html(content, template_name)
        
        # Generate HTML
        html_content = await self._format_html(content, template_name)
        
        # Convert to PDF
        try:
            pdf_bytes = HTML(string=html_content).write_pdf()
            return base64.b64encode(pdf_bytes).decode('utf-8')
        except Exception as e:
            logger.error(f"PDF generation failed: {e}")
            raise ValueError(f"PDF generation failed: {e}")
    
    async def _save_report(self, report_data: ReportData) -> None:
        """
        Save a report to disk.
        
        Args:
            report_data: Report data to save
        """
        try:
            # Create date-based subdirectory
            date_dir = datetime.now().strftime("%Y/%m/%d")
            report_dir = self._config.report_dir / report_data.format / date_dir
            report_dir.mkdir(parents=True, exist_ok=True)
            
            # Save report
            report_path = report_dir / f"{report_data.id}.{report_data.format}"
            
            if report_data.format == "json":
                with open(report_path, 'w', encoding='utf-8') as f:
                    json.dump(report_data.dict(), f, indent=2, default=str)
            elif report_data.format == "pdf":
                # PDF is stored as base64 string
                with open(report_path, 'w', encoding='utf-8') as f:
                    f.write(report_data.content)
            else:
                # Save as text
                with open(report_path, 'w', encoding='utf-8') as f:
                    f.write(str(report_data.content))
            
            logger.debug(f"Report saved to: {report_path}")
            
        except Exception as e:
            logger.error(f"Failed to save report: {e}")
            raise
    
    def _update_index(self, report_data: ReportData) -> None:
        """
        Update the report index.
        
        Args:
            report_data: Report data
        """
        summary = ReportSummary(
            id=report_data.id,
            title=report_data.title,
            format=report_data.format,
            created_at=report_data.created_at,
            size_bytes=report_data.size_bytes,
            metadata=report_data.metadata,
            archived=report_data.archived,
        )
        
        self._index[report_data.id] = summary
        self._save_index()
    
    def _add_to_cache(self, report_id: str, report_data: ReportData) -> None:
        """
        Add a report to the cache.
        
        Args:
            report_id: Report ID
            report_data: Report data
        """
        if len(self._cache) >= self._config.max_cache_size:
            # Remove oldest item
            oldest_key = min(self._cache.keys(), key=lambda k: self._cache[k][1])
            del self._cache[oldest_key]
        
        self._cache[report_id] = (report_data, datetime.now())
    
    def _get_from_cache(self, report_id: str) -> Optional[ReportData]:
        """
        Get a report from the cache.
        
        Args:
            report_id: Report ID
            
        Returns:
            Optional[ReportData]: Cached report or None
        """
        if report_id in self._cache:
            report_data, timestamp = self._cache[report_id]
            age = (datetime.now() - timestamp).total_seconds()
            
            if age < self._config.cache_ttl_seconds:
                self._cache_hits += 1
                return report_data
            else:
                # Remove expired item
                del self._cache[report_id]
        
        self._cache_misses += 1
        return None
    
    async def get_report(
        self,
        report_id: str,
        reload: bool = False
    ) -> Optional[ReportData]:
        """
        Get a report by ID.
        
        Args:
            report_id: Report ID
            reload: Whether to reload from disk
            
        Returns:
            Optional[ReportData]: Report data or None
        """
        self._stats["total_reports_loaded"] += 1
        
        # Check cache first
        if not reload and self._config.cache_enabled:
            cached = self._get_from_cache(report_id)
            if cached:
                return cached
        
        try:
            # Check index
            if report_id not in self._index:
                return None
            
            summary = self._index[report_id]
            
            # Search for report file
            report_dir = self._config.report_dir / summary.format
            
            # Search in all date subdirectories
            date_dirs = list(report_dir.glob("*/*/*"))
            for date_dir in date_dirs:
                report_path = date_dir / f"{report_id}.{summary.format}"
                if report_path.exists():
                    report_data = await self._load_report(report_path, summary.format)
                    
                    # Update cache
                    if self._config.cache_enabled:
                        self._add_to_cache(report_id, report_data)
                    
                    return report_data
            
            return None
            
        except Exception as e:
            logger.error(f"Failed to get report {report_id}: {e}")
            return None
    
    async def _load_report(self, report_path: Path, format: str) -> ReportData:
        """
        Load a report from disk.
        
        Args:
            report_path: Report file path
            format: Report format
            
        Returns:
            ReportData: Loaded report data
            
        Raises:
            Exception: If loading fails
        """
        try:
            if format == "json":
                with open(report_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    # Convert content back to appropriate type
                    return ReportData(**data)
            else:
                # Load as text content
                with open(report_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                # Try to get metadata from index
                report_id = report_path.stem
                summary = self._index.get(report_id)
                
                if summary:
                    return ReportData(
                        id=report_id,
                        title=summary.title,
                        content=content,
                        format=format,
                        created_at=summary.created_at,
                        size_bytes=summary.size_bytes,
                        metadata=summary.metadata,
                        archived=summary.archived,
                    )
                else:
                    # Fallback with minimal data
                    return ReportData(
                        id=report_id,
                        title=f"Report {report_id}",
                        content=content,
                        format=format,
                    )
                
        except Exception as e:
            logger.error(f"Failed to load report from {report_path}: {e}")
            raise
    
    async def delete_report(self, report_id: str) -> bool:
        """
        Delete a report.
        
        Args:
            report_id: Report ID
            
        Returns:
            bool: True if deleted
        """
        # Remove from cache
        if report_id in self._cache:
            del self._cache[report_id]
        
        # Check index
        if report_id not in self._index:
            return False
        
        summary = self._index[report_id]
        
        # Search and delete file
        report_dir = self._config.report_dir / summary.format
        date_dirs = list(report_dir.glob("*/*/*"))
        
        for date_dir in date_dirs:
            report_path = date_dir / f"{report_id}.{summary.format}"
            if report_path.exists():
                try:
                    report_path.unlink()
                    
                    # Remove from index
                    del self._index[report_id]
                    self._save_index()
                    
                    self._stats["total_reports_deleted"] += 1
                    logger.info(f"Deleted report: {report_id}")
                    return True
                    
                except Exception as e:
                    logger.error(f"Failed to delete report {report_id}: {e}")
                    return False
        
        return False
    
    async def list_reports(
        self,
        limit: int = 100,
        offset: int = 0,
        format: Optional[str] = None,
        archived: Optional[bool] = False
    ) -> List[ReportSummary]:
        """
        List available reports.
        
        Args:
            limit: Maximum number of reports
            offset: Offset for pagination
            format: Optional format filter
            archived: Include archived reports
            
        Returns:
            List[ReportSummary]: List of report summaries
        """
        reports = list(self._index.values())
        
        # Apply filters
        if format:
            reports = [r for r in reports if r.format == format]
        
        if archived is not None:
            reports = [r for r in reports if r.archived == archived]
        
        # Sort by creation date (newest first)
        reports.sort(key=lambda r: r.created_at, reverse=True)
        
        # Apply pagination
        reports = reports[offset:offset + limit]
        
        return reports
    
    async def export_report(
        self,
        report_id: str,
        target_format: str
    ) -> Optional[Dict[str, Any]]:
        """
        Export a report to a different format.
        
        Args:
            report_id: Report ID
            target_format: Target format
            
        Returns:
            Optional[Dict[str, Any]]: Exported report data
        """
        self._stats["total_reports_exported"] += 1
        
        # Get the report
        report = await self.get_report(report_id)
        if not report:
            return None
        
        if report.format == target_format:
            return {
                "id": report.id,
                "format": target_format,
                "content": report.content,
                "exported_at": datetime.now().isoformat(),
            }
        
        # Convert content to target format
        try:
            if isinstance(report.content, dict):
                formatted_content = await self._format_content(
                    report.content,
                    target_format
                )
                
                return {
                    "id": report.id,
                    "format": target_format,
                    "content": formatted_content,
                    "exported_at": datetime.now().isoformat(),
                    "source_format": report.format,
                }
            else:
                logger.warning(f"Cannot export non-dict content to {target_format}")
                return {
                    "id": report.id,
                    "format": target_format,
                    "content": str(report.content),
                    "exported_at": datetime.now().isoformat(),
                    "source_format": report.format,
                }
                
        except Exception as e:
            logger.error(f"Export failed for report {report_id}: {e}")
            return None
    
    async def archive_report(self, report_id: str) -> bool:
        """
        Archive a report.
        
        Args:
            report_id: Report ID
            
        Returns:
            bool: True if archived
        """
        if report_id not in self._index:
            return False
        
        self._index[report_id].archived = True
        self._save_index()
        logger.info(f"Archived report: {report_id}")
        
        return True
    
    async def unarchive_report(self, report_id: str) -> bool:
        """
        Unarchive a report.
        
        Args:
            report_id: Report ID
            
        Returns:
            bool: True if unarchived
        """
        if report_id not in self._index:
            return False
        
        self._index[report_id].archived = False
        self._save_index()
        logger.info(f"Unarchived report: {report_id}")
        
        return True
    
    async def get_report_content(
        self,
        report_id: str,
        as_text: bool = True
    ) -> Optional[Union[str, Dict[str, Any]]]:
        """
        Get the content of a report.
        
        Args:
            report_id: Report ID
            as_text: Whether to return as text
            
        Returns:
            Optional[Union[str, Dict[str, Any]]]: Report content
        """
        report = await self.get_report(report_id)
        if not report:
            return None
        
        if as_text:
            return str(report.content)
        else:
            return report.content
    
    async def search_reports(
        self,
        query: str,
        limit: int = 50,
        format: Optional[str] = None
    ) -> List[ReportSummary]:
        """
        Search reports by title or metadata.
        
        Args:
            query: Search query
            limit: Maximum results
            format: Optional format filter
            
        Returns:
            List[ReportSummary]: Matching reports
        """
        query = query.lower()
        results = []
        
        for report in self._index.values():
            if format and report.format != format:
                continue
            
            # Search in title
            if query in report.title.lower():
                results.append(report)
                continue
            
            # Search in metadata
            for key, value in report.metadata.items():
                if query in str(value).lower():
                    results.append(report)
                    break
        
        # Sort by relevance (title match first)
        results.sort(key=lambda r: 0 if query in r.title.lower() else 1)
        
        return results[:limit]
    
    async def get_storage_usage(self) -> Dict[str, Any]:
        """
        Get storage usage information.
        
        Returns:
            Dict[str, Any]: Storage usage information
        """
        total_size = sum(r.size_bytes for r in self._index.values())
        size_by_format: Dict[str, int] = {}
        count_by_format: Dict[str, int] = {}
        archived_count = 0
        
        for report in self._index.values():
            size_by_format[report.format] = size_by_format.get(report.format, 0) + report.size_bytes
            count_by_format[report.format] = count_by_format.get(report.format, 0) + 1
            if report.archived:
                archived_count += 1
        
        return {
            "total_reports": len(self._index),
            "archived_reports": archived_count,
            "active_reports": len(self._index) - archived_count,
            "total_size_bytes": total_size,
            "total_size_mb": total_size / (1024 * 1024),
            "size_by_format": {k: v / (1024 * 1024) for k, v in size_by_format.items()},
            "count_by_format": count_by_format,
            "max_report_size_mb": self._config.max_report_size_mb,
        }
    
    def _update_stats(self, elapsed_ms: float, success: bool) -> None:
        """
        Update service statistics.
        
        Args:
            elapsed_ms: Processing time in milliseconds
            success: Whether processing succeeded
        """
        if self._stats["total_reports_generated"] > 0:
            alpha = 0.1
            self._stats["average_generation_ms"] = (
                alpha * elapsed_ms +
                (1 - alpha) * self._stats["average_generation_ms"]
            )
        
        self._stats["total_storage_mb"] = sum(
            r.size_bytes for r in self._index.values()
        ) / (1024 * 1024)
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get service statistics.
        
        Returns:
            Dict[str, Any]: Service statistics
        """
        return {
            **self._stats,
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
            "cache_size": len(self._cache),
            "cache_hit_rate": (
                self._cache_hits / (self._cache_hits + self._cache_misses)
                if (self._cache_hits + self._cache_misses) > 0
                else 0.0
            ),
            "index_size": len(self._index),
        }
    
    def clear_cache(self) -> None:
        """Clear the report cache."""
        self._cache.clear()
        logger.info("Report cache cleared")
    
    def reset_stats(self) -> None:
        """Reset service statistics."""
        self._stats = {
            "total_reports_generated": 0,
            "total_reports_loaded": 0,
            "total_reports_deleted": 0,
            "total_reports_exported": 0,
            "total_errors": 0,
            "average_generation_ms": 0.0,
            "total_storage_mb": 0.0,
        }
        self._cache_hits = 0
        self._cache_misses = 0
        logger.info("Report service statistics reset")
    
    async def cleanup_old_reports(self, days: Optional[int] = None) -> int:
        """
        Clean up old reports.
        
        Args:
            days: Days to keep (default from config)
            
        Returns:
            int: Number of reports cleaned up
        """
        days_to_keep = days or self._config.auto_archive_days
        cutoff_date = datetime.now() - timedelta(days=days_to_keep)
        
        cleaned_count = 0
        
        for report_id, summary in list(self._index.items()):
            if summary.created_at < cutoff_date:
                if await self.delete_report(report_id):
                    cleaned_count += 1
        
        logger.info(f"Cleaned up {cleaned_count} old reports")
        return cleaned_count
    
    def __repr__(self) -> str:
        """String representation of the service."""
        return f"ReportService(reports={len(self._index)}, cache={len(self._cache)})"



