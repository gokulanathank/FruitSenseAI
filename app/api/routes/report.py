"""
FruitSense AI - Report Routes

This module provides endpoints for generating and managing analysis reports.
"""

from typing import Optional, Dict, Any
from fastapi import APIRouter, Request, File, UploadFile, Form, HTTPException, status, Query
from fastapi.responses import JSONResponse, FileResponse, StreamingResponse
import tempfile
from pathlib import Path
import uuid
from datetime import datetime
import json
import io
from loguru import logger

from app.schemas.response import ReportResponse
from app.schemas.request import ReportRequest
from app.utils.constants import HTTP_STATUS, ALLOWED_IMAGE_EXTENSIONS

router = APIRouter()


@router.post("/reports/generate", response_model=ReportResponse)
async def generate_report(
    request: Request,
    fruit_name: str = Form(..., description="Fruit name"),
    file: Optional[UploadFile] = File(None, description="Image file"),
    format: str = Form("json", description="Report format (json, html, markdown, pdf)"),
    include_explanations: bool = Form(True, description="Include explanations"),
    include_visualizations: bool = Form(True, description="Include visualizations"),
) -> JSONResponse:
    """
    Generate a comprehensive report.
    
    Args:
        request: FastAPI request
        fruit_name: Fruit name
        file: Optional image file
        format: Report format
        include_explanations: Include explanations
        include_visualizations: Include visualizations
        
    Returns:
        ReportResponse: Generated report
    """
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    
    temp_path = None
    try:
        # Get services
        orchestrator = request.app.state.orchestrator
        report_service = request.app.state.report_service
        
        # If file provided, analyze first
        analysis_data = None
        
        if file and file.filename:
            # Validate file
            ext = Path(file.filename).suffix.lower()
            if ext not in ALLOWED_IMAGE_EXTENSIONS:
                raise HTTPException(
                    status_code=HTTP_STATUS["BAD_REQUEST"],
                    detail=f"Unsupported file format: {ext}"
                )
            
            # Save file
            content = await file.read()
            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as temp_file:
                temp_file.write(content)
                temp_path = Path(temp_file.name)
            
            # Run analysis
            result = await orchestrator.analyze_fruit(
                image_path=str(temp_path),
                fruit_name=fruit_name,
                include_quality=True,
                include_shelf_life=True,
                include_recommendations=True,
                include_explanations=include_explanations,
            )
            
            if result.get("success"):
                analysis_data = result.get("data", {})
            else:
                logger.warning(f"Analysis failed: {result.get('errors', ['Unknown error'])[0]}")
        
        # Generate report
        report = await report_service.generate_report(
            title=f"{fruit_name.title()} Analysis Report",
            content=analysis_data or {
                "fruit_name": fruit_name,
                "message": "Analysis data not available" if not analysis_data else "",
            },
            format=format,
            metadata={
                "fruit_name": fruit_name,
                "include_explanations": include_explanations,
                "include_visualizations": include_visualizations,
                "generated_by": "FruitSense AI",
                "request_id": request_id,
            }
        )
        
        # Prepare response
        return JSONResponse(
            status_code=HTTP_STATUS["OK"],
            content={
                "success": True,
                "request_id": request_id,
                "timestamp": datetime.now().isoformat(),
                "version": "1.0.0",
                "report_id": report.id,
                "fruit_name": fruit_name,
                "format": report.format,
                "size_bytes": report.size_bytes,
                "download_url": f"/api/v1/reports/{report.id}/download",
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Report generation failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=HTTP_STATUS["INTERNAL_ERROR"],
            detail=f"Report generation failed: {str(e)}",
        )
    finally:
        if temp_path and temp_path.exists():
            try:
                temp_path.unlink()
            except Exception:
                pass


@router.get("/reports/{report_id}")
async def get_report(
    request: Request,
    report_id: str,
) -> JSONResponse:
    """
    Get report details by ID.
    
    Args:
        request: FastAPI request
        report_id: Report ID
        
    Returns:
        JSONResponse: Report details
    """
    try:
        report_service = request.app.state.report_service
        report = await report_service.get_report(report_id)
        
        if not report:
            raise HTTPException(
                status_code=HTTP_STATUS["NOT_FOUND"],
                detail=f"Report {report_id} not found"
            )
        
        return JSONResponse(
            status_code=HTTP_STATUS["OK"],
            content={
                "success": True,
                "report": report.dict(),
                "timestamp": datetime.now().isoformat(),
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get report: {e}")
        raise HTTPException(
            status_code=HTTP_STATUS["INTERNAL_ERROR"],
            detail=f"Failed to get report: {str(e)}",
        )


@router.get("/reports/{report_id}/download")
async def download_report(
    request: Request,
    report_id: str,
    format: Optional[str] = Query(None, description="Export format"),
) -> StreamingResponse:
    """
    Download a report.
    
    Args:
        request: FastAPI request
        report_id: Report ID
        format: Optional export format
        
    Returns:
        StreamingResponse: Report file
    """
    try:
        report_service = request.app.state.report_service
        
        # Get report
        report = await report_service.get_report(report_id)
        
        if not report:
            raise HTTPException(
                status_code=HTTP_STATUS["NOT_FOUND"],
                detail=f"Report {report_id} not found"
            )
        
        # Export if format specified
        target_format = format or report.format
        
        if target_format != report.format:
            exported = await report_service.export_report(report_id, target_format)
            if exported:
                content = exported["content"]
                content_type = f"application/{target_format}"
                filename = f"{report_id}.{target_format}"
            else:
                content = report.content
                content_type = f"application/{report.format}"
                filename = f"{report_id}.{report.format}"
        else:
            content = report.content
            content_type = f"application/{report.format}"
            filename = f"{report_id}.{report.format}"
        
        # Handle different content types
        if isinstance(content, dict):
            content = json.dumps(content, indent=2, default=str)
            content_type = "application/json"
        elif isinstance(content, str):
            if target_format == "html":
                content_type = "text/html"
            elif target_format == "markdown":
                content_type = "text/markdown"
            elif target_format == "pdf":
                content_type = "application/pdf"
        
        # Stream content
        if isinstance(content, str):
            content_bytes = content.encode("utf-8")
        else:
            content_bytes = str(content).encode("utf-8")
        
        return StreamingResponse(
            io.BytesIO(content_bytes),
            media_type=content_type,
            headers={"Content-Disposition": f"attachment; filename={filename}"}
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to download report: {e}")
        raise HTTPException(
            status_code=HTTP_STATUS["INTERNAL_ERROR"],
            detail=f"Failed to download report: {str(e)}",
        )


@router.get("/reports")
async def list_reports(
    request: Request,
    limit: int = Query(20, description="Maximum reports", ge=1, le=100),
    offset: int = Query(0, description="Offset for pagination", ge=0),
    format: Optional[str] = Query(None, description="Filter by format"),
    archived: Optional[bool] = Query(False, description="Include archived"),
) -> JSONResponse:
    """
    List available reports.
    
    Args:
        request: FastAPI request
        limit: Maximum reports to return
        offset: Offset for pagination
        format: Filter by format
        archived: Include archived reports
        
    Returns:
        JSONResponse: List of reports
    """
    try:
        report_service = request.app.state.report_service
        
        reports = await report_service.list_reports(
            limit=limit,
            offset=offset,
            format=format,
            archived=archived,
        )
        
        total = len(await report_service.list_reports(
            limit=1000,
            offset=0,
            format=format,
            archived=archived,
        ))
        
        return JSONResponse(
            status_code=HTTP_STATUS["OK"],
            content={
                "success": True,
                "reports": [r.dict() for r in reports],
                "total": total,
                "limit": limit,
                "offset": offset,
                "timestamp": datetime.now().isoformat(),
            }
        )
        
    except Exception as e:
        logger.error(f"Failed to list reports: {e}")
        raise HTTPException(
            status_code=HTTP_STATUS["INTERNAL_ERROR"],
            detail=f"Failed to list reports: {str(e)}",
        )


@router.delete("/reports/{report_id}")
async def delete_report(
    request: Request,
    report_id: str,
) -> JSONResponse:
    """
    Delete a report.
    
    Args:
        request: FastAPI request
        report_id: Report ID
        
    Returns:
        JSONResponse: Deletion status
    """
    try:
        report_service = request.app.state.report_service
        
        deleted = await report_service.delete_report(report_id)
        
        if not deleted:
            raise HTTPException(
                status_code=HTTP_STATUS["NOT_FOUND"],
                detail=f"Report {report_id} not found"
            )
        
        return JSONResponse(
            status_code=HTTP_STATUS["OK"],
            content={
                "success": True,
                "message": f"Report {report_id} deleted",
                "timestamp": datetime.now().isoformat(),
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to delete report: {e}")
        raise HTTPException(
            status_code=HTTP_STATUS["INTERNAL_ERROR"],
            detail=f"Failed to delete report: {str(e)}",
        )


@router.post("/reports/{report_id}/archive")
async def archive_report(
    request: Request,
    report_id: str,
) -> JSONResponse:
    """
    Archive a report.
    
    Args:
        request: FastAPI request
        report_id: Report ID
        
    Returns:
        JSONResponse: Archive status
    """
    try:
        report_service = request.app.state.report_service
        
        archived = await report_service.archive_report(report_id)
        
        if not archived:
            raise HTTPException(
                status_code=HTTP_STATUS["NOT_FOUND"],
                detail=f"Report {report_id} not found"
            )
        
        return JSONResponse(
            status_code=HTTP_STATUS["OK"],
            content={
                "success": True,
                "message": f"Report {report_id} archived",
                "timestamp": datetime.now().isoformat(),
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to archive report: {e}")
        raise HTTPException(
            status_code=HTTP_STATUS["INTERNAL_ERROR"],
            detail=f"Failed to archive report: {str(e)}",
        )


@router.post("/reports/{report_id}/unarchive")
async def unarchive_report(
    request: Request,
    report_id: str,
) -> JSONResponse:
    """
    Unarchive a report.
    
    Args:
        request: FastAPI request
        report_id: Report ID
        
    Returns:
        JSONResponse: Unarchive status
    """
    try:
        report_service = request.app.state.report_service
        
        unarchived = await report_service.unarchive_report(report_id)
        
        if not unarchived:
            raise HTTPException(
                status_code=HTTP_STATUS["NOT_FOUND"],
                detail=f"Report {report_id} not found"
            )
        
        return JSONResponse(
            status_code=HTTP_STATUS["OK"],
            content={
                "success": True,
                "message": f"Report {report_id} unarchived",
                "timestamp": datetime.now().isoformat(),
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to unarchive report: {e}")
        raise HTTPException(
            status_code=HTTP_STATUS["INTERNAL_ERROR"],
            detail=f"Failed to unarchive report: {str(e)}",
        )



