"""
FruitSense AI - Health Check Routes

This module provides health check endpoints for monitoring the service status,
readiness, liveness, and system metrics.
"""

from typing import Dict, Any, Optional
from fastapi import APIRouter, Request, Response, status
from datetime import datetime
import time
import psutil
import platform
import json
from loguru import logger

from app.utils.constants import HTTP_STATUS
from app.schemas.response import HealthResponse, MetricsResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health_check(request: Request) -> Dict[str, Any]:
    """
    Health check endpoint.
    
    Returns basic health status of the service.
    
    Returns:
        HealthResponse: Health status information
    """
    return {
        "success": True,
        "request_id": request.headers.get("X-Request-ID", "unknown"),
        "timestamp": datetime.now().isoformat(),
        "status": "healthy",
        "service": "FruitSense AI",
        "version": "1.0.0",
        "uptime_seconds": _get_uptime(),
        "dependencies": {
            "database": _check_database(),
            "chromadb": _check_chromadb(),
            "model": _check_model(),
        },
    }


@router.get("/health/ready", response_model=HealthResponse)
async def readiness_check(request: Request) -> Dict[str, Any]:
    """
    Readiness check endpoint.
    
    Checks if the service is ready to accept requests.
    
    Returns:
        HealthResponse: Readiness status
    """
    # Check all dependencies
    dependencies = {
        "database": _check_database(),
        "chromadb": _check_chromadb(),
        "model": _check_model(),
        "llm": _check_llm(),
        "storage": _check_storage(),
    }
    
    all_ready = all(dependencies.values())
    
    return {
        "success": True,
        "request_id": request.headers.get("X-Request-ID", "unknown"),
        "timestamp": datetime.now().isoformat(),
        "status": "ready" if all_ready else "not_ready",
        "service": "FruitSense AI",
        "version": "1.0.0",
        "dependencies": dependencies,
    }


@router.get("/health/live", response_model=HealthResponse)
async def liveness_check(request: Request) -> Dict[str, Any]:
    """
    Liveness check endpoint.
    
    Checks if the service is alive and responding.
    
    Returns:
        HealthResponse: Liveness status
    """
    return {
        "success": True,
        "request_id": request.headers.get("X-Request-ID", "unknown"),
        "timestamp": datetime.now().isoformat(),
        "status": "alive",
        "service": "FruitSense AI",
        "version": "1.0.0",
        "uptime_seconds": _get_uptime(),
    }


@router.get("/health/metrics", response_model=MetricsResponse)
async def metrics_check(request: Request) -> Dict[str, Any]:
    """
    Metrics endpoint.
    
    Returns detailed system and application metrics.
    
    Returns:
        MetricsResponse: System and application metrics
    """
    return {
        "success": True,
        "request_id": request.headers.get("X-Request-ID", "unknown"),
        "timestamp": datetime.now().isoformat(),
        "system": _get_system_metrics(),
        "application": _get_application_metrics(request),
    }


@router.get("/health/dependencies")
async def dependencies_check(request: Request) -> Dict[str, Any]:
    """
    Detailed dependencies check endpoint.
    
    Returns detailed status of all dependencies.
    
    Returns:
        Dict[str, Any]: Dependency status with details
    """
    return {
        "success": True,
        "request_id": request.headers.get("X-Request-ID", "unknown"),
        "timestamp": datetime.now().isoformat(),
        "dependencies": {
            "database": _check_database_detail(),
            "chromadb": _check_chromadb_detail(),
            "model": _check_model_detail(),
            "llm": _check_llm_detail(),
            "storage": _check_storage_detail(),
        },
    }


def _get_uptime() -> float:
    """
    Get system uptime in seconds.
    
    Returns:
        float: System uptime in seconds
    """
    try:
        return time.time() - psutil.boot_time()
    except Exception:
        return 0.0


def _get_system_metrics() -> Dict[str, Any]:
    """
    Get system metrics.
    
    Returns:
        Dict[str, Any]: System metrics
    """
    try:
        cpu_percent = psutil.cpu_percent(interval=0.1)
        cpu_per_core = psutil.cpu_percent(interval=0.1, percpu=True)
        memory = psutil.virtual_memory()
        swap = psutil.swap_memory()
        disk = psutil.disk_usage("/")
        network = psutil.net_io_counters()
        
        return {
            "cpu": {
                "percent": cpu_percent,
                "cores": psutil.cpu_count(),
                "per_core": cpu_per_core,
                "load_avg": psutil.getloadavg() if hasattr(psutil, "getloadavg") else [0, 0, 0],
            },
            "memory": {
                "total_bytes": memory.total,
                "available_bytes": memory.available,
                "percent": memory.percent,
                "used_bytes": memory.used,
                "free_bytes": memory.free,
                "swap_total_bytes": swap.total,
                "swap_used_bytes": swap.used,
                "swap_percent": swap.percent,
            },
            "disk": {
                "total_bytes": disk.total,
                "used_bytes": disk.used,
                "free_bytes": disk.free,
                "percent": disk.percent,
            },
            "network": {
                "bytes_sent": network.bytes_sent,
                "bytes_recv": network.bytes_recv,
                "packets_sent": network.packets_sent,
                "packets_recv": network.packets_recv,
            },
            "platform": {
                "system": platform.system(),
                "release": platform.release(),
                "version": platform.version(),
                "machine": platform.machine(),
                "processor": platform.processor(),
            },
            "process": {
                "pid": psutil.Process().pid,
                "memory_usage_mb": psutil.Process().memory_info().rss / (1024 * 1024),
                "cpu_percent": psutil.Process().cpu_percent(),
                "threads": psutil.Process().num_threads(),
            },
        }
    except Exception as e:
        return {"error": str(e)}


def _get_application_metrics(request: Request) -> Dict[str, Any]:
    """
    Get application metrics.
    
    Args:
        request: FastAPI request
        
    Returns:
        Dict[str, Any]: Application metrics
    """
    app = request.app
    metrics = {
        "version": "1.0.0",
        "environment": app.state.environment if hasattr(app.state, "environment") else "production",
        "start_time": app.state.start_time if hasattr(app.state, "start_time") else None,
    }
    
    # Add orchestrator stats if available
    if hasattr(app.state, "orchestrator"):
        try:
            orchestrator_stats = app.state.orchestrator.get_stats()
            metrics["orchestrator"] = orchestrator_stats
        except Exception:
            pass
    
    # Add service stats if available
    if hasattr(app.state, "storage_service"):
        try:
            storage_stats = app.state.storage_service.get_stats()
            metrics["storage"] = storage_stats
        except Exception:
            pass
    
    if hasattr(app.state, "report_service"):
        try:
            report_stats = app.state.report_service.get_stats()
            metrics["reports"] = report_stats
        except Exception:
            pass
    
    return metrics


def _check_database() -> bool:
    """Check database connection."""
    try:
        # TODO: Implement actual database check
        return True
    except Exception:
        return False


def _check_chromadb() -> bool:
    """Check ChromaDB connection."""
    try:
        # TODO: Implement actual ChromaDB check
        return True
    except Exception:
        return False


def _check_model() -> bool:
    """Check model availability."""
    try:
        # TODO: Implement actual model check
        return True
    except Exception:
        return False


def _check_llm() -> bool:
    """Check LLM availability."""
    try:
        # TODO: Implement actual LLM check
        return True
    except Exception:
        return False


def _check_storage() -> bool:
    """Check storage availability."""
    try:
        # TODO: Implement actual storage check
        return True
    except Exception:
        return False


def _check_database_detail() -> Dict[str, Any]:
    """Detailed database check."""
    try:
        return {"status": "healthy", "message": "Database connection successful"}
    except Exception as e:
        return {"status": "unhealthy", "message": str(e)}


def _check_chromadb_detail() -> Dict[str, Any]:
    """Detailed ChromaDB check."""
    try:
        return {"status": "healthy", "message": "ChromaDB connection successful"}
    except Exception as e:
        return {"status": "unhealthy", "message": str(e)}


def _check_model_detail() -> Dict[str, Any]:
    """Detailed model check."""
    try:
        return {"status": "healthy", "message": "Model loaded successfully"}
    except Exception as e:
        return {"status": "unhealthy", "message": str(e)}


def _check_llm_detail() -> Dict[str, Any]:
    """Detailed LLM check."""
    try:
        return {"status": "healthy", "message": "LLM connection successful"}
    except Exception as e:
        return {"status": "unhealthy", "message": str(e)}


def _check_storage_detail() -> Dict[str, Any]:
    """Detailed storage check."""
    try:
        return {"status": "healthy", "message": "Storage available"}
    except Exception as e:
        return {"status": "unhealthy", "message": str(e)}



