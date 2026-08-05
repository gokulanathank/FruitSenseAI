"""
FruitSense AI - FastAPI Server Module

This module creates and configures the FastAPI application for the FruitSense AI system,
including middleware, routes, exception handlers, and dependency injection.
"""

from typing import Optional, Dict, Any
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from fastapi.openapi.utils import get_openapi
from contextlib import asynccontextmanager
from datetime import datetime
import uuid
import os
from loguru import logger

from app.api.middleware.logger import (
    LoggingMiddleware,
    RequestIDMiddleware,
    CorrelationIDMiddleware,
    PerformanceMiddleware,
)
from app.api.routes import health, analyze, detect, report
from app.orchestrator.workflow import Orchestrator
from app.services import ImageService, StorageService, ReportService
from app.llm.gemini_client import GeminiClient
from app.utils.config import get_config
from app.utils.logger import setup_logging


# Global app instance
_app: Optional[FastAPI] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager for startup and shutdown events.
    """
    # Startup
    logger.info("🚀 Starting FruitSense AI API Server...")

    # Initialize application state
    app.state.start_time = datetime.now()
    app.state.environment = os.getenv("FRUITSENSE_ENVIRONMENT", "production")

    # Initialize services
    await _initialize_services(app)

    logger.info(f"✅ FruitSense AI Server started at {app.state.start_time.isoformat()}")
    logger.info(f"📊 Environment: {app.state.environment}")
    logger.info(f"🔧 Debug mode: {app.state.debug if hasattr(app.state, 'debug') else False}")

    yield

    # Shutdown
    logger.info("🛑 Shutting down FruitSense AI API Server...")
    await _shutdown_services(app)
    logger.info("👋 Server shutdown complete")


async def _initialize_services(app: FastAPI) -> None:
    """
    Initialize all services and dependencies.

    Args:
        app: FastAPI application
    """
    try:
        # Load configuration
        config = get_config("", {})

        # Initialize logger
        log_config = config.get("logging", {})
        setup_logging(
            log_level=log_config.get("level", "INFO"),
            log_dir=log_config.get("log_dir", "logs"),
        )

        # Initialize services
        app.state.image_service = ImageService()
        app.state.storage_service = StorageService()
        app.state.report_service = ReportService()

        # Initialize LLM client if configured
        llm_config = config.get("llm", {})
        if llm_config.get("enabled", True):
            gemini_config = llm_config.get("gemini", {})
            api_key = os.getenv("FRUITSENSE_GEMINI_API_KEY")
            if api_key:
                app.state.gemini_client = GeminiClient({
                    "api_key": api_key,
                    "model": gemini_config.get("model", "gemini-2.0-flash"),
                    "temperature": gemini_config.get("temperature", 0.7),
                    "max_tokens": gemini_config.get("max_tokens", 2048),
                })
                logger.info("✅ Gemini LLM client initialized")
            else:
                logger.warning("⚠️ Gemini API key not found, LLM features disabled")
                app.state.gemini_client = None
        else:
            app.state.gemini_client = None

        # Initialize orchestrator
        orchestrator_config = {
            "device": config.get("models", {}).get("yolo", {}).get("device", "cpu"),
            "detection_model": config.get("models", {}).get("yolo", {}).get("model_path", "models/yolo11n.pt"),
            "detection_confidence": config.get("models", {}).get("yolo", {}).get("confidence_threshold", 0.25),
            "chroma_db_path": config.get("rag", {}).get("chroma_db_path", "data/chromadb"),
            "embedding_model": config.get("models", {}).get("embedding", {}).get("model_name", "sentence-transformers/all-MiniLM-L6-v2"),
            "llm_enabled": app.state.gemini_client is not None,
            "llm_model": config.get("llm", {}).get("gemini", {}).get("model", "gemini-2.0-flash"),
            "report_dir": config.get("storage", {}).get("reports_dir", "reports"),
            "include_visualizations": config.get("report", {}).get("include_visualizations", True),
            "default_report_format": config.get("report", {}).get("default_format", "json"),
        }

        app.state.orchestrator = Orchestrator(
            config=orchestrator_config,
            image_service=app.state.image_service,
            storage_service=app.state.storage_service,
            report_service=app.state.report_service,
        )
        logger.info("✅ Orchestrator initialized")

        # Set debug mode
        app.state.debug = config.get("app", {}).get("debug", False)

    except Exception as e:
        logger.error(f"❌ Failed to initialize services: {e}", exc_info=True)
        raise


async def _shutdown_services(app: FastAPI) -> None:
    """
    Shutdown all services and cleanup.

    Args:
        app: FastAPI application
    """
    try:
        # Close database connections
        if hasattr(app.state, "orchestrator"):
            # Cleanup any resources
            pass

        logger.info("✅ Services shutdown complete")
    except Exception as e:
        logger.error(f"❌ Error during shutdown: {e}")


def create_app(
    title: str = "FruitSense AI API",
    version: str = "1.0.0",
    description: Optional[str] = None,
    debug: bool = False,
    cors_origins: Optional[list] = None,
    enable_docs: bool = True,
) -> FastAPI:
    """
    Create and configure the FastAPI application.

    Args:
        title: API title
        version: API version
        description: API description
        debug: Enable debug mode
        cors_origins: List of allowed CORS origins
        enable_docs: Enable API documentation

    Returns:
        FastAPI: Configured FastAPI application
    """
    if description is None:
        description = (
            "# 🍎 FruitSense AI - Intelligent Fruit Analysis System\n\n"
            "This API provides endpoints for fruit detection, quality assessment,\n"
            "shelf life prediction, and recommendation generation using AI.\n\n"
            "## Features\n\n"
            "### 🎯 Fruit Detection\n"
            "- Identify fruits in images using YOLO11\n"
            "- Support for 20+ fruit varieties\n"
            "- Real-time detection with bounding boxes\n\n"
            "### 🔬 Quality Assessment\n"
            "- Evaluate fruit quality (Excellent, Good, Fair, Poor, Rotten)\n"
            "- Detect visible defects (bruises, spots, mold, etc.)\n"
            "- Assess freshness levels\n"
            "- Quality scoring with confidence\n\n"
            "### ⏳ Shelf Life Prediction\n"
            "- Estimate remaining shelf life in days\n"
            "- Consider storage conditions (temperature, humidity)\n"
            "- Fruit-specific degradation patterns\n"
            "- Confidence intervals\n\n"
            "### 💡 Recommendations\n"
            "- Storage recommendations\n"
            "- Selling recommendations\n"
            "- Pricing strategies\n"
            "- Priority levels\n\n"
            "### 📊 Reports\n"
            "- Comprehensive analysis reports\n"
            "- Multiple formats (JSON, HTML, Markdown, PDF)\n"
            "- Decision explanations\n"
            "- Visualizations\n\n"
            "## Authentication\n\n"
            "This API uses API key authentication for production.\n"
            "Include your API key in the `X-API-Key` header.\n\n"
            "## Rate Limiting\n\n"
            "API requests are rate limited to 60 requests per minute per IP.\n\n"
            "## Error Handling\n\n"
            "All errors follow a consistent format:\n"
            "```json\n"
            "{\n"
            '    "success": false,\n'
            '    "error_code": "ERROR_CODE",\n'
            '    "error_message": "Human readable message",\n'
            '    "error_details": {}\n'
            "}\n"
            "```"
        )

    # Create FastAPI app
    app = FastAPI(
        title=title,
        version=version,
        description=description,
        debug=debug,
        lifespan=lifespan,
        docs_url="/docs" if enable_docs else "/docs",
        redoc_url="/redoc" if enable_docs and not debug else None,
        openapi_url="/openapi.json" if enable_docs and not debug else None,
        openapi_tags=_get_openapi_tags(),
    )

    # Custom OpenAPI
    if enable_docs:
        _customize_openapi(app)

    # Add middleware
    _add_middleware(app, cors_origins, debug)

    # Add exception handlers
    _add_exception_handlers(app)

    # Include routers
    _include_routers(app)

    # Store debug state
    app.state.debug = debug

    # Set global app reference
    global _app
    _app = app

    logger.info("✅ FastAPI application created successfully")

    return app


def _get_openapi_tags() -> list:
    """
    Get OpenAPI tags for documentation.

    Returns:
        list: OpenAPI tags
    """
    return [
        {
            "name": "Health",
            "description": "Health check and monitoring endpoints",
        },
        {
            "name": "Analysis",
            "description": "Fruit analysis endpoints with full agent pipeline",
        },
        {
            "name": "Detection",
            "description": "Fast fruit detection using YOLO",
        },
        {
            "name": "Reports",
            "description": "Report generation and management endpoints",
        },
        {
            "name": "WebSocket",
            "description": "Real-time WebSocket endpoints for streaming analysis",
        },
    ]


def _customize_openapi(app: FastAPI) -> None:
    """
    Customize OpenAPI documentation.

    Args:
        app: FastAPI application
    """
    def custom_openapi():
        if app.openapi_schema:
            return app.openapi_schema

        openapi_schema = get_openapi(
            title=app.title,
            version=app.version,
            description=app.description,
            routes=app.routes,
            tags=app.openapi_tags,
        )

        # Add security schemes
        openapi_schema["components"]["securitySchemes"] = {
            "ApiKeyAuth": {
                "type": "apiKey",
                "in": "header",
                "name": "X-API-Key",
                "description": "API key for authentication",
            }
        }

        # Add global security
        openapi_schema["security"] = [{"ApiKeyAuth": []}]

        # Add servers
        openapi_schema["servers"] = [
            {
                "url": "http://localhost:8000",
                "description": "Local Development",
            },
            
        ]

        # Add contact info
        openapi_schema["info"]["contact"] = {
            "name": "FruitSense AI Support",
            "email": "support@fruitsenseai.com",
            "url": "https://fruitsenseai.com",
        }

        # Add license
        openapi_schema["info"]["license"] = {
            "name": "MIT",
            "url": "https://opensource.org/licenses/MIT",
        }

        app.openapi_schema = openapi_schema
        return app.openapi_schema

    app.openapi = custom_openapi


def _add_middleware(app: FastAPI, cors_origins: Optional[list], debug: bool) -> None:
    """
    Add middleware to the FastAPI application.

    Args:
        app: FastAPI application
        cors_origins: List of allowed CORS origins
        debug: Debug mode flag
    """
    # Request ID middleware (first)
    app.add_middleware(RequestIDMiddleware)

    # Correlation ID middleware
    app.add_middleware(CorrelationIDMiddleware)

    # Logging middleware
    app.add_middleware(
        LoggingMiddleware,
        log_request_body=debug,
        log_response_body=debug,
        max_body_size=4096,
        exclude_paths=[
            "/health",
            "/health/ready",
            "/health/live",
            "/metrics",
            "/docs",
            "/redoc",
            "/openapi.json",
        ],
    )

    # Performance middleware
    app.add_middleware(
        PerformanceMiddleware,
        slow_threshold_ms=1000.0,
        track_metrics=True,
    )

    # Trusted Host middleware
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=["*"] if debug else [
            "localhost",
            "127.0.0.1",
            "*.fruitsenseai.com",
        ],
    )

    # ✅ FIXED CORS MIDDLEWARE
    default_origins = [
        "http://localhost:3000",
        "http://localhost:3001",
        "http://localhost:8501",
        "http://127.0.0.1:8501",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "https://fruitsenseai.com",
        "https://*.fruitsenseai.com",
        "*",  # For development only
    ]

    origins = cors_origins or default_origins

    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS", "PATCH", "HEAD"],
        allow_headers=["*"],
        expose_headers=[
            "X-Request-ID",
            "X-Process-Time",
            "X-Correlation-ID",
            "X-Execution-ID",
        ],
        max_age=3600,
    )

    logger.info(f"✅ Middleware configured (debug={debug})")


def _add_exception_handlers(app: FastAPI) -> None:
    """
    Add exception handlers to the FastAPI application.

    Args:
        app: FastAPI application
    """

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        """Handle validation errors."""
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))

        errors = []
        for error in exc.errors():
            errors.append({
                "field": ".".join(str(loc) for loc in error["loc"]),
                "message": error["msg"],
                "type": error["type"],
            })

        logger.warning(
            f"Validation error: {errors}",
            extra={"request_id": request_id}
        )

        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "success": False,
                "request_id": request_id,
                "timestamp": datetime.now().isoformat(),
                "error_code": "VALIDATION_ERROR",
                "error_message": "Request validation failed",
                "error_details": {"errors": errors},
            },
        )

    @app.exception_handler(Exception)
    async def general_exception_handler(request: Request, exc: Exception):
        """Handle general exceptions."""
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))

        logger.error(
            f"Unhandled exception: {exc}",
            extra={"request_id": request_id},
            exc_info=True
        )

        # In debug mode, include more details
        error_details = {}
        if app.state.debug:
            error_details = {
                "exception_type": type(exc).__name__,
                "exception_message": str(exc),
            }

        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "success": False,
                "request_id": request_id,
                "timestamp": datetime.now().isoformat(),
                "error_code": "INTERNAL_ERROR",
                "error_message": "An internal error occurred",
                "error_details": error_details,
            },
        )

    logger.info("✅ Exception handlers configured")


def _include_routers(app: FastAPI) -> None:
    """
    Include route routers in the FastAPI application.

    Args:
        app: FastAPI application
    """
    # Health routes
    app.include_router(
        health.router,
        prefix="/api/v1",
        tags=["Health"],
    )

    # Analysis routes
    app.include_router(
        analyze.router,
        prefix="/api/v1",
        tags=["Analysis"],
    )

    # Detection routes
    app.include_router(
        detect.router,
        prefix="/api/v1",
        tags=["Detection"],
    )

    # Report routes
    app.include_router(
        report.router,
        prefix="/api/v1",
        tags=["Reports"],
    )

    # Root endpoint
    @app.get("/", tags=["General"])
    async def root():
        """Root endpoint with API information."""
        return {
            "service": "FruitSense AI",
            "version": "1.0.0",
            "documentation": "/docs",
            "health": "/api/v1/health",
            "status": "operational",
            "timestamp": datetime.now().isoformat(),
        }

    # API version endpoint
    @app.get("/api/v1/version", tags=["General"])
    async def api_version():
        """Get API version information."""
        return {
            "version": "1.0.0",
            "api_version": "v1",
            "environment": app.state.environment if hasattr(app.state, "environment") else "production",
            "timestamp": datetime.now().isoformat(),
        }

    logger.info("✅ Routes configured")


# ============================================================
# Utility Functions
# ============================================================

def get_app() -> FastAPI:
    """
    Get the global FastAPI application instance.

    Returns:
        FastAPI: Application instance

    Raises:
        RuntimeError: If app is not initialized
    """
    if _app is None:
        raise RuntimeError("Application not initialized. Call create_app() first.")
    return _app


def set_app_state(key: str, value: Any) -> None:
    """
    Set a value in the application state.

    Args:
        key: State key
        value: Value to set

    Raises:
        RuntimeError: If app is not initialized
    """
    app = get_app()
    setattr(app.state, key, value)


def get_app_state(key: str, default: Any = None) -> Any:
    """
    Get a value from the application state.

    Args:
        key: State key
        default: Default value if key doesn't exist

    Returns:
        Any: State value
    """
    app = get_app()
    return getattr(app.state, key, default)


# ============================================================
# Create default app instance
# ============================================================

# Create the default app
app = create_app()