"""
FruitSense AI - Logging Middleware Module

This module provides comprehensive logging middleware for the FastAPI server,
including request/response logging, timing, error tracking, and correlation IDs.
"""

from typing import Optional, Dict, Any, List, Callable
from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp, Receive, Scope, Send
from loguru import logger
import time
import uuid
import json
from datetime import datetime
from contextvars import ContextVar
import asyncio
from enum import Enum


# Context variable for request ID
request_id_var: ContextVar[str] = ContextVar("request_id", default="unknown")
request_start_time_var: ContextVar[float] = ContextVar("request_start_time", default=0.0)


class LogLevel(Enum):
    """Log levels for middleware."""
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


class RequestContext:
    """
    Context manager for request-specific logging context.
    """
    
    def __init__(self, request_id: str):
        """
        Initialize request context.
        
        Args:
            request_id: Request ID
        """
        self.request_id = request_id
        self._token = None
    
    def __enter__(self):
        """Enter the context."""
        self._token = request_id_var.set(self.request_id)
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit the context."""
        request_id_var.reset(self._token)


class RequestLogger:
    """
    Utility for logging request details.
    """
    
    @staticmethod
    def log_request(
        request: Request,
        request_id: str,
        start_time: float,
        log_body: bool = False,
        max_body_size: int = 1024
    ) -> Dict[str, Any]:
        """
        Log request details.
        
        Args:
            request: FastAPI request
            request_id: Request ID
            start_time: Request start time
            log_body: Whether to log request body
            max_body_size: Maximum body size to log
            
        Returns:
            Dict[str, Any]: Request context
        """
        client_host = request.client.host if request.client else "unknown"
        client_port = request.client.port if request.client else "unknown"
        
        context = {
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
            "query_params": str(request.query_params),
            "client": f"{client_host}:{client_port}",
            "user_agent": request.headers.get("user-agent", "unknown"),
            "content_type": request.headers.get("content-type", "unknown"),
            "content_length": request.headers.get("content-length", "0"),
            "start_time": start_time,
        }
        
        # Log request
        logger.info(
            f"➡️ Request: {request.method} {request.url.path}",
            extra=context,
        )
        
        # Log headers if debug
        if logger.level("DEBUG").no <= logger._core.min_level:
            headers = dict(request.headers)
            # Remove sensitive headers
            sensitive_headers = ["authorization", "cookie", "x-api-key"]
            for header in sensitive_headers:
                if header in headers:
                    headers[header] = "***REDACTED***"
            
            logger.debug(
                f"Request headers: {json.dumps(headers)}",
                extra=context,
            )
        
        # Log body if enabled
        if log_body and request.method in ["POST", "PUT", "PATCH"]:
            try:
                # We need to read the body, but we must ensure it can be read again
                # This is handled by the middleware
                logger.debug(
                    f"Request body logging enabled (will be logged separately)",
                    extra=context,
                )
            except Exception as e:
                logger.warning(f"Failed to log request body: {e}")
        
        return context
    
    @staticmethod
    def log_response(
        response: Response,
        request_id: str,
        start_time: float,
        context: Dict[str, Any],
        log_body: bool = False,
        max_body_size: int = 1024
    ) -> None:
        """
        Log response details.
        
        Args:
            response: FastAPI response
            request_id: Request ID
            start_time: Request start time
            context: Request context
            log_body: Whether to log response body
            max_body_size: Maximum body size to log
        """
        process_time = (time.time() - start_time) * 1000
        status_code = response.status_code
        
        status_icon = "✅" if status_code < 400 else "⚠️" if status_code < 500 else "❌"
        
        extra = {
            **context,
            "status_code": status_code,
            "process_time_ms": process_time,
        }
        
        # Log response
        log_message = (
            f"{status_icon} Response: {context['method']} {context['path']} "
            f"-> {status_code} ({process_time:.2f}ms)"
        )
        
        if status_code >= 500:
            logger.error(log_message, extra=extra)
        elif status_code >= 400:
            logger.warning(log_message, extra=extra)
        else:
            logger.info(log_message, extra=extra)
        
        # Log response body if enabled
        if log_body and status_code < 400:
            try:
                if hasattr(response, "body"):
                    body = response.body
                    if body and len(body) <= max_body_size:
                        try:
                            body_text = body.decode("utf-8")
                            logger.debug(
                                f"Response body: {body_text[:max_body_size]}",
                                extra=extra,
                            )
                        except UnicodeDecodeError:
                            logger.debug(
                                f"Response body (binary): {len(body)} bytes",
                                extra=extra,
                            )
            except Exception as e:
                logger.warning(f"Failed to log response body: {e}")


class ResponseLogger:
    """
    Utility for capturing and logging response bodies.
    """
    
    def __init__(self, response: Response, max_size: int = 1024):
        """
        Initialize response logger.
        
        Args:
            response: FastAPI response
            max_size: Maximum body size to capture
        """
        self.response = response
        self.max_size = max_size
        self.body = None
    
    async def capture_body(self) -> Optional[bytes]:
        """
        Capture response body.
        
        Returns:
            Optional[bytes]: Response body
        """
        if hasattr(self.response, "body"):
            self.body = self.response.body
            return self.body
        return None
    
    def get_body_preview(self) -> str:
        """
        Get a preview of the response body.
        
        Returns:
            str: Body preview
        """
        if not self.body:
            return ""
        
        if len(self.body) <= self.max_size:
            try:
                return self.body.decode("utf-8")
            except UnicodeDecodeError:
                return f"[Binary data: {len(self.body)} bytes]"
        else:
            try:
                preview = self.body[:self.max_size].decode("utf-8")
                return f"{preview}... [truncated, {len(self.body)} bytes total]"
            except UnicodeDecodeError:
                return f"[Binary data: {len(self.body)} bytes]"


class LoggingMiddleware(BaseHTTPMiddleware):
    """
    Comprehensive logging middleware for HTTP requests and responses.
    
    This middleware logs all incoming requests and their responses,
    including timing information, request/response details, and error tracking.
    """
    
    def __init__(
        self,
        app: ASGIApp,
        log_request_body: bool = False,
        log_response_body: bool = False,
        max_body_size: int = 1024,
        exclude_paths: Optional[List[str]] = None,
        include_headers: bool = False,
        log_level: LogLevel = LogLevel.INFO,
    ) -> None:
        """
        Initialize the logging middleware.
        
        Args:
            app: ASGI application
            log_request_body: Whether to log request body
            log_response_body: Whether to log response body
            max_body_size: Maximum body size to log
            exclude_paths: Paths to exclude from logging
            include_headers: Whether to include headers in logs
            log_level: Log level for middleware
        """
        super().__init__(app)
        self.log_request_body = log_request_body
        self.log_response_body = log_response_body
        self.max_body_size = max_body_size
        self.include_headers = include_headers
        self.log_level = log_level
        
        self.exclude_paths = exclude_paths or [
            "/health",
            "/health/ready",
            "/health/live",
            "/metrics",
            "/docs",
            "/redoc",
            "/openapi.json",
            "/favicon.ico",
        ]
        
        self.request_logger = RequestLogger()
        self.response_logger = ResponseLogger
        
        logger.info(
            f"LoggingMiddleware initialized: "
            f"log_request_body={log_request_body}, "
            f"log_response_body={log_response_body}, "
            f"exclude_paths={len(self.exclude_paths)} paths"
        )
    
    async def dispatch(self, request: Request, call_next) -> Response:
        """
        Process the request and log details.
        
        Args:
            request: FastAPI request
            call_next: Next middleware
            
        Returns:
            Response: FastAPI response
        """
        # Skip logging for excluded paths
        if any(request.url.path.startswith(path) for path in self.exclude_paths):
            return await call_next(request)
        
        # Generate request ID
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        request.state.request_id = request_id
        
        # Set context
        token = request_id_var.set(request_id)
        
        try:
            # Start timer
            start_time = time.time()
            request_start_time_var.set(start_time)
            
            # Log request
            context = self.request_logger.log_request(
                request=request,
                request_id=request_id,
                start_time=start_time,
                log_body=self.log_request_body,
                max_body_size=self.max_body_size,
            )
            
            # Process request
            try:
                response = await call_next(request)
                
                # Calculate processing time
                process_time = (time.time() - start_time) * 1000
                response.headers["X-Process-Time"] = f"{process_time:.2f}ms"
                response.headers["X-Request-ID"] = request_id
                
                # Log response
                self.request_logger.log_response(
                    response=response,
                    request_id=request_id,
                    start_time=start_time,
                    context=context,
                    log_body=self.log_response_body,
                    max_body_size=self.max_body_size,
                )
                
                return response
                
            except Exception as e:
                # Log error
                process_time = (time.time() - start_time) * 1000
                logger.error(
                    f"❌ Error: {request.method} {request.url.path} -> {str(e)} ({process_time:.2f}ms)",
                    extra={
                        "request_id": request_id,
                        "error": str(e),
                        "error_type": type(e).__name__,
                        "process_time_ms": process_time,
                    },
                    exc_info=True,
                )
                raise
                
        finally:
            # Reset context
            request_id_var.reset(token)
    
    async def _log_request_body(self, request: Request) -> Optional[str]:
        """
        Log request body if enabled.
        
        Args:
            request: FastAPI request
            
        Returns:
            Optional[str]: Request body preview
        """
        if not self.log_request_body:
            return None
        
        try:
            body = await request.body()
            if body and len(body) <= self.max_body_size:
                try:
                    return body.decode("utf-8")
                except UnicodeDecodeError:
                    return f"[Binary data: {len(body)} bytes]"
        except Exception as e:
            logger.warning(f"Failed to read request body: {e}")
        
        return None


class RequestIDMiddleware(BaseHTTPMiddleware):
    """
    Middleware to ensure every request has a request ID.
    """
    
    def __init__(self, app: ASGIApp, header_name: str = "X-Request-ID"):
        """
        Initialize the middleware.
        
        Args:
            app: ASGI application
            header_name: Header name for request ID
        """
        super().__init__(app)
        self.header_name = header_name
    
    async def dispatch(self, request: Request, call_next) -> Response:
        """
        Process the request and ensure request ID.
        
        Args:
            request: FastAPI request
            call_next: Next middleware
            
        Returns:
            Response: FastAPI response
        """
        request_id = request.headers.get(self.header_name)
        
        if not request_id:
            request_id = str(uuid.uuid4())
            # Add to request state
            request.state.request_id = request_id
        
        # Set context
        token = request_id_var.set(request_id)
        
        try:
            response = await call_next(request)
            response.headers[self.header_name] = request_id
            return response
        finally:
            request_id_var.reset(token)


class CorrelationIDMiddleware(BaseHTTPMiddleware):
    """
    Middleware for handling correlation IDs across services.
    """
    
    def __init__(
        self,
        app: ASGIApp,
        header_name: str = "X-Correlation-ID",
        generate_new: bool = True
    ):
        """
        Initialize the middleware.
        
        Args:
            app: ASGI application
            header_name: Header name for correlation ID
            generate_new: Whether to generate new ID if not present
        """
        super().__init__(app)
        self.header_name = header_name
        self.generate_new = generate_new
    
    async def dispatch(self, request: Request, call_next) -> Response:
        """
        Process the request and handle correlation ID.
        
        Args:
            request: FastAPI request
            call_next: Next middleware
            
        Returns:
            Response: FastAPI response
        """
        correlation_id = request.headers.get(self.header_name)
        
        if not correlation_id and self.generate_new:
            correlation_id = str(uuid.uuid4())
        
        if correlation_id:
            request.state.correlation_id = correlation_id
            # Add to logger context
            with logger.contextualize(correlation_id=correlation_id):
                response = await call_next(request)
                response.headers[self.header_name] = correlation_id
                return response
        
        return await call_next(request)


class PerformanceMiddleware(BaseHTTPMiddleware):
    """
    Middleware for tracking request performance metrics.
    """
    
    def __init__(
        self,
        app: ASGIApp,
        slow_threshold_ms: float = 1000.0,
        track_metrics: bool = True
    ):
        """
        Initialize the middleware.
        
        Args:
            app: ASGI application
            slow_threshold_ms: Threshold for slow requests (ms)
            track_metrics: Whether to track metrics
        """
        super().__init__(app)
        self.slow_threshold_ms = slow_threshold_ms
        self.track_metrics = track_metrics
        
        # Metrics
        self.metrics = {
            "total_requests": 0,
            "slow_requests": 0,
            "error_requests": 0,
            "total_time_ms": 0.0,
            "max_time_ms": 0.0,
            "min_time_ms": float("inf"),
        }
    
    async def dispatch(self, request: Request, call_next) -> Response:
        """
        Process the request and track performance.
        
        Args:
            request: FastAPI request
            call_next: Next middleware
            
        Returns:
            Response: FastAPI response
        """
        start_time = time.time()
        self.metrics["total_requests"] += 1
        
        try:
            response = await call_next(request)
            
            process_time = (time.time() - start_time) * 1000
            
            # Update metrics
            self.metrics["total_time_ms"] += process_time
            self.metrics["max_time_ms"] = max(self.metrics["max_time_ms"], process_time)
            self.metrics["min_time_ms"] = min(self.metrics["min_time_ms"], process_time)
            
            if process_time > self.slow_threshold_ms:
                self.metrics["slow_requests"] += 1
                logger.warning(
                    f"Slow request: {request.method} {request.url.path} "
                    f"took {process_time:.2f}ms (threshold: {self.slow_threshold_ms}ms)"
                )
            
            if response.status_code >= 500:
                self.metrics["error_requests"] += 1
            
            return response
            
        except Exception:
            self.metrics["error_requests"] += 1
            raise
    
    def get_metrics(self) -> Dict[str, Any]:
        """
        Get performance metrics.
        
        Returns:
            Dict[str, Any]: Metrics
        """
        total = self.metrics["total_requests"]
        avg_time = self.metrics["total_time_ms"] / total if total > 0 else 0
        
        return {
            "total_requests": total,
            "slow_requests": self.metrics["slow_requests"],
            "error_requests": self.metrics["error_requests"],
            "avg_time_ms": avg_time,
            "max_time_ms": self.metrics["max_time_ms"] if total > 0 else 0,
            "min_time_ms": self.metrics["min_time_ms"] if total > 0 else 0,
            "slow_percentage": (self.metrics["slow_requests"] / total * 100) if total > 0 else 0,
            "error_percentage": (self.metrics["error_requests"] / total * 100) if total > 0 else 0,
        }


class CORSHeadersMiddleware(BaseHTTPMiddleware):
    """
    Middleware for adding CORS headers with additional security options.
    """
    
    def __init__(
        self,
        app: ASGIApp,
        allowed_origins: Optional[List[str]] = None,
        allowed_methods: Optional[List[str]] = None,
        allowed_headers: Optional[List[str]] = None,
        expose_headers: Optional[List[str]] = None,
        max_age: int = 3600,
        allow_credentials: bool = True,
    ):
        """
        Initialize the middleware.
        
        Args:
            app: ASGI application
            allowed_origins: Allowed origins
            allowed_methods: Allowed methods
            allowed_headers: Allowed headers
            expose_headers: Headers to expose
            max_age: Max age for preflight
            allow_credentials: Allow credentials
        """
        super().__init__(app)
        self.allowed_origins = allowed_origins or ["*"]
        self.allowed_methods = allowed_methods or ["GET", "POST", "PUT", "DELETE", "OPTIONS", "PATCH"]
        self.allowed_headers = allowed_headers or ["*"]
        self.expose_headers = expose_headers or ["X-Request-ID", "X-Process-Time", "X-Correlation-ID"]
        self.max_age = max_age
        self.allow_credentials = allow_credentials
    
    async def dispatch(self, request: Request, call_next) -> Response:
        """
        Process the request and add CORS headers.
        
        Args:
            request: FastAPI request
            call_next: Next middleware
            
        Returns:
            Response: FastAPI response
        """
        # Handle preflight
        if request.method == "OPTIONS":
            response = Response()
        else:
            response = await call_next(request)
        
        # Add CORS headers
        origin = request.headers.get("origin")
        
        if origin:
            if "*" in self.allowed_origins or origin in self.allowed_origins:
                response.headers["Access-Control-Allow-Origin"] = origin
                response.headers["Access-Control-Allow-Methods"] = ", ".join(self.allowed_methods)
                response.headers["Access-Control-Allow-Headers"] = ", ".join(self.allowed_headers)
                response.headers["Access-Control-Expose-Headers"] = ", ".join(self.expose_headers)
                response.headers["Access-Control-Max-Age"] = str(self.max_age)
                
                if self.allow_credentials:
                    response.headers["Access-Control-Allow-Credentials"] = "true"
        
        return response


# Utility functions
def get_request_id() -> str:
    """
    Get the current request ID.
    
    Returns:
        str: Request ID
    """
    return request_id_var.get("unknown")


def get_request_start_time() -> float:
    """
    Get the current request start time.
    
    Returns:
        float: Request start time
    """
    return request_start_time_var.get(0.0)


def get_request_context() -> Dict[str, Any]:
    """
    Get the current request context.
    
    Returns:
        Dict[str, Any]: Request context
    """
    return {
        "request_id": get_request_id(),
        "start_time": get_request_start_time(),
    }


def log_with_context(message: str, level: str = "INFO", **kwargs) -> None:
    """
    Log a message with request context.
    
    Args:
        message: Message to log
        level: Log level
        **kwargs: Additional context
    """
    context = get_request_context()
    context.update(kwargs)
    
    log_func = getattr(logger, level.lower(), logger.info)
    log_func(message, extra=context)



