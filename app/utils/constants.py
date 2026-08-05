"""
FruitSense AI - Constants Module

This module defines application-wide constants used throughout the FruitSense AI system.
"""

from typing import Any, Dict, List, Optional, Tuple

# ============================================================
# FRUIT CLASSES
# ============================================================

FRUIT_CLASSES: List[str] = [
    "apple",
    "banana",
    "orange",
    "grape",
    "strawberry",
    "blueberry",
    "raspberry",
    "blackberry",
    "peach",
    "plum",
    "cherry",
    "apricot",
    "mango",
    "pineapple",
    "watermelon",
    "cantaloupe",
    "honeydew",
    "lemon",
    "lime",
    "grapefruit",
    "pear",
    "kiwi",
    "papaya",
    "avocado",
    "tomato",
    "cucumber",
    "pepper",
]

FRUIT_CATEGORIES: Dict[str, List[str]] = {
    "pome_fruit": ["apple", "pear"],
    "citrus": ["orange", "lemon", "lime", "grapefruit"],
    "stone_fruit": ["peach", "plum", "cherry", "apricot"],
    "berry": ["strawberry", "blueberry", "raspberry", "blackberry", "grape"],
    "tropical": ["banana", "mango", "pineapple", "papaya", "kiwi", "avocado"],
    "melon": ["watermelon", "cantaloupe", "honeydew"],
    "other": ["tomato", "cucumber", "pepper"],
}

FRUIT_SEASONS: Dict[str, str] = {
    "apple": "fall",
    "banana": "year-round",
    "orange": "winter",
    "strawberry": "spring",
    "grape": "late-summer",
    "peach": "summer",
    "mango": "summer",
    "watermelon": "summer",
    "lemon": "year-round",
    "pear": "fall",
}

# ============================================================
# QUALITY GRADES
# ============================================================

QUALITY_GRADES: List[str] = [
    "excellent",
    "good",
    "fair",
    "poor",
    "rotten",
    "unknown",
]

QUALITY_GRADE_SCORES: Dict[str, float] = {
    "excellent": 0.9,
    "good": 0.7,
    "fair": 0.5,
    "poor": 0.3,
    "rotten": 0.1,
    "unknown": 0.5,
}

QUALITY_GRADE_COLORS: Dict[str, str] = {
    "excellent": "#4CAF50",
    "good": "#8BC34A",
    "fair": "#FFC107",
    "poor": "#FF5722",
    "rotten": "#9E9E9E",
    "unknown": "#9E9E9E",
}

# ============================================================
# FRESHNESS LEVELS
# ============================================================

FRESHNESS_LEVELS: List[str] = [
    "excellent",
    "fresh",
    "partially_fresh",
    "stale",
    "rotten",
    "unknown",
]

FRESHNESS_SCORES: Dict[str, float] = {
    "excellent": 1.0,
    "fresh": 0.85,
    "partially_fresh": 0.6,
    "stale": 0.3,
    "rotten": 0.0,
    "unknown": 0.5,
}

# ============================================================
# DEFECT TYPES
# ============================================================

DEFECT_TYPES: List[str] = [
    "bruise",
    "spot",
    "rot",
    "mold",
    "fungus",
    "blemish",
    "scar",
    "crack",
    "split",
    "wrinkle",
    "shriveling",
    "decay",
    "softening",
    "discoloration",
]

DEFECT_SEVERITY: Dict[str, str] = {
    "bruise": "mild",
    "spot": "mild",
    "rot": "severe",
    "mold": "severe",
    "fungus": "severe",
    "blemish": "mild",
    "scar": "moderate",
    "crack": "moderate",
    "split": "moderate",
    "wrinkle": "mild",
    "shriveling": "moderate",
    "decay": "severe",
    "softening": "moderate",
    "discoloration": "mild",
}

# ============================================================
# STORAGE CONDITIONS
# ============================================================

STORAGE_CONDITIONS: Dict[str, Dict[str, Any]] = {
    "refrigerator": {
        "temperature_min": 1.0,
        "temperature_max": 4.0,
        "humidity_min": 80.0,
        "humidity_max": 95.0,
        "description": "Standard refrigerator storage",
    },
    "room_temperature": {
        "temperature_min": 18.0,
        "temperature_max": 25.0,
        "humidity_min": 40.0,
        "humidity_max": 60.0,
        "description": "Room temperature storage",
    },
    "cool_dark": {
        "temperature_min": 10.0,
        "temperature_max": 15.0,
        "humidity_min": 60.0,
        "humidity_max": 70.0,
        "description": "Cool, dark storage",
    },
    "freezer": {
        "temperature_min": -20.0,
        "temperature_max": -18.0,
        "humidity_min": 90.0,
        "humidity_max": 100.0,
        "description": "Freezer storage",
    },
}

# ============================================================
# API PATHS
# ============================================================

API_PATHS = {
    "health": "/api/v1/health",
    "ready": "/api/v1/health/ready",
    "live": "/api/v1/health/live",
    "metrics": "/api/v1/health/metrics",
    "analyze": "/api/v1/analyze",
    "analyze_base64": "/api/v1/analyze/base64",
    "fruits": "/api/v1/analyze/fruits",
    "reports": "/api/v1/reports",
    "report_generate": "/api/v1/reports/generate",
    "report_download": "/api/v1/reports/{report_id}/download",
    "websocket": "/ws",
}

# ============================================================
# ERROR CODES
# ============================================================

ERROR_CODES = {
    "VALIDATION_ERROR": "Validation error in request data",
    "NOT_FOUND": "Resource not found",
    "UNAUTHORIZED": "Authentication required",
    "FORBIDDEN": "Access forbidden",
    "RATE_LIMIT": "Rate limit exceeded",
    "INTERNAL_ERROR": "Internal server error",
    "SERVICE_UNAVAILABLE": "Service temporarily unavailable",
    "INVALID_IMAGE": "Invalid image provided",
    "IMAGE_TOO_LARGE": "Image too large",
    "UNSUPPORTED_FORMAT": "Unsupported format",
    "MODEL_NOT_LOADED": "Model not loaded",
    "MODEL_ERROR": "Model inference error",
    "RAG_ERROR": "RAG operation error",
    "LLM_ERROR": "LLM operation error",
    "DATABASE_ERROR": "Database operation error",
    "STORAGE_ERROR": "Storage operation error",
}

# ============================================================
# HTTP STATUS CODES
# ============================================================

HTTP_STATUS = {
    "OK": 200,
    "CREATED": 201,
    "ACCEPTED": 202,
    "NO_CONTENT": 204,
    "BAD_REQUEST": 400,
    "UNAUTHORIZED": 401,
    "FORBIDDEN": 403,
    "NOT_FOUND": 404,
    "METHOD_NOT_ALLOWED": 405,
    "CONFLICT": 409,
    "UNPROCESSABLE_ENTITY": 422,
    "RATE_LIMIT": 429,
    "INTERNAL_ERROR": 500,
    "SERVICE_UNAVAILABLE": 503,
}

# ============================================================
# FILE CONSTANTS
# ============================================================

ALLOWED_IMAGE_EXTENSIONS: List[str] = [
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"
]

ALLOWED_IMAGE_MIME_TYPES: List[str] = [
    "image/jpeg", "image/png", "image/webp", "image/bmp", "image/tiff"
]

MAX_IMAGE_SIZE_MB: int = 20
MAX_IMAGE_DIMENSION: int = 4096
DEFAULT_IMAGE_QUALITY: int = 85

# ============================================================
# MODEL CONSTANTS
# ============================================================

DEFAULT_YOLO_MODEL: str = "models/yolo11n.pt"
DEFAULT_EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_GEMINI_MODEL: str = "gemini-2.0-flash"

# ============================================================
# LOGGING CONSTANTS
# ============================================================

LOG_LEVELS = {
    "DEBUG": 10,
    "INFO": 20,
    "WARNING": 30,
    "ERROR": 40,
    "CRITICAL": 50,
}

DEFAULT_LOG_LEVEL: str = "INFO"
LOG_FORMAT: str = "{time:YYYY-MM-DD HH:mm:ss} | {level} | {name}:{function}:{line} | {message}"
LOG_ROTATION: str = "1 day"
LOG_RETENTION: str = "30 days"

# ============================================================
# TIME CONSTANTS
# ============================================================

SECONDS_IN_MINUTE: int = 60
SECONDS_IN_HOUR: int = 3600
SECONDS_IN_DAY: int = 86400
MILLISECONDS_IN_SECOND: int = 1000

DEFAULT_TIMEOUT_SECONDS: int = 30
DEFAULT_CACHE_TTL_SECONDS: int = 3600

# ============================================================
# REGEX PATTERNS
# ============================================================

EMAIL_PATTERN = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
URL_PATTERN = r'^https?://[^\s]+$'
IMAGE_BASE64_PATTERN = r'^data:image/[a-zA-Z]+;base64,'

# ============================================================
# DEFAULT VALUES
# ============================================================

DEFAULT_PAGE_SIZE: int = 20
MAX_PAGE_SIZE: int = 100
DEFAULT_CONFIDENCE_THRESHOLD: float = 0.5
DEFAULT_QUALITY_SCORE: float = 0.5
DEFAULT_SHELF_LIFE_DAYS: float = 7.0

# ============================================================
# ENVIRONMENT VARIABLES
# ============================================================

ENV_VARS = {
    "DEBUG": "FRUITSENSE_DEBUG",
    "SECRET_KEY": "FRUITSENSE_SECRET_KEY",
    "DATABASE_URL": "FRUITSENSE_DATABASE_URL",
    "GEMINI_API_KEY": "FRUITSENSE_GEMINI_API_KEY",
    "LOG_LEVEL": "FRUITSENSE_LOG_LEVEL",
    "PORT": "FRUITSENSE_PORT",
    "HOST": "FRUITSENSE_HOST",
}



