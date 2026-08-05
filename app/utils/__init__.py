"""
FruitSense AI - Utils Package

This package provides utility functions and helpers for the FruitSense AI system.
"""

from app.utils.config import load_config, get_config, ConfigManager
from app.utils.constants import (
    FRUIT_CLASSES,
    QUALITY_GRADES,
    FRESHNESS_LEVELS,
    DEFECT_TYPES,
    STORAGE_CONDITIONS,
    API_PATHS,
    ERROR_CODES,
    HTTP_STATUS,
)
from app.utils.helpers import (
    generate_id,
    safe_parse_json,
    format_date,
    truncate_text,
    validate_email,
    validate_url,
    get_file_extension,
    is_valid_image,
    calculate_confidence,
    merge_dicts,
)
from app.utils.image_utils import (
    ImageUtils,
    resize_image,
    crop_image,
    convert_color_space,
    enhance_image,
    normalize_image,
    extract_metadata,
)
from app.utils.logger import (
    setup_logging,
    get_logger,
    log_execution_time,
    log_async_execution_time,
)

__all__ = [
    # Config
    "load_config",
    "get_config",
    "ConfigManager",
    
    # Constants
    "FRUIT_CLASSES",
    "QUALITY_GRADES",
    "FRESHNESS_LEVELS",
    "DEFECT_TYPES",
    "STORAGE_CONDITIONS",
    "API_PATHS",
    "ERROR_CODES",
    "HTTP_STATUS",
    
    # Helpers
    "generate_id",
    "safe_parse_json",
    "format_date",
    "truncate_text",
    "validate_email",
    "validate_url",
    "get_file_extension",
    "is_valid_image",
    "calculate_confidence",
    "merge_dicts",
    
    # Image Utils
    "ImageUtils",
    "resize_image",
    "crop_image",
    "convert_color_space",
    "enhance_image",
    "normalize_image",
    "extract_metadata",
    
    # Logger
    "setup_logging",
    "get_logger",
    "log_execution_time",
    "log_async_execution_time",
]

__version__ = "1.0.0"



