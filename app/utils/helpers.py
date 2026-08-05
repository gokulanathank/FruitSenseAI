"""
FruitSense AI - Helpers Module

This module provides common helper functions used throughout the application.
"""

import re
import json
import uuid
from typing import Any, Dict, List, Optional, Union, Callable
from datetime import datetime, timedelta
from pathlib import Path
import hashlib
import base64
from functools import wraps
import asyncio
from loguru import logger


def generate_id(prefix: str = "", length: int = 8) -> str:
    """
    Generate a unique ID.
    
    Args:
        prefix: Optional prefix for the ID
        length: Length of the random part
        
    Returns:
        str: Generated ID
    """
    random_part = uuid.uuid4().hex[:length]
    if prefix:
        return f"{prefix}_{random_part}"
    return random_part


def safe_parse_json(text: str, default: Any = None) -> Any:
    """
    Safely parse JSON text.
    
    Args:
        text: JSON string
        default: Default value if parsing fails
        
    Returns:
        Any: Parsed JSON or default
    """
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return default


def format_date(
    date: Optional[datetime] = None,
    format_str: str = "%Y-%m-%d %H:%M:%S"
) -> str:
    """
    Format a date string.
    
    Args:
        date: Date to format (defaults to now)
        format_str: Format string
        
    Returns:
        str: Formatted date string
    """
    if date is None:
        date = datetime.now()
    return date.strftime(format_str)


def truncate_text(text: str, max_length: int = 100, suffix: str = "...") -> str:
    """
    Truncate text to a maximum length.
    
    Args:
        text: Text to truncate
        max_length: Maximum length
        suffix: Suffix to add
        
    Returns:
        str: Truncated text
    """
    if len(text) <= max_length:
        return text
    return text[:max_length - len(suffix)] + suffix


def validate_email(email: str) -> bool:
    """
    Validate an email address.
    
    Args:
        email: Email address to validate
        
    Returns:
        bool: True if valid
    """
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    return bool(re.match(pattern, email))


def validate_url(url: str) -> bool:
    """
    Validate a URL.
    
    Args:
        url: URL to validate
        
    Returns:
        bool: True if valid
    """
    pattern = r'^https?://[^\s]+$'
    return bool(re.match(pattern, url))


def get_file_extension(file_path: Union[str, Path]) -> str:
    """
    Get the file extension.
    
    Args:
        file_path: File path
        
    Returns:
        str: File extension (lowercase, without dot)
    """
    path = Path(file_path)
    return path.suffix.lower().lstrip('.')


def is_valid_image(file_path: Union[str, Path]) -> bool:
    """
    Check if a file is a valid image.
    
    Args:
        file_path: File path
        
    Returns:
        bool: True if valid image
    """
    from app.utils.constants import ALLOWED_IMAGE_EXTENSIONS
    
    ext = get_file_extension(file_path)
    return f".{ext}" in ALLOWED_IMAGE_EXTENSIONS


def calculate_confidence(
    values: List[float],
    weights: Optional[List[float]] = None
) -> float:
    """
    Calculate a weighted confidence score.
    
    Args:
        values: List of confidence values
        weights: Optional list of weights
        
    Returns:
        float: Weighted confidence score
    """
    if not values:
        return 0.0
    
    if weights is None:
        weights = [1.0] * len(values)
    
    # Normalize weights
    total_weight = sum(weights)
    if total_weight == 0:
        return 0.0
    
    normalized_weights = [w / total_weight for w in weights]
    
    # Calculate weighted average
    score = sum(v * w for v, w in zip(values, normalized_weights))
    
    return max(0.0, min(1.0, score))


def merge_dicts(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """
    Recursively merge two dictionaries.
    
    Args:
        base: Base dictionary
        override: Override dictionary
        
    Returns:
        Dict[str, Any]: Merged dictionary
    """
    result = base.copy()
    
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_dicts(result[key], value)
        else:
            result[key] = value
    
    return result


def hash_text(text: str, algorithm: str = "md5") -> str:
    """
    Hash text using the specified algorithm.
    
    Args:
        text: Text to hash
        algorithm: Hash algorithm (md5, sha1, sha256, sha512)
        
    Returns:
        str: Hash digest
    """
    hash_func = getattr(hashlib, algorithm, hashlib.md5)
    return hash_func(text.encode('utf-8')).hexdigest()


def base64_encode(data: Union[str, bytes]) -> str:
    """
    Encode data as base64.
    
    Args:
        data: Data to encode
        
    Returns:
        str: Base64 encoded string
    """
    if isinstance(data, str):
        data = data.encode('utf-8')
    return base64.b64encode(data).decode('utf-8')


def base64_decode(data: str) -> bytes:
    """
    Decode base64 data.
    
    Args:
        data: Base64 encoded string
        
    Returns:
        bytes: Decoded data
    """
    return base64.b64decode(data)


def chunk_list(items: List[Any], chunk_size: int) -> List[List[Any]]:
    """
    Split a list into chunks.
    
    Args:
        items: List to chunk
        chunk_size: Size of each chunk
        
    Returns:
        List[List[Any]]: Chunked list
    """
    return [items[i:i + chunk_size] for i in range(0, len(items), chunk_size)]


def retry_on_error(
    retries: int = 3,
    delay: float = 1.0,
    backoff: float = 2.0,
    exceptions: tuple = (Exception,)
):
    """
    Decorator for retrying functions on error.
    
    Args:
        retries: Number of retry attempts
        delay: Initial delay between retries
        backoff: Backoff multiplier
        exceptions: Exceptions to catch
        
    Returns:
        Callable: Decorated function
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def async_wrapper(*args, **kwargs):
            current_delay = delay
            last_exception = None
            
            for attempt in range(retries + 1):
                try:
                    return await func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    if attempt == retries:
                        break
                    
                    logger.warning(
                        f"Retry {attempt + 1}/{retries} for {func.__name__}: {e}"
                    )
                    
                    if asyncio.iscoroutinefunction(func):
                        await asyncio.sleep(current_delay)
                    else:
                        import time
                        time.sleep(current_delay)
                    
                    current_delay *= backoff
            
            raise last_exception
        
        @wraps(func)
        def sync_wrapper(*args, **kwargs):
            current_delay = delay
            last_exception = None
            
            for attempt in range(retries + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    if attempt == retries:
                        break
                    
                    logger.warning(
                        f"Retry {attempt + 1}/{retries} for {func.__name__}: {e}"
                    )
                    
                    import time
                    time.sleep(current_delay)
                    current_delay *= backoff
            
            raise last_exception
        
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper
    
    return decorator


def timeout(seconds: float):
    """
    Decorator for adding timeout to async functions.
    
    Args:
        seconds: Timeout in seconds
        
    Returns:
        Callable: Decorated function
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def wrapper(*args, **kwargs):
            try:
                return await asyncio.wait_for(
                    func(*args, **kwargs),
                    timeout=seconds
                )
            except asyncio.TimeoutError:
                raise TimeoutError(
                    f"Function {func.__name__} timed out after {seconds} seconds"
                )
        
        return wrapper
    
    return decorator


def to_snake_case(text: str) -> str:
    """
    Convert text to snake_case.
    
    Args:
        text: Text to convert
        
    Returns:
        str: Snake_case text
    """
    text = re.sub(r'([A-Z])', r'_\1', text)
    text = text.lower()
    text = re.sub(r'^_+', '', text)
    text = re.sub(r'_+', '_', text)
    return text


def to_camel_case(text: str) -> str:
    """
    Convert text to camelCase.
    
    Args:
        text: Text to convert
        
    Returns:
        str: camelCase text
    """
    text = re.sub(r'[^a-zA-Z0-9_]', '_', text)
    parts = text.split('_')
    return parts[0] + ''.join(p.capitalize() for p in parts[1:])


def to_title_case(text: str) -> str:
    """
    Convert text to Title Case.
    
    Args:
        text: Text to convert
        
    Returns:
        str: Title Case text
    """
    return ' '.join(word.capitalize() for word in text.split('_'))


def get_size_in_bytes(size: Union[int, str]) -> int:
    """
    Parse size string to bytes.
    
    Args:
        size: Size (e.g., "1MB", "2GB", or integer bytes)
        
    Returns:
        int: Size in bytes
        
    Raises:
        ValueError: If size format is invalid
    """
    if isinstance(size, int):
        return size
    
    if isinstance(size, str):
        size = size.strip().upper()
        
        multipliers = {
            'B': 1,
            'KB': 1024,
            'MB': 1024 ** 2,
            'GB': 1024 ** 3,
            'TB': 1024 ** 4,
        }
        
        for suffix, multiplier in multipliers.items():
            if size.endswith(suffix):
                try:
                    number = float(size[:-len(suffix)].strip())
                    return int(number * multiplier)
                except ValueError:
                    pass
        
        try:
            return int(size)
        except ValueError:
            pass
    
    raise ValueError(f"Invalid size format: {size}")



