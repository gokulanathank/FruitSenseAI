"""
FruitSense AI - Image Service Module

This service provides image processing and management capabilities
for the FruitSense AI system, supporting various image formats and sources.
"""

import asyncio
from typing import Any, Dict, List, Optional, Tuple, Union
from pathlib import Path
import io
import base64
import hashlib
from datetime import datetime
import numpy as np
import cv2
from PIL import Image, ImageEnhance, ImageFilter
from loguru import logger
from pydantic import BaseModel, Field, validator

from app.utils.image_utils import ImageUtils


class ImageProcessingConfig(BaseModel):
    """Configuration for image processing."""
    
    max_image_size: int = Field(2048, description="Maximum image dimension")
    min_image_size: int = Field(100, description="Minimum image dimension")
    default_quality: int = Field(85, ge=1, le=100, description="Default JPEG quality")
    cache_enabled: bool = Field(True, description="Enable image caching")
    cache_ttl_seconds: int = Field(3600, description="Cache TTL in seconds")
    max_cache_size: int = Field(100, description="Maximum number of cached images")
    supported_formats: List[str] = Field(
        ["jpg", "jpeg", "png", "webp", "bmp", "tiff"],
        description="Supported image formats"
    )
    
    class Config:
        frozen = True


class ImageMetadata(BaseModel):
    """Metadata extracted from an image."""
    
    width: int = Field(..., description="Image width in pixels")
    height: int = Field(..., description="Image height in pixels")
    channels: int = Field(..., description="Number of color channels")
    file_size: int = Field(..., description="File size in bytes")
    format: str = Field(..., description="Image format")
    mode: str = Field(..., description="Image mode (RGB, RGBA, etc.)")
    aspect_ratio: float = Field(..., description="Width/height ratio")
    hash: str = Field(..., description="Image hash for deduplication")
    created_at: datetime = Field(default_factory=datetime.now, description="Creation timestamp")


class ImageService:
    """
    Service for image processing and management.
    
    This service handles loading, preprocessing, and managing images
    for the FruitSense AI system.
    """
    
    def __init__(self, config: Optional[Union[Dict[str, Any], ImageProcessingConfig]] = None) -> None:
        """
        Initialize the image service.
        
        Args:
            config: Optional configuration dictionary or ImageProcessingConfig
        """
        if isinstance(config, dict):
            self._config = ImageProcessingConfig(**config)
        elif config is None:
            self._config = ImageProcessingConfig()
        else:
            self._config = config
        
        # Cache for processed images
        self._cache: Dict[str, Tuple[Any, datetime]] = {}
        self._cache_hits = 0
        self._cache_misses = 0
        
        # Statistics
        self._stats = {
            "total_processed": 0,
            "total_errors": 0,
            "average_processing_ms": 0.0,
            "total_processing_ms": 0.0,
        }
        
        logger.info("ImageService initialized successfully")
    
    async def load_image(
        self,
        source: Union[Path, bytes, str, np.ndarray],
        validate: bool = True
    ) -> Tuple[np.ndarray, ImageMetadata]:
        """
        Load an image from various sources.
        
        Args:
            source: Image source (path, bytes, base64 string, or numpy array)
            validate: Whether to validate the image
            
        Returns:
            Tuple[np.ndarray, ImageMetadata]: Image array and metadata
            
        Raises:
            ValueError: If image loading fails
        """
        start_time = datetime.now()
        self._stats["total_processed"] += 1
        
        try:
            # Check cache
            cache_key = self._generate_cache_key(source)
            if self._config.cache_enabled:
                cached = self._get_from_cache(cache_key)
                if cached is not None:
                    self._cache_hits += 1
                    return cached
            
            # Load image based on source type
            if isinstance(source, np.ndarray):
                image = source
                metadata = self._extract_metadata_from_array(image)
            elif isinstance(source, Path) or isinstance(source, str):
                image, metadata = await self._load_from_path(source)
            elif isinstance(source, bytes):
                image, metadata = await self._load_from_bytes(source)
            else:
                raise ValueError(f"Unsupported image source type: {type(source)}")
            
            # Validate image
            if validate:
                self._validate_image(image)
            
            # Cache the result
            if self._config.cache_enabled:
                self._add_to_cache(cache_key, (image, metadata))
            
            # Update statistics
            elapsed_ms = (datetime.now() - start_time).total_seconds() * 1000
            self._update_stats(elapsed_ms, True)
            
            return image, metadata
            
        except Exception as e:
            self._stats["total_errors"] += 1
            elapsed_ms = (datetime.now() - start_time).total_seconds() * 1000
            self._update_stats(elapsed_ms, False)
            logger.error(f"Failed to load image: {e}")
            raise ValueError(f"Image loading failed: {e}")
    
    async def _load_from_path(self, path: Union[Path, str]) -> Tuple[np.ndarray, ImageMetadata]:
        """
        Load image from a file path.
        
        Args:
            path: Path to the image file
            
        Returns:
            Tuple[np.ndarray, ImageMetadata]: Image array and metadata
            
        Raises:
            FileNotFoundError: If file doesn't exist
            ValueError: If file format is not supported
        """
        path = Path(path)
        
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: {path}")
        
        # Check format
        ext = path.suffix.lower().lstrip('.')
        if ext not in self._config.supported_formats:
            raise ValueError(f"Unsupported image format: {ext}")
        
        # Load with PIL first to get metadata
        try:
            pil_image = Image.open(path)
            metadata = self._extract_metadata_from_pil(pil_image, path)
            
            # Convert PIL to numpy array
            image = np.array(pil_image)
            
            # Convert RGBA to RGB if needed
            if image.shape[-1] == 4:
                image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
            
            return image, metadata
            
        except Exception as e:
            logger.error(f"Failed to load image from path {path}: {e}")
            raise
    
    async def _load_from_bytes(self, data: bytes) -> Tuple[np.ndarray, ImageMetadata]:
        """
        Load image from bytes.
        
        Args:
            data: Image bytes
            
        Returns:
            Tuple[np.ndarray, ImageMetadata]: Image array and metadata
            
        Raises:
            ValueError: If bytes cannot be decoded
        """
        try:
            # Load with PIL
            pil_image = Image.open(io.BytesIO(data))
            metadata = self._extract_metadata_from_pil(pil_image)
            
            # Convert PIL to numpy array
            image = np.array(pil_image)
            
            # Convert RGBA to RGB if needed
            if image.shape[-1] == 4:
                image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
            
            return image, metadata
            
        except Exception as e:
            logger.error(f"Failed to load image from bytes: {e}")
            raise ValueError(f"Failed to decode image bytes: {e}")
    
    def _extract_metadata_from_pil(
        self,
        pil_image: Image.Image,
        path: Optional[Path] = None
    ) -> ImageMetadata:
        """
        Extract metadata from a PIL image.
        
        Args:
            pil_image: PIL image object
            path: Optional file path for file size
            
        Returns:
            ImageMetadata: Extracted metadata
        """
        width, height = pil_image.size
        
        # Get file size if path is provided
        file_size = path.stat().st_size if path else 0
        
        # Calculate hash
        image_hash = self._calculate_hash(pil_image)
        
        return ImageMetadata(
            width=width,
            height=height,
            channels=len(pil_image.getbands()),
            file_size=file_size,
            format=pil_image.format or "unknown",
            mode=pil_image.mode,
            aspect_ratio=width / height if height > 0 else 0,
            hash=image_hash,
        )
    
    def _extract_metadata_from_array(self, image: np.ndarray) -> ImageMetadata:
        """
        Extract metadata from a numpy array image.
        
        Args:
            image: Numpy array image
            
        Returns:
            ImageMetadata: Extracted metadata
        """
        height, width = image.shape[:2]
        channels = image.shape[2] if len(image.shape) > 2 else 1
        
        # Calculate hash
        image_hash = self._calculate_hash_from_array(image)
        
        return ImageMetadata(
            width=width,
            height=height,
            channels=channels,
            file_size=image.nbytes,
            format="numpy",
            mode="RGB" if channels == 3 else "Grayscale",
            aspect_ratio=width / height if height > 0 else 0,
            hash=image_hash,
        )
    
    def _calculate_hash(self, pil_image: Image.Image) -> str:
        """
        Calculate a hash for the image.
        
        Args:
            pil_image: PIL image
            
        Returns:
            str: Image hash
        """
        # Convert to bytes and calculate hash
        img_bytes = io.BytesIO()
        pil_image.save(img_bytes, format='PNG')
        return hashlib.md5(img_bytes.getvalue()).hexdigest()[:16]
    
    def _calculate_hash_from_array(self, image: np.ndarray) -> str:
        """
        Calculate a hash from a numpy array image.
        
        Args:
            image: Numpy array image
            
        Returns:
            str: Image hash
        """
        return hashlib.md5(image.tobytes()).hexdigest()[:16]
    
    def _validate_image(self, image: np.ndarray) -> None:
        """
        Validate an image array.
        
        Args:
            image: Image array to validate
            
        Raises:
            ValueError: If validation fails
        """
        if not isinstance(image, np.ndarray):
            raise ValueError("Image must be a numpy array")
        
        if len(image.shape) < 2 or len(image.shape) > 3:
            raise ValueError(f"Invalid image shape: {image.shape}")
        
        height, width = image.shape[:2]
        
        if width < self._config.min_image_size or height < self._config.min_image_size:
            raise ValueError(
                f"Image dimensions too small: {width}x{height}. "
                f"Minimum size: {self._config.min_image_size}x{self._config.min_image_size}"
            )
        
        if width > self._config.max_image_size or height > self._config.max_image_size:
            raise ValueError(
                f"Image dimensions too large: {width}x{height}. "
                f"Maximum size: {self._config.max_image_size}x{self._config.max_image_size}"
            )
        
        if image.size == 0:
            raise ValueError("Empty image array")
    
    async def preprocess_image(
        self,
        image: np.ndarray,
        target_size: Optional[Tuple[int, int]] = None,
        normalize: bool = True,
        enhance: bool = False
    ) -> np.ndarray:
        """
        Preprocess an image for analysis.
        
        Args:
            image: Input image array
            target_size: Optional target size (width, height)
            normalize: Whether to normalize pixel values
            enhance: Whether to enhance image quality
            
        Returns:
            np.ndarray: Preprocessed image
            
        Raises:
            ValueError: If preprocessing fails
        """
        try:
            # Validate input
            self._validate_image(image)
            
            # Make a copy to avoid modifying original
            result = image.copy()
            
            # Resize if target size specified
            if target_size:
                result = cv2.resize(result, target_size, interpolation=cv2.INTER_LANCZOS4)
            
            # Convert to RGB if needed
            if len(result.shape) == 2:
                result = cv2.cvtColor(result, cv2.COLOR_GRAY2RGB)
            elif result.shape[-1] == 4:
                result = cv2.cvtColor(result, cv2.COLOR_RGBA2RGB)
            
            # Normalize pixel values
            if normalize:
                result = result.astype(np.float32) / 255.0
            
            # Enhance image quality
            if enhance:
                result = await self._enhance_image(result)
            
            return result
            
        except Exception as e:
            logger.error(f"Image preprocessing failed: {e}")
            raise ValueError(f"Preprocessing failed: {e}")
    
    async def _enhance_image(self, image: np.ndarray) -> np.ndarray:
        """
        Enhance image quality.
        
        Args:
            image: Input image (float32 normalized)
            
        Returns:
            np.ndarray: Enhanced image
        """
        # Convert to PIL for enhancement
        if image.dtype != np.uint8:
            image_uint8 = (image * 255).astype(np.uint8)
        else:
            image_uint8 = image
        
        pil_image = Image.fromarray(image_uint8)
        
        # Enhance contrast
        enhancer = ImageEnhance.Contrast(pil_image)
        pil_image = enhancer.enhance(1.2)
        
        # Enhance sharpness
        enhancer = ImageEnhance.Sharpness(pil_image)
        pil_image = enhancer.enhance(1.1)
        
        # Convert back to numpy
        result = np.array(pil_image)
        
        # Normalize back to 0-1 range if needed
        if image.dtype == np.float32:
            result = result.astype(np.float32) / 255.0
        
        return result
    
    async def resize_image(
        self,
        image: np.ndarray,
        width: Optional[int] = None,
        height: Optional[int] = None,
        maintain_aspect_ratio: bool = True
    ) -> np.ndarray:
        """
        Resize an image while optionally maintaining aspect ratio.
        
        Args:
            image: Input image
            width: Target width
            height: Target height
            maintain_aspect_ratio: Whether to maintain aspect ratio
            
        Returns:
            np.ndarray: Resized image
        """
        h, w = image.shape[:2]
        
        if width is None and height is None:
            return image
        
        if maintain_aspect_ratio:
            if width is None:
                ratio = height / h
                width = int(w * ratio)
            elif height is None:
                ratio = width / w
                height = int(h * ratio)
            else:
                # Use the smaller ratio to maintain aspect ratio
                ratio_w = width / w
                ratio_h = height / h
                ratio = min(ratio_w, ratio_h)
                width = int(w * ratio)
                height = int(h * ratio)
        
        return cv2.resize(image, (width, height), interpolation=cv2.INTER_LANCZOS4)
    
    async def convert_format(
        self,
        image: np.ndarray,
        format: str = "jpeg",
        quality: Optional[int] = None
    ) -> bytes:
        """
        Convert image to a specific format.
        
        Args:
            image: Input image
            format: Target format (jpeg, png, webp)
            quality: JPEG/WebP quality (1-100)
            
        Returns:
            bytes: Image bytes in the target format
        """
        format = format.lower()
        
        if format not in ["jpeg", "jpg", "png", "webp"]:
            raise ValueError(f"Unsupported format: {format}")
        
        if format in ["jpeg", "jpg"]:
            format = "jpeg"
        
        # Convert to PIL
        if image.dtype == np.float32:
            image_uint8 = (image * 255).astype(np.uint8)
        else:
            image_uint8 = image
        
        pil_image = Image.fromarray(image_uint8)
        
        # Save to bytes
        img_bytes = io.BytesIO()
        
        save_kwargs = {}
        if format == "jpeg":
            save_kwargs["quality"] = quality or self._config.default_quality
            save_kwargs["optimize"] = True
        elif format == "webp":
            save_kwargs["quality"] = quality or self._config.default_quality
        elif format == "png":
            save_kwargs["optimize"] = True
        
        pil_image.save(img_bytes, format=format.upper(), **save_kwargs)
        
        return img_bytes.getvalue()
    
    async def get_image_dimensions(self, image: np.ndarray) -> Dict[str, int]:
        """
        Get image dimensions.
        
        Args:
            image: Input image
            
        Returns:
            Dict[str, int]: Image dimensions
        """
        h, w = image.shape[:2]
        channels = image.shape[2] if len(image.shape) > 2 else 1
        
        return {
            "width": w,
            "height": h,
            "channels": channels,
            "total_pixels": w * h,
        }
    
    async def extract_thumbnail(
        self,
        image: np.ndarray,
        size: Tuple[int, int] = (300, 300),
        maintain_aspect_ratio: bool = True
    ) -> np.ndarray:
        """
        Extract a thumbnail from an image.
        
        Args:
            image: Input image
            size: Target size (width, height)
            maintain_aspect_ratio: Whether to maintain aspect ratio
            
        Returns:
            np.ndarray: Thumbnail image
        """
        # Resize to thumbnail size
        thumbnail = await self.resize_image(
            image,
            width=size[0],
            height=size[1],
            maintain_aspect_ratio=maintain_aspect_ratio
        )
        
        # If maintain_aspect_ratio is True, center crop
        if maintain_aspect_ratio:
            h, w = thumbnail.shape[:2]
            target_h, target_w = size[1], size[0]
            
            if h > target_h or w > target_w:
                # Center crop
                y = (h - target_h) // 2 if h > target_h else 0
                x = (w - target_w) // 2 if w > target_w else 0
                thumbnail = thumbnail[y:y+target_h, x:x+target_w]
        
        return thumbnail
    
    def _generate_cache_key(self, source: Any) -> str:
        """
        Generate a cache key for the source.
        
        Args:
            source: Image source
            
        Returns:
            str: Cache key
        """
        if isinstance(source, Path):
            return f"path:{str(source)}"
        elif isinstance(source, str):
            return f"str:{hashlib.md5(source.encode()).hexdigest()[:16]}"
        elif isinstance(source, bytes):
            return f"bytes:{hashlib.md5(source).hexdigest()[:16]}"
        elif isinstance(source, np.ndarray):
            return f"array:{self._calculate_hash_from_array(source)}"
        else:
            return f"unknown:{id(source)}"
    
    def _add_to_cache(self, key: str, value: Tuple[np.ndarray, ImageMetadata]) -> None:
        """
        Add an item to the cache.
        
        Args:
            key: Cache key
            value: Cache value
        """
        if len(self._cache) >= self._config.max_cache_size:
            # Remove oldest item
            oldest_key = min(self._cache.keys(), key=lambda k: self._cache[k][1])
            del self._cache[oldest_key]
        
        self._cache[key] = (value, datetime.now())
    
    def _get_from_cache(self, key: str) -> Optional[Tuple[np.ndarray, ImageMetadata]]:
        """
        Get an item from the cache.
        
        Args:
            key: Cache key
            
        Returns:
            Optional[Tuple[np.ndarray, ImageMetadata]]: Cached value or None
        """
        if key in self._cache:
            value, timestamp = self._cache[key]
            age = (datetime.now() - timestamp).total_seconds()
            
            if age < self._config.cache_ttl_seconds:
                return value
            else:
                # Remove expired item
                del self._cache[key]
        
        return None
    
    def _update_stats(self, elapsed_ms: float, success: bool) -> None:
        """
        Update service statistics.
        
        Args:
            elapsed_ms: Processing time in milliseconds
            success: Whether processing succeeded
        """
        self._stats["total_processing_ms"] += elapsed_ms
        
        if self._stats["total_processed"] > 0:
            alpha = 0.1
            self._stats["average_processing_ms"] = (
                alpha * elapsed_ms +
                (1 - alpha) * self._stats["average_processing_ms"]
            )
    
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
        }
    
    def clear_cache(self) -> None:
        """Clear the image cache."""
        self._cache.clear()
        logger.info("Image cache cleared")
    
    def reset_stats(self) -> None:
        """Reset service statistics."""
        self._stats = {
            "total_processed": 0,
            "total_errors": 0,
            "average_processing_ms": 0.0,
            "total_processing_ms": 0.0,
        }
        self._cache_hits = 0
        self._cache_misses = 0
        logger.info("Image service statistics reset")



