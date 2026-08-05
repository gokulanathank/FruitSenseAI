"""
FruitSense AI - Image Utils Module

This module provides image processing utilities for the FruitSense AI system.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
from pathlib import Path
import io
import base64
import hashlib
import numpy as np
import cv2
from PIL import Image, ImageEnhance, ImageFilter
from loguru import logger


class ImageUtils:
    """
    Utility class for image processing operations.
    """
    
    @staticmethod
    def load_image(source: Any) -> np.ndarray:
        """
        Load an image from various sources.
        
        Args:
            source: Image source (path, bytes, numpy array, PIL Image)
            
        Returns:
            np.ndarray: Image as numpy array
            
        Raises:
            ValueError: If source type is unsupported
        """
        if isinstance(source, np.ndarray):
            return source
        
        if isinstance(source, Path) or isinstance(source, str):
            image = cv2.imread(str(source))
            if image is None:
                raise ValueError(f"Failed to load image from: {source}")
            return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        if isinstance(source, bytes):
            image_array = np.frombuffer(source, dtype=np.uint8)
            image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("Failed to decode image from bytes")
            return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        if isinstance(source, Image.Image):
            return np.array(source)
        
        raise ValueError(f"Unsupported image source type: {type(source)}")
    
    @staticmethod
    def save_image(
        image: np.ndarray,
        output_path: Union[str, Path],
        quality: int = 85,
        format: str = "jpg"
    ) -> None:
        """
        Save an image to a file.
        
        Args:
            image: Image as numpy array
            output_path: Output file path
            quality: JPEG quality (1-100)
            format: Output format (jpg, png, webp)
        """
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        # Convert RGB to BGR for OpenCV
        if len(image.shape) == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        # Set parameters
        params = []
        if format.lower() in ["jpg", "jpeg"]:
            params = [cv2.IMWRITE_JPEG_QUALITY, quality]
        elif format.lower() == "png":
            params = [cv2.IMWRITE_PNG_COMPRESSION, 9]
        elif format.lower() == "webp":
            params = [cv2.IMWRITE_WEBP_QUALITY, quality]
        
        cv2.imwrite(str(path), image, params)
    
    @staticmethod
    def resize_image(
        image: np.ndarray,
        width: int,
        height: int,
        maintain_aspect: bool = True,
        interpolation: int = cv2.INTER_LANCZOS4
    ) -> np.ndarray:
        """
        Resize an image.
        
        Args:
            image: Input image
            width: Target width
            height: Target height
            maintain_aspect: Maintain aspect ratio
            interpolation: Interpolation method
            
        Returns:
            np.ndarray: Resized image
        """
        h, w = image.shape[:2]
        
        if maintain_aspect:
            ratio = min(width / w, height / h)
            new_width = int(w * ratio)
            new_height = int(h * ratio)
            
            # Resize
            resized = cv2.resize(image, (new_width, new_height), interpolation=interpolation)
            
            # Pad to target size
            result = np.full((height, width, image.shape[2]), 0, dtype=image.dtype)
            x_offset = (width - new_width) // 2
            y_offset = (height - new_height) // 2
            result[y_offset:y_offset + new_height, x_offset:x_offset + new_width] = resized
            return result
        
        return cv2.resize(image, (width, height), interpolation=interpolation)
    
    @staticmethod
    def crop_image(
        image: np.ndarray,
        x: int,
        y: int,
        width: int,
        height: int
    ) -> np.ndarray:
        """
        Crop an image.
        
        Args:
            image: Input image
            x: X coordinate of top-left corner
            y: Y coordinate of top-left corner
            width: Crop width
            height: Crop height
            
        Returns:
            np.ndarray: Cropped image
        """
        return image[y:y + height, x:x + width]
    
    @staticmethod
    def convert_color_space(
        image: np.ndarray,
        target_space: str = "RGB"
    ) -> np.ndarray:
        """
        Convert image color space.
        
        Args:
            image: Input image
            target_space: Target color space (RGB, BGR, HSV, GRAY, LAB)
            
        Returns:
            np.ndarray: Converted image
        """
        if target_space.upper() == "RGB":
            if len(image.shape) == 2:
                return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            if image.shape[2] == 3:
                return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif target_space.upper() == "BGR":
            if len(image.shape) == 2:
                return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            if image.shape[2] == 3:
                return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        elif target_space.upper() == "HSV":
            if len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            return cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        elif target_space.upper() == "GRAY":
            if len(image.shape) == 2:
                return image
            return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        elif target_space.upper() == "LAB":
            if len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            return cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        
        return image
    
    @staticmethod
    def enhance_image(
        image: np.ndarray,
        contrast: float = 1.0,
        brightness: float = 1.0,
        sharpness: float = 1.0
    ) -> np.ndarray:
        """
        Enhance image quality.
        
        Args:
            image: Input image
            contrast: Contrast factor (0.5-2.0)
            brightness: Brightness factor (0.5-2.0)
            sharpness: Sharpness factor (0.5-2.0)
            
        Returns:
            np.ndarray: Enhanced image
        """
        pil_image = Image.fromarray(image)
        
        if contrast != 1.0:
            enhancer = ImageEnhance.Contrast(pil_image)
            pil_image = enhancer.enhance(contrast)
        
        if brightness != 1.0:
            enhancer = ImageEnhance.Brightness(pil_image)
            pil_image = enhancer.enhance(brightness)
        
        if sharpness != 1.0:
            enhancer = ImageEnhance.Sharpness(pil_image)
            pil_image = enhancer.enhance(sharpness)
        
        return np.array(pil_image)
    
    @staticmethod
    def normalize_image(
        image: np.ndarray,
        min_val: float = 0.0,
        max_val: float = 1.0
    ) -> np.ndarray:
        """
        Normalize pixel values.
        
        Args:
            image: Input image
            min_val: Minimum value after normalization
            max_val: Maximum value after normalization
            
        Returns:
            np.ndarray: Normalized image
        """
        if image.dtype == np.uint8:
            image = image.astype(np.float32) / 255.0
        
        return image * (max_val - min_val) + min_val
    
    @staticmethod
    def extract_metadata(image: np.ndarray) -> Dict[str, Any]:
        """
        Extract metadata from an image.
        
        Args:
            image: Input image
            
        Returns:
            Dict[str, Any]: Image metadata
        """
        height, width = image.shape[:2]
        channels = image.shape[2] if len(image.shape) > 2 else 1
        
        return {
            "width": width,
            "height": height,
            "channels": channels,
            "total_pixels": width * height,
            "aspect_ratio": width / height if height > 0 else 0,
            "dtype": str(image.dtype),
            "shape": image.shape,
            "size_bytes": image.nbytes,
        }
    
    @staticmethod
    def image_to_base64(
        image: np.ndarray,
        format: str = "jpeg",
        quality: int = 85
    ) -> str:
        """
        Convert image to base64 string.
        
        Args:
            image: Input image
            format: Output format (jpeg, png, webp)
            quality: Image quality (1-100)
            
        Returns:
            str: Base64 encoded image
        """
        # Convert to PIL
        pil_image = Image.fromarray(image)
        
        # Save to bytes
        buffer = io.BytesIO()
        save_kwargs = {}
        
        if format.lower() == "jpeg":
            save_kwargs["quality"] = quality
            save_kwargs["optimize"] = True
        
        pil_image.save(buffer, format=format.upper(), **save_kwargs)
        
        # Encode to base64
        return base64.b64encode(buffer.getvalue()).decode('utf-8')
    
    @staticmethod
    def base64_to_image(base64_str: str) -> np.ndarray:
        """
        Convert base64 string to image.
        
        Args:
            base64_str: Base64 encoded image
            
        Returns:
            np.ndarray: Decoded image
        """
        # Remove data URL prefix if present
        if base64_str.startswith("data:image"):
            base64_str = base64_str.split(",")[1]
        
        # Decode base64
        image_bytes = base64.b64decode(base64_str)
        
        # Convert to image
        return ImageUtils.load_image(image_bytes)
    
    @staticmethod
    def calculate_image_hash(image: np.ndarray, algorithm: str = "md5") -> str:
        """
        Calculate hash of an image.
        
        Args:
            image: Input image
            algorithm: Hash algorithm
            
        Returns:
            str: Image hash
        """
        hash_func = getattr(hashlib, algorithm, hashlib.md5)
        return hash_func(image.tobytes()).hexdigest()
    
    @staticmethod
    def get_image_dimensions(image: np.ndarray) -> Tuple[int, int]:
        """
        Get image dimensions.
        
        Args:
            image: Input image
            
        Returns:
            Tuple[int, int]: (width, height)
        """
        height, width = image.shape[:2]
        return width, height
    
    @staticmethod
    def is_grayscale(image: np.ndarray) -> bool:
        """
        Check if image is grayscale.
        
        Args:
            image: Input image
            
        Returns:
            bool: True if grayscale
        """
        return len(image.shape) == 2 or (len(image.shape) == 3 and image.shape[2] == 1)


# Convenience functions
def load_image(source: Any) -> np.ndarray:
    """Load an image from various sources."""
    return ImageUtils.load_image(source)


def resize_image(
    image: np.ndarray,
    width: int,
    height: int,
    maintain_aspect: bool = True
) -> np.ndarray:
    """Resize an image."""
    return ImageUtils.resize_image(image, width, height, maintain_aspect)


def crop_image(image: np.ndarray, x: int, y: int, width: int, height: int) -> np.ndarray:
    """Crop an image."""
    return ImageUtils.crop_image(image, x, y, width, height)


def convert_color_space(image: np.ndarray, target_space: str = "RGB") -> np.ndarray:
    """Convert image color space."""
    return ImageUtils.convert_color_space(image, target_space)


def enhance_image(image: np.ndarray, contrast: float = 1.0, brightness: float = 1.0) -> np.ndarray:
    """Enhance image quality."""
    return ImageUtils.enhance_image(image, contrast, brightness)


def normalize_image(image: np.ndarray, min_val: float = 0.0, max_val: float = 1.0) -> np.ndarray:
    """Normalize pixel values."""
    return ImageUtils.normalize_image(image, min_val, max_val)


def extract_metadata(image: np.ndarray) -> Dict[str, Any]:
    """Extract metadata from an image."""
    return ImageUtils.extract_metadata(image)



