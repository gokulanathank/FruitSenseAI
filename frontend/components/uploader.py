"""
FruitSense AI - Uploader Component

This module provides a professional, reusable image upload component
with drag-and-drop support, file validation, and image preview.

Author: FruitSense AI Team
Version: 1.0.0
"""

import streamlit as st
from typing import Optional, Tuple, Dict, Any, Union, List
from PIL import Image
import io
import base64
from pathlib import Path
import hashlib
from datetime import datetime
import re

# ============================================================
# Constants and Configuration
# ============================================================

class UploaderConfig:
    """Configuration for the uploader component."""
    
    # Supported formats
    SUPPORTED_FORMATS: List[str] = ["jpg", "jpeg", "png", "webp", "bmp"]
    SUPPORTED_MIME_TYPES: List[str] = [
        "image/jpeg",
        "image/png",
        "image/webp",
        "image/bmp",
    ]
    
    # File size limits
    MAX_FILE_SIZE_MB: int = 20
    MAX_FILE_SIZE_BYTES: int = MAX_FILE_SIZE_MB * 1024 * 1024
    
    # Image dimensions
    MAX_IMAGE_WIDTH: int = 4096
    MAX_IMAGE_HEIGHT: int = 4096
    MIN_IMAGE_WIDTH: int = 50
    MIN_IMAGE_HEIGHT: int = 50
    
    # UI Text
    DRAG_AND_DROP_TEXT: str = "📸 Drag and drop an image here"
    BROWSE_TEXT: str = "Browse Files"
    MAX_FILE_TEXT: str = f"Maximum file size: {MAX_FILE_SIZE_MB}MB"
    SUPPORTED_FORMATS_TEXT: str = f"Supported formats: {', '.join(f.upper() for f in SUPPORTED_FORMATS)}"


class UploadStatus:
    """Upload status constants."""
    IDLE = "idle"
    LOADING = "loading"
    SUCCESS = "success"
    ERROR = "error"


# ============================================================
# Data Models
# ============================================================

class UploadedImage:
    """
    Data class for uploaded image information.
    
    Attributes:
        image: PIL Image object
        bytes: Raw image bytes
        filename: Original filename
        format: Image format
        size_bytes: File size in bytes
        width: Image width in pixels
        height: Image height in pixels
        hash: SHA-256 hash of image
        metadata: Additional metadata
    """
    
    def __init__(
        self,
        image: Image.Image,
        bytes_data: bytes,
        filename: str,
        format: str,
        size_bytes: int,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Initialize an UploadedImage instance.
        
        Args:
            image: PIL Image object
            bytes_data: Raw image bytes
            filename: Original filename
            format: Image format
            size_bytes: File size in bytes
            metadata: Optional metadata
        """
        self.image = image
        self.bytes = bytes_data
        self.filename = filename
        self.format = format.lower()
        self.size_bytes = size_bytes
        self.width = image.width
        self.height = image.height
        self.metadata = metadata or {}
        self.hash = self._calculate_hash()
        self.timestamp = datetime.now()
    
    def _calculate_hash(self) -> str:
        """Calculate SHA-256 hash of the image."""
        return hashlib.sha256(self.bytes).hexdigest()[:16]
    
    def to_base64(self) -> str:
        """Convert image to base64 string."""
        return base64.b64encode(self.bytes).decode('utf-8')
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "filename": self.filename,
            "format": self.format,
            "size_bytes": self.size_bytes,
            "width": self.width,
            "height": self.height,
            "hash": self.hash,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata,
        }
    
    def get_size_mb(self) -> float:
        """Get file size in megabytes."""
        return self.size_bytes / (1024 * 1024)
    
    def get_aspect_ratio(self) -> float:
        """Get image aspect ratio."""
        return self.width / self.height if self.height > 0 else 0
    
    def __repr__(self) -> str:
        """String representation."""
        return f"UploadedImage(filename={self.filename}, size={self.get_size_mb():.2f}MB, {self.width}x{self.height})"


class UploadResult:
    """
    Result of an upload operation.
    
    Attributes:
        success: Whether upload succeeded
        image: UploadedImage object if successful
        error: Error message if failed
        status: Upload status
    """
    
    def __init__(
        self,
        success: bool,
        image: Optional[UploadedImage] = None,
        error: Optional[str] = None,
        status: str = UploadStatus.IDLE,
    ) -> None:
        """
        Initialize an UploadResult instance.
        
        Args:
            success: Whether upload succeeded
            image: UploadedImage object if successful
            error: Error message if failed
            status: Upload status
        """
        self.success = success
        self.image = image
        self.error = error
        self.status = status
    
    @classmethod
    def success(cls, image: UploadedImage) -> "UploadResult":
        """Create a success result."""
        return cls(success=True, image=image, status=UploadStatus.SUCCESS)
    
    @classmethod
    def error(cls, message: str) -> "UploadResult":
        """Create an error result."""
        return cls(success=False, error=message, status=UploadStatus.ERROR)
    
    @classmethod
    def idle(cls) -> "UploadResult":
        """Create an idle result."""
        return cls(success=False, status=UploadStatus.IDLE)


# ============================================================
# Validation Functions
# ============================================================

class ImageValidator:
    """
    Utility class for validating uploaded images.
    
    This class provides static methods for validating image files
    against various criteria including format, size, and dimensions.
    """
    
    @staticmethod
    def validate_format(filename: str) -> Tuple[bool, Optional[str]]:
        """
        Validate image file format.
        
        Args:
            filename: Original filename
            
        Returns:
            Tuple[bool, Optional[str]]: (is_valid, error_message)
        """
        # Extract extension
        extension = Path(filename).suffix.lower().lstrip('.')
        
        if not extension:
            return False, "File has no extension. Please use a supported image format."
        
        if extension not in UploaderConfig.SUPPORTED_FORMATS:
            return False, f"Unsupported format: {extension.upper()}. Supported: {', '.join(f.upper() for f in UploaderConfig.SUPPORTED_FORMATS)}"
        
        return True, None
    
    @staticmethod
    def validate_size(file_bytes: bytes) -> Tuple[bool, Optional[str]]:
        """
        Validate file size.
        
        Args:
            file_bytes: Raw file bytes
            
        Returns:
            Tuple[bool, Optional[str]]: (is_valid, error_message)
        """
        size_bytes = len(file_bytes)
        size_mb = size_bytes / (1024 * 1024)
        
        if size_bytes == 0:
            return False, "File is empty. Please upload a valid image."
        
        if size_bytes > UploaderConfig.MAX_FILE_SIZE_BYTES:
            return False, f"File size ({size_mb:.2f}MB) exceeds maximum ({UploaderConfig.MAX_FILE_SIZE_MB}MB)"
        
        return True, None
    
    @staticmethod
    def validate_dimensions(image: Image.Image) -> Tuple[bool, Optional[str]]:
        """
        Validate image dimensions.
        
        Args:
            image: PIL Image object
            
        Returns:
            Tuple[bool, Optional[str]]: (is_valid, error_message)
        """
        width, height = image.size
        
        if width < UploaderConfig.MIN_IMAGE_WIDTH or height < UploaderConfig.MIN_IMAGE_HEIGHT:
            return False, f"Image too small. Minimum: {UploaderConfig.MIN_IMAGE_WIDTH}x{UploaderConfig.MIN_IMAGE_HEIGHT}"
        
        if width > UploaderConfig.MAX_IMAGE_WIDTH or height > UploaderConfig.MAX_IMAGE_HEIGHT:
            return False, f"Image too large. Maximum: {UploaderConfig.MAX_IMAGE_WIDTH}x{UploaderConfig.MAX_IMAGE_HEIGHT}"
        
        return True, None
    
    @staticmethod
    def validate_image(
        file_bytes: bytes,
        filename: str,
    ) -> Tuple[bool, Optional[str], Optional[Image.Image]]:
        """
        Validate an uploaded image file.
        
        Args:
            file_bytes: Raw file bytes
            filename: Original filename
            
        Returns:
            Tuple[bool, Optional[str], Optional[Image.Image]]: 
                (is_valid, error_message, pil_image)
        """
        # Check format
        is_valid, error = ImageValidator.validate_format(filename)
        if not is_valid:
            return False, error, None
        
        # Check size
        is_valid, error = ImageValidator.validate_size(file_bytes)
        if not is_valid:
            return False, error, None
        
        # Try to open image
        try:
            image = Image.open(io.BytesIO(file_bytes))
        except Exception as e:
            return False, f"Failed to open image: {str(e)}", None
        
        # Check dimensions
        is_valid, error = ImageValidator.validate_dimensions(image)
        if not is_valid:
            return False, error, None
        
        return True, None, image


# ============================================================
# Main Uploader Component
# ============================================================

class Uploader:
    """
    Professional image upload component for Streamlit.
    
    This class provides a complete image upload interface with drag-and-drop
    support, file validation, preview, and error handling.
    
    Example:
        >>> uploader = Uploader()
        >>> result = uploader.render(key="main_uploader")
        >>> if result.success:
        ...     image = result.image
        ...     # Use the uploaded image
    """
    
    def __init__(self) -> None:
        """Initialize the uploader component."""
        self._config = UploaderConfig()
        self._validator = ImageValidator()
    
    def render(
        self,
        key: str = "image_uploader",
        label: Optional[str] = None,
        accept_multiple: bool = False,
        max_files: int = 1,
        show_preview: bool = True,
        show_metadata: bool = True,
        on_upload_callback: Optional[callable] = None,
    ) -> UploadResult:
        """
        Render the uploader component.
        
        Args:
            key: Unique key for the uploader instance
            label: Optional custom label
            accept_multiple: Whether to accept multiple files
            max_files: Maximum number of files (if accept_multiple)
            show_preview: Whether to show image preview
            show_metadata: Whether to show image metadata
            on_upload_callback: Optional callback on successful upload
            
        Returns:
            UploadResult: Upload operation result
        """
        try:
            # Initialize session state for this uploader
            state_key = f"uploader_state_{key}"
            if state_key not in st.session_state:
                st.session_state[state_key] = {
                    "uploaded": False,
                    "image_data": None,
                    "filename": None,
                }
            
            # Render the upload area
            result = self._render_upload_area(
                key=key,
                label=label,
                accept_multiple=accept_multiple,
                max_files=max_files,
            )
            
            # If upload succeeded, process the file
            if result.success and result.image:
                # Update session state
                st.session_state[state_key]["uploaded"] = True
                st.session_state[state_key]["image_data"] = result.image
                st.session_state[state_key]["filename"] = result.image.filename
                
                # Show preview if requested
                if show_preview:
                    self._render_preview(result.image)
                
                # Show metadata if requested
                if show_metadata:
                    self._render_metadata(result.image)
                
                # Call callback if provided
                if on_upload_callback:
                    on_upload_callback(result.image)
            
            return result
            
        except Exception as e:
            st.error(f"Uploader error: {str(e)}")
            return UploadResult.error(f"Upload failed: {str(e)}")
    
    def _render_upload_area(
        self,
        key: str,
        label: Optional[str],
        accept_multiple: bool,
        max_files: int,
    ) -> UploadResult:
        """
        Render the file upload area.
        
        Args:
            key: Unique key for the uploader
            label: Optional custom label
            accept_multiple: Whether to accept multiple files
            max_files: Maximum number of files
            
        Returns:
            UploadResult: Upload operation result
        """
        # Custom label
        if label is None:
            label = f"{UploaderConfig.DRAG_AND_DROP_TEXT}\n\n{UploaderConfig.SUPPORTED_FORMATS_TEXT}\n{UploaderConfig.MAX_FILE_TEXT}"
        
        # Supported file types
        file_types = [f".{fmt}" for fmt in UploaderConfig.SUPPORTED_FORMATS]
        mime_types = UploaderConfig.SUPPORTED_MIME_TYPES
        
        # Create upload area with custom styling
        st.markdown(self._get_upload_styles(), unsafe_allow_html=True)
        
        # Use file_uploader with custom styling
        uploaded_files = st.file_uploader(
            label=label,
            type=file_types,
            accept_multiple_files=accept_multiple,
            key=key,
            help=f"Supported formats: {', '.join(f.upper() for f in UploaderConfig.SUPPORTED_FORMATS)}",
        )
        
        # Handle upload
        if uploaded_files is not None:
            # Single file case
            if not accept_multiple:
                return self._process_single_file(uploaded_files)
            else:
                # Multiple files case
                return self._process_multiple_files(uploaded_files, max_files)
        
        return UploadResult.idle()
    
    def _process_single_file(self, uploaded_file) -> UploadResult:
        """
        Process a single uploaded file.
        
        Args:
            uploaded_file: Streamlit uploaded file object
            
        Returns:
            UploadResult: Upload operation result
        """
        # Read file
        try:
            file_bytes = uploaded_file.getvalue()
            filename = uploaded_file.name
        except Exception as e:
            return UploadResult.error(f"Failed to read file: {str(e)}")
        
        # Validate image
        is_valid, error, pil_image = self._validator.validate_image(file_bytes, filename)
        if not is_valid:
            return UploadResult.error(error)
        
        # Get format
        format = Path(filename).suffix.lower().lstrip('.')
        
        # Create UploadedImage
        image = UploadedImage(
            image=pil_image,
            bytes_data=file_bytes,
            filename=filename,
            format=format,
            size_bytes=len(file_bytes),
        )
        
        return UploadResult.success(image)
    
    def _process_multiple_files(self, uploaded_files: List, max_files: int) -> UploadResult:
        """
        Process multiple uploaded files.
        
        Args:
            uploaded_files: List of Streamlit uploaded file objects
            max_files: Maximum number of files allowed
            
        Returns:
            UploadResult: Upload operation result
        """
        if len(uploaded_files) > max_files:
            return UploadResult.error(f"Too many files. Maximum: {max_files}")
        
        images = []
        errors = []
        
        for file in uploaded_files:
            # Process each file
            result = self._process_single_file(file)
            if result.success:
                images.append(result.image)
            else:
                errors.append(result.error)
        
        if images:
            # Return the first image for simplicity
            # In a full implementation, this could handle multiple
            return UploadResult.success(images[0])
        else:
            return UploadResult.error(errors[0] if errors else "No valid images uploaded")
    
    def _render_preview(self, image: UploadedImage) -> None:
        """
        Render image preview with controls.
        
        Args:
            image: UploadedImage object
        """
        st.markdown("#### 📷 Image Preview")
        
        # Create columns for preview and controls
        col1, col2 = st.columns([3, 1])
        
        with col1:
            # Display image with max width
            st.image(
                image.image,
                caption=f"{image.filename}",
                use_container_width=True,
            )
        
        with col2:
            # Zoom controls (placeholder for future enhancement)
            st.markdown("**Controls**")
            st.caption("🔍 Zoom: Coming soon")
            st.caption("🔄 Rotate: Coming soon")
            
            # Remove button
            if st.button("🗑️ Remove Image", key=f"remove_{image.hash}"):
                # Clear upload state
                st.session_state["uploaded_image"] = None
                st.rerun()
    
    def _render_metadata(self, image: UploadedImage) -> None:
        """
        Render image metadata.
        
        Args:
            image: UploadedImage object
        """
        with st.expander("📊 Image Metadata", expanded=False):
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Dimensions", f"{image.width} × {image.height}")
            with col2:
                st.metric("File Size", f"{image.get_size_mb():.2f} MB")
            with col3:
                st.metric("Format", image.format.upper())
            with col4:
                st.metric("Aspect Ratio", f"{image.get_aspect_ratio():.2f}:1")
            
            # Additional info
            st.caption(f"**Filename:** {image.filename}")
            st.caption(f"**Hash:** {image.hash}")
            st.caption(f"**Uploaded:** {image.timestamp.strftime('%Y-%m-%d %H:%M:%S')}")
    
    def _get_upload_styles(self) -> str:
        """
        Get custom CSS styles for the upload area.
        
        Returns:
            str: CSS styles
        """
        return """
        <style>
        .stFileUploader {
            padding: 20px;
            border: 2px dashed #4CAF50;
            border-radius: 10px;
            background-color: #f8f9fa;
            transition: all 0.3s ease;
        }
        .stFileUploader:hover {
            background-color: #e8f5e9;
            border-color: #2E7D32;
        }
        .stFileUploader > div {
            text-align: center;
        }
        .stFileUploader .stButton {
            margin: 10px auto;
        }
        </style>
        """
    
    def get_uploaded_image(self, key: str = "image_uploader") -> Optional[UploadedImage]:
        """
        Get the uploaded image from session state.
        
        Args:
            key: Uploader instance key
            
        Returns:
            Optional[UploadedImage]: Uploaded image or None
        """
        state_key = f"uploader_state_{key}"
        if state_key in st.session_state:
            return st.session_state[state_key].get("image_data")
        return None
    
    def clear_upload(self, key: str = "image_uploader") -> None:
        """
        Clear the uploaded image from session state.
        
        Args:
            key: Uploader instance key
        """
        state_key = f"uploader_state_{key}"
        if state_key in st.session_state:
            st.session_state[state_key] = {
                "uploaded": False,
                "image_data": None,
                "filename": None,
            }
    
    def is_uploaded(self, key: str = "image_uploader") -> bool:
        """
        Check if an image has been uploaded.
        
        Args:
            key: Uploader instance key
            
        Returns:
            bool: True if image is uploaded
        """
        state_key = f"uploader_state_{key}"
        if state_key in st.session_state:
            return st.session_state[state_key].get("uploaded", False)
        return False


# ============================================================
# Convenience Functions
# ============================================================

def render_uploader(
    key: str = "image_uploader",
    label: Optional[str] = None,
    show_preview: bool = True,
    show_metadata: bool = True,
    on_upload_callback: Optional[callable] = None,
) -> UploadResult:
    """
    Convenience function to render the uploader component.
    
    This is the primary entry point for using the uploader in the application.
    
    Args:
        key: Unique key for the uploader instance
        label: Optional custom label
        show_preview: Whether to show image preview
        show_metadata: Whether to show image metadata
        on_upload_callback: Optional callback on successful upload
        
    Returns:
        UploadResult: Upload operation result
    """
    uploader = Uploader()
    return uploader.render(
        key=key,
        label=label,
        show_preview=show_preview,
        show_metadata=show_metadata,
        on_upload_callback=on_upload_callback,
    )


def get_uploaded_image(key: str = "image_uploader") -> Optional[UploadedImage]:
    """
    Get the uploaded image from session state.
    
    Args:
        key: Uploader instance key
        
    Returns:
        Optional[UploadedImage]: Uploaded image or None
    """
    uploader = Uploader()
    return uploader.get_uploaded_image(key)


def clear_upload(key: str = "image_uploader") -> None:
    """
    Clear the uploaded image.
    
    Args:
        key: Uploader instance key
    """
    uploader = Uploader()
    uploader.clear_upload(key)


def is_uploaded(key: str = "image_uploader") -> bool:
    """
    Check if an image has been uploaded.
    
    Args:
        key: Uploader instance key
        
    Returns:
        bool: True if image is uploaded
    """
    uploader = Uploader()
    return uploader.is_uploaded(key)


# ============================================================
# Component Registration
# ============================================================

__all__ = [
    "Uploader",
    "UploaderConfig",
    "UploadStatus",
    "UploadedImage",
    "UploadResult",
    "ImageValidator",
    "render_uploader",
    "get_uploaded_image",
    "clear_upload",
    "is_uploaded",
]



