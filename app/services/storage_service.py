"""
FruitSense AI - Storage Service Module

This service provides file storage and management capabilities.
"""

from typing import Optional, Dict, Any
from pathlib import Path
import json
import shutil
from datetime import datetime
from loguru import logger


class StorageConfig:
    """Configuration for storage service."""
    
    def __init__(self, base_dir: str = "data"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)


class StorageService:
    """
    Service for file storage and management.
    """
    
    def __init__(self, config: Optional[StorageConfig] = None):
        self.config = config or StorageConfig()
        self.base_dir = self.config.base_dir
        logger.info(f"StorageService initialized with base_dir: {self.base_dir}")
    
    async def save_file(self, data: bytes, filename: str, subdir: str = "") -> Path:
        """Save a file to storage."""
        save_dir = self.base_dir / subdir if subdir else self.base_dir
        save_dir.mkdir(parents=True, exist_ok=True)
        
        file_path = save_dir / filename
        with open(file_path, "wb") as f:
            f.write(data)
        
        logger.info(f"File saved: {file_path}")
        return file_path
    
    async def load_file(self, filepath: Path) -> bytes:
        """Load a file from storage."""
        with open(filepath, "rb") as f:
            return f.read()
    
    async def delete_file(self, filepath: Path) -> bool:
        """Delete a file from storage."""
        try:
            filepath.unlink()
            return True
        except Exception as e:
            logger.error(f"Failed to delete file: {e}")
            return False
    
    def get_stats(self) -> Dict[str, Any]:
        """Get storage statistics."""
        total_files = sum(1 for _ in self.base_dir.rglob("*") if _.is_file())
        total_size = sum(_.stat().st_size for _ in self.base_dir.rglob("*") if _.is_file())
        
        return {
            "total_files": total_files,
            "total_size_bytes": total_size,
            "base_dir": str(self.base_dir),
        }


__all__ = ["StorageService", "StorageConfig"]



