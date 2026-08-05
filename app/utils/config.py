"""
FruitSense AI - Configuration Module

This module provides configuration management for the FruitSense AI system,
loading settings from environment variables and configuration files.
"""

import os
from typing import Any, Dict, Optional, Union
from pathlib import Path
import json
import yaml
from dotenv import load_dotenv
from loguru import logger


class ConfigManager:
    """
    Configuration manager for the FruitSense AI system.
    
    This class handles loading and managing configuration from multiple sources:
    environment variables, JSON files, and YAML files.
    """
    
    _instance = None
    _config: Dict[str, Any] = {}
    _env_prefix: str = "FRUITSENSE_"
    
    def __new__(cls):
        """Singleton pattern implementation."""
        if cls._instance is None:
            cls._instance = super(ConfigManager, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self) -> None:
        """Initialize the configuration manager."""
        if self._initialized:
            return
        
        # Load environment variables
        load_dotenv()
        
        # Load default configuration
        self._load_default_config()
        
        # Load from environment
        self._load_from_env()
        
        self._initialized = True
        logger.info("Configuration manager initialized")
    
    def _load_default_config(self) -> None:
        """Load default configuration."""
        self._config = {
            # Application settings
            "app": {
                "name": "FruitSense AI",
                "version": "1.0.0",
                "debug": False,
                "environment": "production",
                "secret_key": os.getenv("SECRET_KEY", "dev-secret-key"),
            },
            
            # API settings
            "api": {
                "host": "0.0.0.0",
                "port": 8000,
                "workers": 4,
                "cors_origins": [
                    "http://localhost:3000",
                    "http://localhost:3001",
                    "http://localhost:8501",
                ],
                "rate_limit": {
                    "enabled": True,
                    "requests_per_minute": 60,
                },
                "timeout_seconds": 30,
            },
            
            # Model settings
            "models": {
                "yolo": {
                    "model_path": "models/yolo11n.pt",
                    "confidence_threshold": 0.25,
                    "iou_threshold": 0.45,
                    "image_size": 640,
                    "device": "cpu",
                },
                "embedding": {
                    "model_name": "sentence-transformers/all-MiniLM-L6-v2",
                    "batch_size": 32,
                    "max_length": 512,
                    "device": "cpu",
                },
            },
            
            # LLM settings
            "llm": {
                "gemini": {
                    "model": "gemini-2.0-flash",
                    "temperature": 0.7,
                    "max_tokens": 2048,
                    "top_p": 0.95,
                    "top_k": 40,
                },
                "enabled": True,
            },
            
            # RAG settings
            "rag": {
                "chroma_db_path": "data/chromadb",
                "collection_name": "fruit_knowledge",
                "chunk_size": 500,
                "chunk_overlap": 50,
            },
            
            # Storage settings
            "storage": {
                "base_dir": "data",
                "reports_dir": "reports",
                "datasets_dir": "datasets",
                "max_storage_mb": 1024,
                "cleanup_days": 30,
            },
            
            # Logging settings
            "logging": {
                "level": "INFO",
                "format": "{time:YYYY-MM-DD HH:mm:ss} | {level} | {name}:{function}:{line} | {message}",
                "file_rotation": "1 day",
                "file_retention": "30 days",
                "log_dir": "logs",
            },
            
            # Database settings
            "database": {
                "url": "sqlite:///data/fruitsense.db",
                "pool_size": 10,
                "max_overflow": 20,
                "echo": False,
            },
            
            # Monitoring settings
            "monitoring": {
                "enabled": True,
                "metrics_port": 9090,
                "health_check_interval": 60,
            },
        }
    
    def _load_from_env(self) -> None:
        """Load configuration from environment variables."""
        for key, value in os.environ.items():
            if key.startswith(self._env_prefix):
                config_key = key[len(self._env_prefix):].lower()
                self._set_nested_value(config_key, value)
    
    def _set_nested_value(self, key: str, value: Any) -> None:
        """
        Set a nested configuration value.
        
        Args:
            key: Dot-separated key path
            value: Value to set
        """
        keys = key.split(".")
        current = self._config
        
        for k in keys[:-1]:
            if k not in current:
                current[k] = {}
            current = current[k]
        
        # Try to parse value as JSON
        try:
            current[keys[-1]] = json.loads(value)
        except (json.JSONDecodeError, TypeError):
            current[keys[-1]] = value
    
    def load_from_file(self, file_path: Union[str, Path]) -> None:
        """
        Load configuration from a file.
        
        Args:
            file_path: Path to configuration file (JSON or YAML)
            
        Raises:
            FileNotFoundError: If file doesn't exist
            ValueError: If file format is unsupported
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {file_path}")
        
        ext = file_path.suffix.lower()
        
        if ext in [".json"]:
            with open(file_path, 'r') as f:
                config = json.load(f)
        elif ext in [".yaml", ".yml"]:
            with open(file_path, 'r') as f:
                config = yaml.safe_load(f)
        else:
            raise ValueError(f"Unsupported configuration format: {ext}")
        
        # Merge configuration
        self._merge_config(config)
        
        logger.info(f"Loaded configuration from: {file_path}")
    
    def _merge_config(self, config: Dict[str, Any], base: Optional[Dict[str, Any]] = None) -> None:
        """
        Recursively merge configuration dictionaries.
        
        Args:
            config: New configuration
            base: Base configuration (defaults to self._config)
        """
        if base is None:
            base = self._config
        
        for key, value in config.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                self._merge_config(value, base[key])
            else:
                base[key] = value
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get a configuration value.
        
        Args:
            key: Dot-separated key path
            default: Default value if key not found
            
        Returns:
            Any: Configuration value
        """
        keys = key.split(".")
        current = self._config
        
        for k in keys:
            if isinstance(current, dict) and k in current:
                current = current[k]
            else:
                return default
        
        return current
    
    def set(self, key: str, value: Any) -> None:
        """
        Set a configuration value.
        
        Args:
            key: Dot-separated key path
            value: Value to set
        """
        self._set_nested_value(key, value)
    
    def get_all(self) -> Dict[str, Any]:
        """
        Get all configuration.
        
        Returns:
            Dict[str, Any]: Full configuration
        """
        return self._config.copy()
    
    def get_app_config(self) -> Dict[str, Any]:
        """Get application configuration."""
        return self.get("app", {})
    
    def get_api_config(self) -> Dict[str, Any]:
        """Get API configuration."""
        return self.get("api", {})
    
    def get_model_config(self) -> Dict[str, Any]:
        """Get model configuration."""
        return self.get("models", {})
    
    def get_llm_config(self) -> Dict[str, Any]:
        """Get LLM configuration."""
        return self.get("llm", {})
    
    def get_rag_config(self) -> Dict[str, Any]:
        """Get RAG configuration."""
        return self.get("rag", {})
    
    def get_storage_config(self) -> Dict[str, Any]:
        """Get storage configuration."""
        return self.get("storage", {})
    
    def get_logging_config(self) -> Dict[str, Any]:
        """Get logging configuration."""
        return self.get("logging", {})
    
    def get_database_config(self) -> Dict[str, Any]:
        """Get database configuration."""
        return self.get("database", {})
    
    def is_debug(self) -> bool:
        """Check if debug mode is enabled."""
        return self.get("app.debug", False)
    
    def is_production(self) -> bool:
        """Check if running in production mode."""
        return self.get("app.environment", "production") == "production"


# Singleton instance
_config_manager = ConfigManager()


def load_config(file_path: Optional[Union[str, Path]] = None) -> ConfigManager:
    """
    Load configuration.
    
    Args:
        file_path: Optional configuration file path
        
    Returns:
        ConfigManager: Configuration manager instance
    """
    if file_path:
        _config_manager.load_from_file(file_path)
    return _config_manager


def get_config(key: str, default: Any = None) -> Any:
    """
    Get a configuration value.
    
    Args:
        key: Dot-separated key path
        default: Default value if key not found
        
    Returns:
        Any: Configuration value
    """
    return _config_manager.get(key, default)


def get_logger_config() -> Dict[str, Any]:
    """Get logging configuration."""
    return _config_manager.get_logging_config()



