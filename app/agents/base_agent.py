"""
FruitSense AI - Base Agent Module

This module defines the abstract base class that all AI agents must inherit from.
It provides common functionality including logging, configuration, and error handling,
while enforcing a consistent interface through abstract methods.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Union
from pathlib import Path
from datetime import datetime
from loguru import logger
from pydantic import BaseModel, Field


class AgentConfig(BaseModel):
    """Configuration model for agent initialization."""
    
    agent_id: str = Field(..., description="Unique identifier for the agent")
    name: str = Field(..., description="Human-readable agent name")
    enabled: bool = Field(True, description="Whether the agent is enabled")
    timeout_seconds: int = Field(30, description="Maximum execution time in seconds")
    retry_count: int = Field(3, description="Number of retry attempts on failure")
    log_level: str = Field("INFO", description="Logging level for this agent")
    cache_enabled: bool = Field(True, description="Whether to cache results")
    cache_ttl_seconds: int = Field(3600, description="Cache time-to-live in seconds")
    
    class Config:
        """Pydantic configuration."""
        frozen = True
        extra = "allow"


class AgentResult(BaseModel):
    """Standard result model for all agent operations."""
    
    success: bool = Field(..., description="Whether the operation succeeded")
    data: Optional[Dict[str, Any]] = Field(None, description="Result data")
    error: Optional[str] = Field(None, description="Error message if any")
    execution_time_ms: float = Field(..., description="Execution time in milliseconds")
    timestamp: datetime = Field(default_factory=datetime.now, description="Result timestamp")
    agent_id: str = Field(..., description="ID of the agent that generated this result")
    
    class Config:
        """Pydantic configuration."""
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class BaseAgent(ABC):
    """
    Abstract base class for all FruitSense AI agents.
    
    All concrete agent implementations must inherit from this class and
    implement the abstract methods defined below.
    """
    
    def __init__(self, config: Union[Dict[str, Any], AgentConfig]) -> None:
        """
        Initialize the agent with the provided configuration.
        
        Args:
            config: Agent configuration as dictionary or AgentConfig object
            
        Raises:
            ValueError: If configuration validation fails
        """
        self._setup_logging()
        
        if isinstance(config, dict):
            try:
                self._config = AgentConfig(**config)
            except Exception as e:
                logger.error(f"Failed to validate agent configuration: {e}")
                raise ValueError(f"Invalid agent configuration: {e}")
        else:
            self._config = config
            
        self._cache: Dict[str, tuple[Any, datetime]] = {}
        self._metrics: Dict[str, Any] = {
            "total_operations": 0,
            "successful_operations": 0,
            "failed_operations": 0,
            "average_execution_time_ms": 0.0,
            "last_operation": None,
        }
        
        logger.info(f"Agent '{self._config.name}' (ID: {self._config.agent_id}) initialized successfully")
    
    def _setup_logging(self) -> None:
        """Configure logging for the agent."""
        # Add agent-specific context to logs
        logger.configure(
            extra={"agent_id": getattr(self, "_config", None) and self._config.agent_id or "unknown"}
        )
    
    @abstractmethod
    async def process(self, input_data: Dict[str, Any]) -> AgentResult:
        """
        Process the input data and return results.
        
        This is the main method that all agents must implement.
        
        Args:
            input_data: Dictionary containing input data for processing
            
        Returns:
            AgentResult: Standardized result containing the agent's output
            
        Raises:
            NotImplementedError: If not implemented by subclass
        """
        raise NotImplementedError("Subclasses must implement process() method")
    
    @abstractmethod
    def validate_input(self, input_data: Dict[str, Any]) -> bool:
        """
        Validate input data before processing.
        
        Args:
            input_data: Dictionary containing input data to validate
            
        Returns:
            bool: True if valid, False otherwise
            
        Raises:
            NotImplementedError: If not implemented by subclass
        """
        raise NotImplementedError("Subclasses must implement validate_input() method")
    
    @abstractmethod
    def get_required_inputs(self) -> set:
        """
        Get the set of required input keys for this agent.
        
        Returns:
            set: Set of required input keys
            
        Raises:
            NotImplementedError: If not implemented by subclass
        """
        raise NotImplementedError("Subclasses must implement get_required_inputs() method")
    
    def log_info(self, message: str, **kwargs) -> None:
        """
        Log an info message with agent context.
        
        Args:
            message: The message to log
            **kwargs: Additional context to include in the log
        """
        logger.info(f"[{self._config.name}] {message}", **kwargs)
    
    def log_error(self, message: str, **kwargs) -> None:
        """
        Log an error message with agent context.
        
        Args:
            message: The message to log
            **kwargs: Additional context to include in the log
        """
        logger.error(f"[{self._config.name}] {message}", **kwargs)
    
    def log_warning(self, message: str, **kwargs) -> None:
        """
        Log a warning message with agent context.
        
        Args:
            message: The message to log
            **kwargs: Additional context to include in the log
        """
        logger.warning(f"[{self._config.name}] {message}", **kwargs)
    
    def log_debug(self, message: str, **kwargs) -> None:
        """
        Log a debug message with agent context.
        
        Args:
            message: The message to log
            **kwargs: Additional context to include in the log
        """
        logger.debug(f"[{self._config.name}] {message}", **kwargs)
    
    def cache_result(self, key: str, value: Any) -> None:
        """
        Cache a result for future use.
        
        Args:
            key: Cache key (usually input hash)
            value: Value to cache
        """
        if self._config.cache_enabled:
            self._cache[key] = (value, datetime.now())
            self.log_debug(f"Cached result for key: {key[:20]}...")
    
    def get_cached_result(self, key: str) -> Optional[Any]:
        """
        Get a cached result if available and not expired.
        
        Args:
            key: Cache key
            
        Returns:
            Optional[Any]: Cached value or None if not found/expired
        """
        if not self._config.cache_enabled:
            return None
            
        if key not in self._cache:
            return None
            
        value, timestamp = self._cache[key]
        age_seconds = (datetime.now() - timestamp).total_seconds()
        
        if age_seconds > self._config.cache_ttl_seconds:
            del self._cache[key]
            self.log_debug(f"Cache expired for key: {key[:20]}...")
            return None
            
        self.log_debug(f"Cache hit for key: {key[:20]}...")
        return value
    
    def update_metrics(self, success: bool, execution_time_ms: float) -> None:
        """
        Update agent performance metrics.
        
        Args:
            success: Whether the operation succeeded
            execution_time_ms: Execution time in milliseconds
        """
        self._metrics["total_operations"] += 1
        
        if success:
            self._metrics["successful_operations"] += 1
        else:
            self._metrics["failed_operations"] += 1
            
        # Update average execution time (exponential moving average)
        current_avg = self._metrics["average_execution_time_ms"]
        if self._metrics["total_operations"] == 1:
            self._metrics["average_execution_time_ms"] = execution_time_ms
        else:
            alpha = 0.1  # Smoothing factor
            self._metrics["average_execution_time_ms"] = (
                alpha * execution_time_ms + (1 - alpha) * current_avg
            )
            
        self._metrics["last_operation"] = datetime.now()
    
    def get_metrics(self) -> Dict[str, Any]:
        """
        Get current agent metrics.
        
        Returns:
            Dict[str, Any]: Agent performance metrics
        """
        return self._metrics.copy()
    
    @property
    def config(self) -> AgentConfig:
        """Get the agent configuration."""
        return self._config
    
    @property
    def agent_id(self) -> str:
        """Get the agent ID."""
        return self._config.agent_id
    
    @property
    def agent_name(self) -> str:
        """Get the agent name."""
        return self._config.name
    
    def __repr__(self) -> str:
        """String representation of the agent."""
        return f"{self.__class__.__name__}(id={self.agent_id}, name={self.agent_name})"



