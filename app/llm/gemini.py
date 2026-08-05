"""
FruitSense AI - Gemini Client Module

This module provides a wrapper for Google's Gemini API, supporting both
text and vision-based interactions with retry logic and error handling.
"""
import asyncio
import json                    # ✅ Add
from enum import Enum          # ✅ Add

from typing import Any, Dict, List, Optional, Union, AsyncGenerator
from pathlib import Path
import base64
from datetime import datetime

import google.generativeai as genai
from google.generativeai.types import GenerateContentResponse, GenerationConfig
from google.api_core import exceptions

from pydantic import BaseModel, Field, validator
from loguru import logger

from app.agents.base_agent import BaseAgent, AgentResult


class GeminiModel(str, Enum):
    """Available Gemini models."""
    GEMINI_PRO = "gemini-2.0-flash"
    GEMINI_PRO_VISION = "gemini-2.0-flash"
    GEMINI_ULTRA = "gemini-2.5-pro"


class GeminiConfig(BaseModel):
    """Configuration for Gemini client."""
    
    api_key: str = Field(..., description="Google Gemini API key")
    model: GeminiModel = Field(GeminiModel.GEMINI_PRO, description="Model to use")
    temperature: float = Field(0.7, ge=0.0, le=1.0, description="Temperature for generation")
    max_tokens: int = Field(2048, ge=1, le=8192, description="Maximum tokens in response")
    top_p: float = Field(0.95, ge=0.0, le=1.0, description="Top-p sampling")
    top_k: int = Field(40, ge=1, description="Top-k sampling")
    timeout_seconds: int = Field(30, ge=1, description="Request timeout in seconds")
    retry_count: int = Field(3, ge=0, description="Number of retry attempts")
    retry_delay_seconds: int = Field(2, ge=1, description="Delay between retries")
    
    @validator("api_key")
    def validate_api_key(cls, v: str) -> str:
        """Validate that API key is not empty."""
        if not v or not v.strip():
            raise ValueError("API key cannot be empty")
        return v.strip()
    
    class Config:
        frozen = True


class GeminiClient:
    """
    Client for Google Gemini API with support for text and vision interactions.
    
    This client provides a unified interface for interacting with Gemini models,
    with built-in retry logic, error handling, and cost tracking.
    """
    
    def __init__(self, config: Union[Dict[str, Any], GeminiConfig]) -> None:
        """
        Initialize the Gemini client with configuration.
        
        Args:
            config: Configuration dictionary or GeminiConfig object
            
        Raises:
            ValueError: If configuration is invalid
        """
        # Parse configuration
        if isinstance(config, dict):
            try:
                self._config = GeminiConfig(**config)
            except Exception as e:
                logger.error(f"Failed to validate Gemini configuration: {e}")
                raise ValueError(f"Invalid Gemini configuration: {e}")
        else:
            self._config = config
        
        # Initialize Gemini
        self._initialize_gemini()
        
        # Performance tracking
        self._total_tokens_used = 0
        self._total_requests = 0
        self._total_successful_requests = 0
        self._total_failed_requests = 0
        self._average_latency_ms = 0.0
        
        logger.info(
            f"Gemini client initialized with model: {self._config.model.value}, "
            f"temperature: {self._config.temperature}"
        )
    
    def _initialize_gemini(self) -> None:
        """
        Initialize the Google Gemini API client.
        
        Raises:
            ValueError: If initialization fails
        """
        try:
            genai.configure(api_key=self._config.api_key)
            
            # Get the model
            self._model = genai.GenerativeModel(self._config.model.value)
            
            # Test the connection
            test_response = self._model.generate_content(
                "Test connection",
                generation_config=GenerationConfig(
                    temperature=0.1,
                    max_output_tokens=10,
                )
            )
            
            if test_response and test_response.text:
                logger.info("Gemini API connection successful")
            else:
                raise ValueError("Gemini API test failed - no response received")
                
        except Exception as e:
            logger.error(f"Failed to initialize Gemini client: {e}")
            raise ValueError(f"Gemini initialization failed: {e}")
    
    async def generate_text(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        stream: bool = False,
    ) -> Union[str, AsyncGenerator[str, None]]:
        """
        Generate text from a prompt.
        
        Args:
            prompt: The user prompt
            system_prompt: Optional system instructions
            temperature: Optional temperature override
            max_tokens: Optional max tokens override
            top_p: Optional top-p override
            top_k: Optional top-k override
            stream: Whether to stream the response
            
        Returns:
            Union[str, AsyncGenerator[str, None]]: Generated text or stream
            
        Raises:
            Exception: If generation fails
        """
        start_time = datetime.now()
        self._total_requests += 1
        
        try:
            # Prepare generation config
            generation_config = GenerationConfig(
                temperature=temperature or self._config.temperature,
                max_output_tokens=max_tokens or self._config.max_tokens,
                top_p=top_p or self._config.top_p,
                top_k=top_k or self._config.top_k,
            )
            
            # Prepare prompt
            full_prompt = self._prepare_prompt(prompt, system_prompt)
            
            # Generate with retry logic
            for attempt in range(self._config.retry_count + 1):
                try:
                    if stream:
                        return self._stream_response(full_prompt, generation_config)
                    else:
                        response = await asyncio.to_thread(
                            self._model.generate_content,
                            full_prompt,
                            generation_config=generation_config,
                        )
                        
                        # Process response
                        result = self._process_response(response)
                        
                        # Update metrics
                        self._update_metrics(result, start_time, success=True)
                        
                        return result
                        
                except (exceptions.ServiceUnavailable, exceptions.DeadlineExceeded) as e:
                    if attempt < self._config.retry_count:
                        wait_time = self._config.retry_delay_seconds * (attempt + 1)
                        logger.warning(
                            f"Request failed (attempt {attempt + 1}/{self._config.retry_count}): {e}. "
                            f"Retrying in {wait_time}s..."
                        )
                        await asyncio.sleep(wait_time)
                        continue
                    else:
                        raise
                except Exception as e:
                    logger.error(f"Request failed: {e}")
                    raise
            
        except Exception as e:
            self._total_failed_requests += 1
            logger.error(f"Text generation failed: {e}")
            raise
    
    async def generate_with_image(
        self,
        prompt: str,
        image_data: Union[Path, bytes, str],
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
         top_p: Optional[float] = None,
        top_k: Optional[int] = None,
    ) -> str:
        """
        Generate text with image input (vision model).
        
        Args:
            prompt: The user prompt
            image_data: Image data (path, bytes, or base64 string)
            system_prompt: Optional system instructions
            temperature: Optional temperature override
            max_tokens: Optional max tokens override
            
        Returns:
            str: Generated text
            
        Raises:
            ValueError: If image data is invalid
            Exception: If generation fails
        """
        start_time = datetime.now()
        self._total_requests += 1
        
        # Ensure we're using the vision model
        if self._config.model != GeminiModel.GEMINI_PRO_VISION:
            logger.warning(
                f"Current model ({self._config.model.value}) may not support vision. "
                "Consider using GEMINI_PRO_VISION."
            )
        
        try:
            # Load image
            image_part = self._prepare_image(image_data)
            
            # Prepare prompt
            full_prompt = self._prepare_prompt(prompt, system_prompt)
            
            # Prepare generation config
            generation_config = GenerationConfig(
                temperature=temperature or self._config.temperature,
                max_output_tokens=max_tokens or self._config.max_tokens,
                top_p=top_p or self._config.top_p,
                top_k=top_k or self._config.top_k,
            )
            
            # Generate with retry logic
            for attempt in range(self._config.retry_count + 1):
                try:
                    response = await asyncio.to_thread(
                        self._model.generate_content,
                        [full_prompt, image_part],
                        generation_config=generation_config,
                    )
                    
                    # Process response
                    result = self._process_response(response)
                    
                    # Update metrics
                    self._update_metrics(result, start_time, success=True)
                    
                    return result
                    
                except (exceptions.ServiceUnavailable, exceptions.DeadlineExceeded) as e:
                    if attempt < self._config.retry_count:
                        wait_time = self._config.retry_delay_seconds * (attempt + 1)
                        logger.warning(
                            f"Vision request failed (attempt {attempt + 1}): {e}. "
                            f"Retrying in {wait_time}s..."
                        )
                        await asyncio.sleep(wait_time)
                        continue
                    else:
                        raise
                except Exception as e:
                    logger.error(f"Vision request failed: {e}")
                    raise
            
        except Exception as e:
            self._total_failed_requests += 1
            logger.error(f"Vision generation failed: {e}")
            raise
    
    async def _stream_response(
        self,
        prompt: str,
        generation_config: GenerationConfig
    ) -> AsyncGenerator[str, None]:
        """
        Stream a response from the model.
        
        Args:
            prompt: The prompt
            generation_config: Generation configuration
            
        Yields:
            str: Chunks of the response
        """
        try:
            response_stream = await asyncio.to_thread(
                self._model.generate_content,
                prompt,
                generation_config=generation_config,
                stream=True,
            )
            
            for chunk in response_stream:
                if chunk.text:
                    yield chunk.text
                    
        except Exception as e:
            logger.error(f"Streaming failed: {e}")
            raise
    
    def _prepare_prompt(self, prompt: str, system_prompt: Optional[str]) -> str:
        """
        Prepare the full prompt with system instructions.
        
        Args:
            prompt: The user prompt
            system_prompt: Optional system instructions
            
        Returns:
            str: Full prompt
        """
        if system_prompt:
            return f"{system_prompt}\n\n{prompt}"
        return prompt
    
    def _prepare_image(self, image_data: Union[Path, bytes, str]) -> Any:
        """
        Prepare image data for Gemini API.
        
        Args:
            image_data: Image data (path, bytes, or base64 string)
            
        Returns:
            Any: Image part for Gemini
            
        Raises:
            ValueError: If image data is invalid
        """
        try:
            if isinstance(image_data, Path):
                # Read image file
                with open(image_data, "rb") as f:
                    image_bytes = f.read()
                return genai.upload_file(str(image_data))
            elif isinstance(image_data, bytes):
                # Bytes data
                return genai.upload_from_bytes(image_data)
            elif isinstance(image_data, str):
                # Check if it's a path or base64
                if image_data.startswith("data:image") or image_data.startswith("/9j/"):
                    # Base64 encoded image
                    return genai.upload_from_bytes(base64.b64decode(image_data))
                else:
                    # Assume it's a file path
                    path = Path(image_data)
                    if path.exists():
                        with open(path, "rb") as f:
                            image_bytes = f.read()
                        return genai.upload_file(str(path))
                    else:
                        raise ValueError(f"Image file not found: {image_data}")
            else:
                raise ValueError(f"Unsupported image data type: {type(image_data)}")
                
        except Exception as e:
            logger.error(f"Failed to prepare image: {e}")
            raise ValueError(f"Image preparation failed: {e}")
    
    def _process_response(self, response: GenerateContentResponse) -> str:
        """
        Process the Gemini response.
        
        Args:
            response: The response from Gemini
            
        Returns:
            str: Processed text
            
        Raises:
            Exception: If response processing fails
        """
        try:
            # Check for safety ratings
            if hasattr(response, "prompt_feedback") and response.prompt_feedback:
                if response.prompt_feedback.block_reason:
                    logger.warning(
                        f"Response blocked: {response.prompt_feedback.block_reason}"
                    )
                    raise ValueError("Response blocked by safety filters")
            
            # Extract text
            if hasattr(response, "text"):
                return response.text
            else:
                # Handle parts
                parts = []
                if hasattr(response, "parts"):
                    for part in response.parts:
                        if hasattr(part, "text"):
                            parts.append(part.text)
                return " ".join(parts)
                
        except Exception as e:
            logger.error(f"Failed to process response: {e}")
            raise
    
    def _update_metrics(self, result: str, start_time: datetime, success: bool) -> None:
        """
        Update performance metrics.
        
        Args:
            result: The generated result
            start_time: Request start time
            success: Whether the request succeeded
        """
        elapsed_ms = (datetime.now() - start_time).total_seconds() * 1000
        
        # Update latency
        if self._total_successful_requests == 0:
            self._average_latency_ms = elapsed_ms
        else:
            alpha = 0.1
            self._average_latency_ms = (
                alpha * elapsed_ms + (1 - alpha) * self._average_latency_ms
            )
        
        # Update counts
        if success:
            self._total_successful_requests += 1
            # Estimate tokens (rough approximation)
            self._total_tokens_used += len(result.split()) // 2 + len(result) // 4
            
            logger.debug(
                f"Request completed in {elapsed_ms:.1f}ms, "
                f"tokens: ~{len(result.split()) // 2}, "
                f"avg latency: {self._average_latency_ms:.1f}ms"
            )
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get client statistics.
        
        Returns:
            Dict[str, Any]: Client statistics
        """
        success_rate = (
            self._total_successful_requests / self._total_requests
            if self._total_requests > 0
            else 0.0
        )
        
        return {
            "model": self._config.model.value,
            "total_requests": self._total_requests,
            "successful_requests": self._total_successful_requests,
            "failed_requests": self._total_failed_requests,
            "success_rate": success_rate,
            "average_latency_ms": self._average_latency_ms,
            "total_tokens_used": self._total_tokens_used,
            "estimated_cost": self._estimate_cost(),
        }
    
    def _estimate_cost(self) -> float:
        """
        Estimate the cost of API usage.
        
        Returns:
            float: Estimated cost in USD
        """
        # Rough pricing: $0.0001 per 1000 tokens for input, $0.0002 per 1000 tokens for output
        input_cost = self._total_tokens_used * 0.0001 / 1000
        output_cost = self._total_tokens_used * 0.0002 / 1000
        return input_cost + output_cost
    
    def reset_stats(self) -> None:
        """Reset client statistics."""
        self._total_tokens_used = 0
        self._total_requests = 0
        self._total_successful_requests = 0
        self._total_failed_requests = 0
        self._average_latency_ms = 0.0
        logger.info("Client statistics reset")
    
    async def generate_structured(
        self,
        prompt: str,
        schema: Dict[str, Any],
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Generate structured output following a schema.
        
        Args:
            prompt: The user prompt
            schema: Schema for structured output
            system_prompt: Optional system instructions
            temperature: Optional temperature override
            
        Returns:
            Dict[str, Any]: Structured response
        """
        # Add schema instructions to prompt
        schema_prompt = f"""
        {prompt}
        
        Please respond in the following JSON format:
        {json.dumps(schema, indent=2)}
        
        Ensure your response is valid JSON that matches this schema.
        """
        
        if system_prompt:
            system_prompt = f"{system_prompt}\n\nAlways respond with valid JSON."
        else:
            system_prompt = "Always respond with valid JSON."
        
        response = await self.generate_text(
            schema_prompt,
            system_prompt=system_prompt,
            temperature=temperature,
        )
        
        # Parse JSON response
        try:
            # Extract JSON from response
            json_str = self._extract_json(response)
            return json.loads(json_str)
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON response: {e}")
            logger.debug(f"Response: {response}")
            raise ValueError(f"Invalid JSON response: {e}")
    
    def _extract_json(self, text: str) -> str:
        """
        Extract JSON from a text response.
        
        Args:
            text: The response text
            
        Returns:
            str: Extracted JSON string
        """
        # Look for JSON in backticks or braces
        import re
        
        # Try to find JSON in code blocks
        code_block_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if code_block_match:
            return code_block_match.group(1)
        
        # Try to find JSON in braces
        brace_match = re.search(r"(\{.*\})", text, re.DOTALL)
        if brace_match:
            return brace_match.group(1)
        
        # Return as-is if it looks like JSON
        return text.strip()
    
    def __repr__(self) -> str:
        """String representation of the client."""
        return f"GeminiClient(model={self._config.model.value}, requests={self._total_requests})"



