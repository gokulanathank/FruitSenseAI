"""
FruitSense AI - Embeddings Module

This module provides embedding generation and management for the RAG system,
supporting multiple embedding models and caching.
"""

from typing import List, Dict, Any, Optional, Union
from pathlib import Path
import asyncio
import hashlib
import json
from datetime import datetime
import numpy as np
from loguru import logger
from pydantic import BaseModel, Field

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    logger.warning("sentence-transformers not available. Install with: pip install sentence-transformers")


class EmbeddingModel(str):
    """Available embedding models."""
    ALL_MINILM_L6_V2 = "sentence-transformers/all-MiniLM-L6-v2"
    ALL_MINILM_L12_V2 = "sentence-transformers/all-MiniLM-L12-v2"
    ALL_MPNET_BASE_V2 = "sentence-transformers/all-mpnet-base-v2"
    MULTILINGUAL_E5_SMALL = "intfloat/multilingual-e5-small"
    MULTILINGUAL_E5_BASE = "intfloat/multilingual-e5-base"


class EmbeddingConfig(BaseModel):
    """Configuration for embedding manager."""
    
    model_name: str = Field(EmbeddingModel.ALL_MINILM_L6_V2, description="Embedding model name")
    cache_dir: Path = Field(Path("data/embeddings_cache"), description="Cache directory")
    batch_size: int = Field(32, description="Batch size for encoding")
    max_length: int = Field(512, description="Maximum sequence length")
    device: str = Field("cpu", description="Device to use (cpu/cuda)")
    normalize_embeddings: bool = Field(True, description="Normalize embeddings")
    use_cache: bool = Field(True, description="Use embedding cache")
    cache_ttl_days: int = Field(30, description="Cache TTL in days")
    
    class Config:
        arbitrary_types_allowed = True


class CachedEmbedding(BaseModel):
    """Model for cached embedding."""
    
    text_hash: str = Field(..., description="Hash of the text")
    embedding: List[float] = Field(..., description="Embedding vector")
    model_name: str = Field(..., description="Model used")
    created_at: datetime = Field(default_factory=datetime.now, description="Creation timestamp")


class EmbeddingManager:
    """
    Manager for generating and caching embeddings.
    
    This class handles embedding generation using Sentence Transformers
    with caching support to avoid recomputing embeddings.
    """
    
    def __init__(self, config: Optional[Union[Dict[str, Any], EmbeddingConfig]] = None) -> None:
        """
        Initialize the embedding manager.
        
        Args:
            config: Configuration dictionary or EmbeddingConfig
            
        Raises:
            ImportError: If sentence-transformers is not installed
        """
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ImportError(
                "sentence-transformers is required for embeddings. "
                "Install with: pip install sentence-transformers"
            )
        
        if isinstance(config, dict):
            self._config = EmbeddingConfig(**config)
        elif config is None:
            self._config = EmbeddingConfig()
        else:
            self._config = config
        
        # Create cache directory
        self._config.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize model
        self._model = None
        self._initialize_model()
        
        # Cache
        self._cache: Dict[str, CachedEmbedding] = {}
        self._cache_hits = 0
        self._cache_misses = 0
        self._load_cache()
        
        # Statistics
        self._stats = {
            "total_embeddings_generated": 0,
            "total_embeddings_cached": 0,
            "average_generation_time_ms": 0.0,
        }
        
        logger.info(
            f"EmbeddingManager initialized with model: {self._config.model_name} "
            f"(dimension: {self._get_embedding_dimension()})"
        )
    
    def _initialize_model(self) -> None:
        """Initialize the sentence transformer model."""
        try:
            self._model = SentenceTransformer(
                self._config.model_name,
                device=self._config.device,
            )
            logger.info(f"Loaded embedding model: {self._config.model_name}")
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            raise
    
    def _get_embedding_dimension(self) -> int:
        """
        Get the embedding dimension.
        
        Returns:
            int: Embedding dimension
        """
        if self._model:
            return self._model.get_sentence_embedding_dimension()
        return 384  # Default for MiniLM-L6-v2
    
    def _load_cache(self) -> None:
        """Load cached embeddings from disk."""
        cache_file = self._config.cache_dir / "embeddings_cache.json"
        
        if cache_file.exists():
            try:
                with open(cache_file, 'r') as f:
                    data = json.load(f)
                
                for key, value in data.items():
                    # Convert datetime strings back
                    value["created_at"] = datetime.fromisoformat(value["created_at"])
                    self._cache[key] = CachedEmbedding(**value)
                
                logger.info(f"Loaded {len(self._cache)} cached embeddings")
                
            except Exception as e:
                logger.error(f"Failed to load embedding cache: {e}")
                self._cache = {}
    
    def _save_cache(self) -> None:
        """Save cached embeddings to disk."""
        try:
            cache_file = self._config.cache_dir / "embeddings_cache.json"
            
            # Convert to serializable format
            data = {}
            for key, value in self._cache.items():
                data[key] = {
                    "text_hash": value.text_hash,
                    "embedding": value.embedding,
                    "model_name": value.model_name,
                    "created_at": value.created_at.isoformat(),
                }
            
            with open(cache_file, 'w') as f:
                json.dump(data, f, indent=2)
                
        except Exception as e:
            logger.error(f"Failed to save embedding cache: {e}")
    
    def _get_text_hash(self, text: str) -> str:
        """
        Get hash of text for caching.
        
        Args:
            text: Input text
            
        Returns:
            str: Text hash
        """
        return hashlib.md5(text.encode('utf-8')).hexdigest()
    
    def _is_cache_valid(self, cached: CachedEmbedding) -> bool:
        """
        Check if cached embedding is still valid.
        
        Args:
            cached: Cached embedding
            
        Returns:
            bool: Whether cache is valid
        """
        # Check if model matches
        if cached.model_name != self._config.model_name:
            return False
        
        # Check TTL
        age_days = (datetime.now() - cached.created_at).days
        if age_days > self._config.cache_ttl_days:
            return False
        
        return True
    
    async def encode(
        self,
        texts: Union[str, List[str]],
        normalize: Optional[bool] = None,
        batch_size: Optional[int] = None,
    ) -> List[List[float]]:
        """
        Encode texts to embeddings.
        
        Args:
            texts: Single text or list of texts
            normalize: Whether to normalize embeddings
            batch_size: Batch size for encoding
            
        Returns:
            List[List[float]]: Embedding vectors
        """
        start_time = datetime.now()
        
        # Convert single text to list
        if isinstance(texts, str):
            texts = [texts]
            single_input = True
        else:
            single_input = False
        
        # Prepare parameters
        normalize = normalize if normalize is not None else self._config.normalize_embeddings
        batch_size = batch_size or self._config.batch_size
        
        # Check cache for each text
        embeddings = []
        texts_to_encode = []
        cache_indices = []
        
        for i, text in enumerate(texts):
            text_hash = self._get_text_hash(text)
            cache_key = f"{text_hash}_{self._config.model_name}"
            
            if self._config.use_cache and cache_key in self._cache:
                cached = self._cache[cache_key]
                if self._is_cache_valid(cached):
                    embeddings.append(cached.embedding)
                    self._cache_hits += 1
                    continue
            
            # Need to encode this text
            texts_to_encode.append(text)
            cache_indices.append(i)
            self._cache_misses += 1
        
        # Encode texts that weren't in cache
        if texts_to_encode:
            try:
                # Run encoding in thread pool
                encoded = await asyncio.to_thread(
                    self._encode_batch,
                    texts_to_encode,
                    normalize,
                    batch_size,
                )
                
                # Add encoded embeddings to result
                for i, (index, embedding) in enumerate(zip(cache_indices, encoded)):
                    # Insert at the correct position
                    embeddings.insert(index, embedding)
                    
                    # Cache the result
                    if self._config.use_cache:
                        text_hash = self._get_text_hash(texts_to_encode[i])
                        cache_key = f"{text_hash}_{self._config.model_name}"
                        
                        cached = CachedEmbedding(
                            text_hash=text_hash,
                            embedding=embedding,
                            model_name=self._config.model_name,
                        )
                        self._cache[cache_key] = cached
                        self._stats["total_embeddings_cached"] += 1
                
                self._stats["total_embeddings_generated"] += len(texts_to_encode)
                
            except Exception as e:
                logger.error(f"Failed to encode texts: {e}")
                raise
        
        # Save cache
        if self._config.use_cache:
            self._save_cache()
        
        # Update statistics
        elapsed_ms = (datetime.now() - start_time).total_seconds() * 1000
        self._update_stats(elapsed_ms, len(texts))
        
        # Return single embedding if single input
        if single_input and embeddings:
            return [embeddings[0]]
        
        return embeddings
    
    def _encode_batch(
        self,
        texts: List[str],
        normalize: bool,
        batch_size: int,
    ) -> List[List[float]]:
        """
        Encode a batch of texts synchronously.
        
        Args:
            texts: List of texts
            normalize: Whether to normalize embeddings
            batch_size: Batch size
            
        Returns:
            List[List[float]]: Embedding vectors
        """
        if not self._model:
            raise RuntimeError("Model not initialized")
        
        # Encode with the model
        embeddings = self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=normalize,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        
        # Convert numpy arrays to lists
        return embeddings.tolist()
    
    async def encode_query(self, query: str) -> List[float]:
        """
        Encode a query string.
        
        Args:
            query: Query text
            
        Returns:
            List[float]: Query embedding
        """
        embeddings = await self.encode(query)
        return embeddings[0]
    
    async def encode_documents(self, documents: List[str]) -> List[List[float]]:
        """
        Encode multiple documents.
        
        Args:
            documents: List of document texts
            
        Returns:
            List[List[float]]: Document embeddings
        """
        return await self.encode(documents)
    
    def _update_stats(self, elapsed_ms: float, count: int) -> None:
        """
        Update service statistics.
        
        Args:
            elapsed_ms: Processing time in milliseconds
            count: Number of embeddings generated
        """
        if count > 0:
            avg_time = elapsed_ms / count
            if self._stats["total_embeddings_generated"] > 0:
                alpha = 0.1
                self._stats["average_generation_time_ms"] = (
                    alpha * avg_time +
                    (1 - alpha) * self._stats["average_generation_time_ms"]
                )
            else:
                self._stats["average_generation_time_ms"] = avg_time
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get service statistics.
        
        Returns:
            Dict[str, Any]: Statistics
        """
        total_requests = self._cache_hits + self._cache_misses
        
        return {
            **self._stats,
            "model_name": self._config.model_name,
            "embedding_dimension": self._get_embedding_dimension(),
            "cache_size": len(self._cache),
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
            "cache_hit_rate": (
                self._cache_hits / total_requests if total_requests > 0 else 0.0
            ),
            "device": self._config.device,
            "max_length": self._config.max_length,
        }
    
    def clear_cache(self) -> None:
        """Clear the embedding cache."""
        self._cache.clear()
        self._cache_hits = 0
        self._cache_misses = 0
        
        # Remove cache file
        cache_file = self._config.cache_dir / "embeddings_cache.json"
        if cache_file.exists():
            cache_file.unlink()
        
        logger.info("Embedding cache cleared")
    
    def reset_stats(self) -> None:
        """Reset service statistics."""
        self._stats = {
            "total_embeddings_generated": 0,
            "total_embeddings_cached": 0,
            "average_generation_time_ms": 0.0,
        }
        logger.info("Embedding statistics reset")
    
    def get_embedding_dimension(self) -> int:
        """
        Get the embedding dimension.
        
        Returns:
            int: Embedding dimension
        """
        return self._get_embedding_dimension()
    
    def __repr__(self) -> str:
        """String representation of the manager."""
        return (
            f"EmbeddingManager(model={self._config.model_name}, "
            f"dim={self._get_embedding_dimension()}, "
            f"cache={len(self._cache)})"
        )



