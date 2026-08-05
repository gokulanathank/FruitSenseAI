"""
FruitSense AI - Retriever Module

This module provides document retrieval capabilities using ChromaDB
with semantic search and filtering support.
"""

from typing import List, Dict, Any, Optional, Union
from pathlib import Path
import json
import asyncio
from datetime import datetime
from loguru import logger
from pydantic import BaseModel, Field

try:
    import chromadb
    from chromadb.config import Settings
    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False
    logger.warning("chromadb not available. Install with: pip install chromadb")


class RetrievalResult(BaseModel):
    """Model for retrieval results."""
    
    document: str = Field(..., description="Document text")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Document metadata")
    score: float = Field(..., description="Relevance score (0-1)")
    distance: float = Field(..., description="Distance from query")
    index: int = Field(..., description="Index in results")


class RetrievalConfig(BaseModel):
    """Configuration for document retriever."""
    
    chroma_db_path: Path = Field(Path("data/chromadb"), description="ChromaDB path")
    collection_name: str = Field("fruit_knowledge", description="Collection name")
    default_top_k: int = Field(5, description="Default number of results")
    min_score_threshold: float = Field(0.3, description="Minimum similarity score")
    use_metadata_filtering: bool = Field(True, description="Enable metadata filtering")
    
    class Config:
        arbitrary_types_allowed = True


class DocumentRetriever:
    """
    Document retriever for semantic search using ChromaDB.
    
    This class handles document retrieval with semantic search,
    filtering, and relevance scoring.
    """
    
    def __init__(self, config: Optional[Union[Dict[str, Any], RetrievalConfig]] = None) -> None:
        """
        Initialize the document retriever.
        
        Args:
            config: Configuration dictionary or RetrievalConfig
            
        Raises:
            ImportError: If chromadb is not installed
        """
        if not CHROMADB_AVAILABLE:
            raise ImportError(
                "chromadb is required for retrieval. "
                "Install with: pip install chromadb"
            )
        
        if isinstance(config, dict):
            self._config = RetrievalConfig(**config)
        elif config is None:
            self._config = RetrievalConfig()
        else:
            self._config = config
        
        # Initialize ChromaDB
        self._initialize_chromadb()
        
        # Statistics
        self._stats = {
            "total_queries": 0,
            "total_results": 0,
            "average_query_time_ms": 0.0,
        }
        
        logger.info(
            f"DocumentRetriever initialized with collection: {self._config.collection_name} "
            f"({self._collection.count()} documents)"
        )
    
    def _initialize_chromadb(self) -> None:
        """
        Initialize ChromaDB client and collection.
        
        Raises:
            RuntimeError: If initialization fails
        """
        try:
            # Create database directory
            self._config.chroma_db_path.mkdir(parents=True, exist_ok=True)
            
            # Initialize client
            self._client = chromadb.PersistentClient(
                path=str(self._config.chroma_db_path),
                settings=Settings(
                    anonymized_telemetry=False,
                    allow_reset=True,
                )
            )
            
            # Get or create collection
            try:
                self._collection = self._client.get_collection(self._config.collection_name)
            except ValueError:
                self._collection = self._client.create_collection(
                    name=self._config.collection_name,
                    metadata={"hnsw:space": "cosine"},
                )
                
        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB: {e}")
            raise RuntimeError(f"ChromaDB initialization failed: {e}")
    
    async def retrieve(
        self,
        query: str,
        query_embedding: Optional[List[float]] = None,
        top_k: Optional[int] = None,
        metadata_filter: Optional[Dict[str, Any]] = None,
        score_threshold: Optional[float] = None,
    ) -> List[RetrievalResult]:
        """
        Retrieve relevant documents based on a query.
        
        Args:
            query: Search query
            query_embedding: Pre-computed query embedding (optional)
            top_k: Number of results to return
            metadata_filter: Filter by metadata
            score_threshold: Minimum score threshold
            
        Returns:
            List[RetrievalResult]: Retrieved documents with scores
        """
        start_time = datetime.now()
        self._stats["total_queries"] += 1
        
        try:
            top_k = top_k or self._config.default_top_k
            score_threshold = score_threshold or self._config.min_score_threshold
            
            # Prepare where clause for metadata filtering
            where = None
            if metadata_filter and self._config.use_metadata_filtering:
                where = metadata_filter
            
            # Query ChromaDB
            if query_embedding:
                results = self._collection.query(
                    query_embeddings=[query_embedding],
                    n_results=top_k,
                    where=where,
                    include=["documents", "metadatas", "distances"],
                )
            else:
                # Use text query
                results = self._collection.query(
                    query_texts=[query],
                    n_results=top_k,
                    where=where,
                    include=["documents", "metadatas", "distances"],
                )
            
            # Process results
            documents = results.get("documents", [[]])[0] if results.get("documents") else []
            metadatas = results.get("metadatas", [[]])[0] if results.get("metadatas") else []
            distances = results.get("distances", [[]])[0] if results.get("distances") else []
            
            # Convert distance to similarity score (cosine distance)
            results_list = []
            for i, (doc, metadata, distance) in enumerate(zip(documents, metadatas, distances)):
                score = 1.0 - distance  # Convert distance to similarity
                
                if score >= score_threshold:
                    results_list.append(RetrievalResult(
                        document=doc,
                        metadata=metadata or {},
                        score=score,
                        distance=distance,
                        index=i,
                    ))
            
            # Update statistics
            self._stats["total_results"] += len(results_list)
            
            # Update average query time
            elapsed_ms = (datetime.now() - start_time).total_seconds() * 1000
            if self._stats["total_queries"] > 1:
                alpha = 0.1
                self._stats["average_query_time_ms"] = (
                    alpha * elapsed_ms +
                    (1 - alpha) * self._stats["average_query_time_ms"]
                )
            else:
                self._stats["average_query_time_ms"] = elapsed_ms
            
            logger.debug(
                f"Retrieved {len(results_list)} documents for query: {query[:50]}... "
                f"({elapsed_ms:.1f}ms)"
            )
            
            return results_list
            
        except Exception as e:
            logger.error(f"Retrieval failed: {e}", exc_info=True)
            return []
    
    async def retrieve_by_metadata(
        self,
        metadata: Dict[str, Any],
        limit: int = 100,
    ) -> List[RetrievalResult]:
        """
        Retrieve documents by metadata.
        
        Args:
            metadata: Metadata filter
            limit: Maximum number of results
            
        Returns:
            List[RetrievalResult]: Retrieved documents
        """
        try:
            results = self._collection.get(
                where=metadata,
                limit=limit,
                include=["documents", "metadatas"],
            )
            
            documents = results.get("documents", [])
            metadatas = results.get("metadatas", [])
            
            results_list = []
            for i, (doc, meta) in enumerate(zip(documents, metadatas)):
                results_list.append(RetrievalResult(
                    document=doc,
                    metadata=meta or {},
                    score=1.0,  # Metadata retrieval has full relevance
                    distance=0.0,
                    index=i,
                ))
            
            return results_list
            
        except Exception as e:
            logger.error(f"Metadata retrieval failed: {e}", exc_info=True)
            return []
    
    async def retrieve_by_fruit(
        self,
        fruit_name: str,
        top_k: Optional[int] = None,
    ) -> List[RetrievalResult]:
        """
        Retrieve documents about a specific fruit.
        
        Args:
            fruit_name: Name of the fruit
            top_k: Number of results
            
        Returns:
            List[RetrievalResult]: Retrieved documents
        """
        metadata_filter = {"fruit_name": fruit_name.lower()}
        return await self.retrieve(
            query=f"Information about {fruit_name}",
            metadata_filter=metadata_filter,
            top_k=top_k,
        )
    
    async def get_collection_stats(self) -> Dict[str, Any]:
        """
        Get collection statistics.
        
        Returns:
            Dict[str, Any]: Collection statistics
        """
        return {
            "collection_name": self._config.collection_name,
            "document_count": self._collection.count(),
            "chroma_db_path": str(self._config.chroma_db_path),
        }
    
    async def add_documents(
        self,
        documents: List[str],
        embeddings: List[List[float]],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        ids: Optional[List[str]] = None,
    ) -> int:
        """
        Add documents to the collection.
        
        Args:
            documents: List of document texts
            embeddings: List of embeddings
            metadatas: Optional metadata for each document
            ids: Optional IDs for each document
            
        Returns:
            int: Number of documents added
        """
        if len(documents) != len(embeddings):
            raise ValueError("Documents and embeddings must have the same length")
        
        try:
            # Generate IDs if not provided
            if ids is None:
                import uuid
                ids = [str(uuid.uuid4()) for _ in range(len(documents))]
            
            # Generate default metadata if not provided
            if metadatas is None:
                metadatas = [{} for _ in range(len(documents))]
            
            # Add to collection
            self._collection.add(
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas,
                ids=ids,
            )
            
            logger.info(f"Added {len(documents)} documents to collection")
            return len(documents)
            
        except Exception as e:
            logger.error(f"Failed to add documents: {e}")
            raise
    
    async def delete_documents(self, ids: List[str]) -> int:
        """
        Delete documents by ID.
        
        Args:
            ids: List of document IDs
            
        Returns:
            int: Number of documents deleted
        """
        try:
            self._collection.delete(ids=ids)
            logger.info(f"Deleted {len(ids)} documents from collection")
            return len(ids)
        except Exception as e:
            logger.error(f"Failed to delete documents: {e}")
            return 0
    
    async def clear_collection(self) -> int:
        """
        Clear all documents from the collection.
        
        Returns:
            int: Number of documents cleared
        """
        try:
            count = self._collection.count()
            
            if count > 0:
                # Get all IDs
                all_ids = self._collection.get()["ids"]
                self._collection.delete(ids=all_ids)
            
            logger.info(f"Cleared {count} documents from collection")
            return count
            
        except Exception as e:
            logger.error(f"Failed to clear collection: {e}")
            return 0
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get service statistics.
        
        Returns:
            Dict[str, Any]: Statistics
        """
        return {
            **self._stats,
            "collection_size": self._collection.count(),
            "collection_name": self._config.collection_name,
        }
    
    def reset_stats(self) -> None:
        """Reset service statistics."""
        self._stats = {
            "total_queries": 0,
            "total_results": 0,
            "average_query_time_ms": 0.0,
        }
        logger.info("Retriever statistics reset")
    
    def __repr__(self) -> str:
        """String representation of the retriever."""
        return (
            f"DocumentRetriever(collection={self._config.collection_name}, "
            f"documents={self._collection.count()})"
        )



