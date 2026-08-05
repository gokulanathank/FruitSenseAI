"""

FruitSense AI - RAG Agent Module




This agent manages Retrieval-Augmented Generation operations using ChromaDB

and Sentence Transformers for semantic search over fruit knowledge.

"""




import asyncio

import hashlib

import json

from typing import Any, Dict, List, Optional, Union

from pathlib import Path

from datetime import datetime

from loguru import logger




from app.agents.base_agent import BaseAgent, AgentResult

from app.schemas.rag import RAGResult, DocumentChunk, SearchResult





class RAGAgent(BaseAgent):

    """

    Agent for RAG operations including document indexing and semantic search.

    

    This agent manages a knowledge base of fruit-related information

    and provides semantic search capabilities for RAG applications.

    """

    

    def __init__(self, config: Dict[str, Any],**kwargs,) -> None:

        """

        Initialize the RAGAgent with configuration.

        

        Args:

            config: Configuration dictionary containing:

                - chroma_db_path: Path to ChromaDB directory

                - embedding_model: Sentence Transformer model name

                - collection_name: Name of the ChromaDB collection

                - chunk_size: Size of text chunks for splitting

                - chunk_overlap: Overlap between chunks

        """

        super().__init__(config)

        self.dependencies = kwargs

        

        # Configuration parameters

        self.db_path = Path(config.get("chroma_db_path", "data/chromadb"))

        self.embedding_model_name = config.get(

            "embedding_model", 

            "sentence-transformers/all-MiniLM-L6-v2"

        )

        self.collection_name = config.get("collection_name", "fruit_knowledge")

        self.chunk_size = config.get("chunk_size", 500)

        self.chunk_overlap = config.get("chunk_overlap", 50)

        

        # Initialize components

        self._embedding_model = None

        self._chroma_client = None

        self._collection = None

        self._initialized = False

        

        # Initialize

        self._initialize()

        

        self.log_info("RAGAgent initialized successfully")

    

    def _initialize(self) -> None:

        """Initialize the RAG components."""

        try:

            # Initialize embedding model

            self._initialize_embeddings()

            

            # Initialize ChromaDB

            self._initialize_chromadb()

            

            self._initialized = True

            self.log_info("RAGAgent initialization complete")

            

        except Exception as e:

            self.log_error(f"Failed to initialize RAGAgent: {e}")

            self._initialized = False

            raise

    

    def _initialize_embeddings(self) -> None:

        """Initialize the sentence transformer model for embeddings."""

        try:

            from sentence_transformers import SentenceTransformer

            

            self._embedding_model = SentenceTransformer(self.embedding_model_name)

            self._embedding_dimension = self._embedding_model.get_sentence_embedding_dimension()

            

            self.log_info(

                f"Loaded embedding model: {self.embedding_model_name} "

                f"(dimension: {self._embedding_dimension})"

            )

        except ImportError:

            self.log_error("sentence-transformers not installed. Install with: pip install sentence-transformers")

            raise

        except Exception as e:

            self.log_error(f"Failed to initialize embedding model: {e}")

            raise

    

    def _initialize_chromadb(self) -> None:

        """Initialize ChromaDB client and collection."""

        try:

            import chromadb

            from chromadb.config import Settings

            

            # Create database directory

            self.db_path.mkdir(parents=True, exist_ok=True)

            

            # Initialize ChromaDB client

            self._chroma_client = chromadb.PersistentClient(

                path=str(self.db_path),

                settings=Settings(

                    anonymized_telemetry=False,

                    allow_reset=True,

                )

            )

            

            # Get or create collection

            self._collection = self._chroma_client.get_or_create_collection(

                name=self.collection_name,

                metadata={"hnsw:space": "cosine"},

            )




            self.log_info(f"Using collection: {self.collection_name}")

            

            count = self._collection.count()

            self.log_info(f"Collection contains {count} documents")

            

        except ImportError:

            self.log_error("chromadb not installed. Install with: pip install chromadb")

            raise

        except Exception as e:

            self.log_error(f"Failed to initialize ChromaDB: {e}")

            raise

    

    async def process(self, input_data: Dict[str, Any]) -> AgentResult:

        """

        Process RAG operations based on input.

        

        Args:

            input_data: Dictionary containing:

                - operation: "search", "add_documents", "delete_documents", 

                           "get_knowledge", "clear_collection", "get_stats"

                - query: Search query (for search operation)

                - documents: Documents to add (for add_documents operation)

                - ids: Document IDs to delete (for delete_documents operation)

                - top_k: Number of results to return (for search operation)

                - fruit_name: Fruit name (for get_knowledge operation)

                

        Returns:

            AgentResult: RAG operation results

        """

        start_time = asyncio.get_event_loop().time()

        success = False

        result_data = {}

        

        try:

            # Check initialization

            if not self._initialized:

                return AgentResult(

                    success=False,

                    error="RAGAgent not initialized",

                    execution_time_ms=0.0,

                    agent_id=self.agent_id

                )

            

            # Validate input

            if not self.validate_input(input_data):

                return AgentResult(

                    success=False,

                    error="Invalid input data",

                    execution_time_ms=0.0,

                    agent_id=self.agent_id

                )

            

            operation = input_data.get("operation", "search")

            

            # Route to appropriate operation

            if operation == "search":

                result_data = await self._search(

                    input_data.get("query", ""),

                    input_data.get("top_k", 5)

                )

            elif operation == "add_documents":

                result_data = await self._add_documents(

                    input_data.get("documents", []),

                    input_data.get("metadata", {})

                )

            elif operation == "delete_documents":

                result_data = await self._delete_documents(

                    input_data.get("ids", [])

                )

            elif operation == "get_knowledge":

                result_data = await self._get_knowledge(

                    input_data.get("fruit_name", ""),

                    input_data.get("query", "")

                )

            elif operation == "clear_collection":

                result_data = await self._clear_collection()

            elif operation == "get_stats":

                result_data = self.get_stats()

            else:

                raise ValueError(f"Unknown operation: {operation}")

            

            success = True

            self.log_info(f"RAG operation '{operation}' completed successfully")

            

        except Exception as e:

            self.log_error(f"RAG operation failed: {e}", exc_info=True)

            result_data = {"error": str(e)}

            

        finally:

            execution_time_ms = (asyncio.get_event_loop().time() - start_time) * 1000

            self.update_metrics(success, execution_time_ms)

            

            return AgentResult(

                success=success,

                data=result_data,

                error=None if success else result_data.get("error"),

                execution_time_ms=execution_time_ms,

                agent_id=self.agent_id

            )

    

    async def _search(self, query: str, top_k: int = 5) -> Dict[str, Any]:

        """

        Perform semantic search on the knowledge base.

        

        Args:

            query: Search query

            top_k: Number of results to return

            

        Returns:

            Dict[str, Any]: Search results

        """

        if not query.strip():

            return {"results": [], "message": "Empty query provided", "count": 0}

        

        try:

            # Generate query embedding

            query_embedding = self._embedding_model.encode(query).tolist()

            

            # Search in ChromaDB

            results = self._collection.query(

                query_embeddings=[query_embedding],

                n_results=top_k,

                include=["documents", "metadatas", "distances"],

            )

            

            # Format results

            formatted_results = []

            if results.get("documents") and results["documents"][0]:

                for i, (doc, metadata, distance) in enumerate(zip(

                    results["documents"][0],

                    results["metadatas"][0],

                    results["distances"][0]

                )):

                    similarity = 1.0 - distance

                    

                    formatted_results.append(

                        SearchResult(

                            document=doc,

                            metadata=metadata or {},

                            score=similarity,

                            relevance=similarity,

                            index=i,

                        )

                    )

            

            return {

                "query": query,

                "results": formatted_results,

                "count": len(formatted_results),

                "operation": "search",

                "message": f"Found {len(formatted_results)} results",

                "timestamp": datetime.now().isoformat(),

            }

            

        except Exception as e:

            self.log_error(f"Search failed: {e}")

            raise

    

    async def _add_documents(

        self,

        documents: List[Union[str, Dict[str, Any]]],

        metadata: Optional[Dict[str, Any]] = None

    ) -> Dict[str, Any]:

        """

        Add documents to the knowledge base.

        

        Args:

            documents: List of documents (strings or dictionaries with 'text' field)

            metadata: Optional metadata for all documents

            

        Returns:

            Dict[str, Any]: Results of the add operation

        """

        if not documents:

            return {"message": "No documents to add", "added": 0}

        

        try:

            processed_docs = []

            for i, doc in enumerate(documents):

                if isinstance(doc, str):

                    text = doc

                    doc_metadata = metadata or {}

                elif isinstance(doc, dict) and "text" in doc:

                    text = doc["text"]

                    doc_metadata = {**metadata, **doc.get("metadata", {})} if metadata else doc.get("metadata", {})

                else:

                    self.log_warning(f"Skipping invalid document at index {i}")

                    continue

                

                if "timestamp" not in doc_metadata:

                    doc_metadata["timestamp"] = datetime.now().isoformat()

                

                processed_docs.append({

                    "text": text,

                    "metadata": doc_metadata,

                })

            

            if not processed_docs:

                return {"message": "No valid documents to add", "added": 0}

            

            # Generate embeddings and add to ChromaDB

            added_count = 0

            for doc in processed_docs:

                try:

                    embedding = self._embedding_model.encode(doc["text"]).tolist()

                    

                    doc_id = hashlib.md5(

                        f"{doc['text']}{doc['metadata'].get('timestamp', datetime.now().isoformat())}".encode()

                    ).hexdigest()[:16]

                    

                    self._collection.add(

                        documents=[doc["text"]],

                        embeddings=[embedding],

                        metadatas=[doc["metadata"]],

                        ids=[doc_id],

                    )

                    added_count += 1

                    

                except Exception as e:

                    self.log_error(f"Failed to add document: {e}")

            

            self.log_info(f"Added {added_count} document chunks to knowledge base")

            

            return {

                "added": added_count,

                "total_processed": len(processed_docs),

                "total_documents": self._collection.count(),

                "operation": "add_documents",

                "message": f"Added {added_count} documents",

                "timestamp": datetime.now().isoformat(),

            }

            

        except Exception as e:

            self.log_error(f"Failed to add documents: {e}")

            raise

    

    async def _delete_documents(self, ids: List[str]) -> Dict[str, Any]:

        """

        Delete documents from the knowledge base.

        

        Args:

            ids: List of document IDs to delete

            

        Returns:

            Dict[str, Any]: Results of the delete operation

        """

        if not ids:

            return {"message": "No IDs provided for deletion", "deleted": 0}

        

        try:

            # Validate IDs exist

            existing_ids = set(self._collection.get()["ids"])

            valid_ids = [id for id in ids if id in existing_ids]

            

            if not valid_ids:

                return {"message": "No valid IDs found", "deleted": 0}

            

            # Delete documents

            self._collection.delete(ids=valid_ids)

            

            self.log_info(f"Deleted {len(valid_ids)} documents from knowledge base")

            

            return {

                "deleted": len(valid_ids),

                "ids": valid_ids,

                "total_documents": self._collection.count(),

                "operation": "delete_documents",

                "message": f"Deleted {len(valid_ids)} documents",

                "timestamp": datetime.now().isoformat(),

            }

            

        except Exception as e:

            self.log_error(f"Failed to delete documents: {e}")

            raise

    

    async def _get_knowledge(

        self,

        fruit_name: str,

        query: str = ""

    ) -> Dict[str, Any]:

        """

        Get specific knowledge about a fruit.

        

        Args:

            fruit_name: Name of the fruit

            query: Optional specific question

            

        Returns:

            Dict[str, Any]: Knowledge about the fruit

        """

        if not fruit_name:

            return {"error": "Fruit name is required"}

        

        try:

            # Construct search query

            if query:

                search_query = f"{fruit_name} {query}"

            else:

                search_query = f"{fruit_name} fruit information characteristics storage shelf life quality nutrition"

            

            # Search for relevant documents

            results = await self._search(search_query, top_k=10)

            

            # Extract and structure knowledge

            knowledge = {

                "fruit_name": fruit_name,

                "query": query,

                "sources": [],

                "information": [],

                "confidence": 0.0,

                "summary": "",

                "operation": "get_knowledge",

                "timestamp": datetime.now().isoformat(),

            }

            

            if results.get("results"):

                result_items = results["results"][:5]

                all_text = []

                sources = []

                total_score = 0.0

                

                for result in result_items:

                    all_text.append(result.document)

                    sources.append(result.metadata)

                    total_score += result.score

                

                avg_score = total_score / len(result_items)

                knowledge["confidence"] = min(1.0, avg_score)

                knowledge["information"] = all_text

                knowledge["sources"] = sources

                

                # Generate summary

                knowledge["summary"] = self._generate_knowledge_summary(

                    fruit_name,

                    all_text,

                    query

                )

            

            return knowledge

            

        except Exception as e:

            self.log_error(f"Failed to get knowledge: {e}")

            return {"error": str(e), "fruit_name": fruit_name}

    

    def _generate_knowledge_summary(

        self,

        fruit_name: str,

        texts: List[str],

        query: str

    ) -> str:

        """

        Generate a summary of fruit knowledge.

        

        Args:

            fruit_name: Name of the fruit

            texts: List of text chunks

            query: Original query

            

        Returns:

            str: Generated summary

        """

        if not texts:

            return f"No specific information found for {fruit_name}."

        

        summary_parts = [

            f"Knowledge about {fruit_name.title()}:",

            "",

        ]

        

        for i, text in enumerate(texts[:3]):

            sentences = text.split('.')

            if sentences:

                first_sentence = sentences[0].strip()

                if first_sentence:

                    summary_parts.append(f"• {first_sentence}.")

        

        if query:

            summary_parts.append("")

            summary_parts.append(f"Regarding your question about '{query}':")

            

            query_words = set(query.lower().split())

            relevant = []

            for text in texts:

                sentences = text.split('.')

                for sentence in sentences:

                    if any(word in sentence.lower() for word in query_words):

                        relevant.append(sentence.strip())

            

            if relevant:

                for sentence in relevant[:3]:

                    summary_parts.append(f"• {sentence}.")

            else:

                summary_parts.append("No specific information found for this query.")

        

        return "\n".join(summary_parts)

    

    async def _clear_collection(self) -> Dict[str, Any]:

        """

        Clear all documents from the collection.

        

        Returns:

            Dict[str, Any]: Results of the clear operation

        """

        try:

            count_before = self._collection.count()

            

            if count_before > 0:

                all_ids = self._collection.get()["ids"]

                self._collection.delete(ids=all_ids)

                

                self.log_info(f"Cleared {count_before} documents from collection")

            

            return {

                "deleted_count": count_before,

                "message": f"Cleared {count_before} documents from collection",

                "total_documents": self._collection.count(),

                "operation": "clear_collection",

                "timestamp": datetime.now().isoformat(),

            }

            

        except Exception as e:

            self.log_error(f"Failed to clear collection: {e}")

            raise

    

    def get_stats(self) -> Dict[str, Any]:

        """

        Get RAG agent statistics.

        

        Returns:

            Dict[str, Any]: Agent statistics

        """

        return {

            "agent_id": self.agent_id,

            "agent_name": self.agent_name,

            "collection_name": self.collection_name,

            "document_count": self._collection.count() if self._collection else 0,

            "embedding_dimension": self._embedding_dimension if hasattr(self, '_embedding_dimension') else 0,

            "model_name": self.embedding_model_name,

            "db_path": str(self.db_path),

            "initialized": self._initialized,

            "operation": "get_stats",

            "timestamp": datetime.now().isoformat(),

        }

    

    def validate_input(self, input_data: Dict[str, Any]) -> bool:

        """

        Validate input data.

        

        Args:

            input_data: Input data dictionary

            

        Returns:

            bool: True if input is valid

        """

        if "operation" not in input_data:

            self.log_error("operation is required")

            return False

        

        operation = input_data["operation"]

        

        if operation == "search":

            if "query" not in input_data:

                self.log_error("query is required for search operation")

                return False

            if not input_data["query"] or not input_data["query"].strip():

                self.log_error("query cannot be empty")

                return False

                

        elif operation == "add_documents":

            if "documents" not in input_data:

                self.log_error("documents is required for add_documents operation")

                return False

            if not input_data["documents"]:

                self.log_error("documents cannot be empty")

                return False

                

        elif operation == "delete_documents":

            if "ids" not in input_data:

                self.log_error("ids is required for delete_documents operation")

                return False

            if not input_data["ids"]:

                self.log_error("ids cannot be empty")

                return False

                

        elif operation == "get_knowledge":

            if "fruit_name" not in input_data:

                self.log_error("fruit_name is required for get_knowledge operation")

                return False

                

        elif operation in ["clear_collection", "get_stats"]:

            pass

            

        else:

            self.log_error(f"Unknown operation: {operation}")

            return False

        

        return True

    

    def get_required_inputs(self) -> set:

        """

        Get the set of required input keys.

        

        Returns:

            set: Set of required input keys

        """

        return {"operation"}




