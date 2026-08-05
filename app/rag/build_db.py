"""
FruitSense AI - Database Builder Module

This module builds and populates the ChromaDB knowledge base with
fruit information from various sources.
"""

from typing import List, Dict, Any, Optional
from pathlib import Path
import json
import asyncio
from datetime import datetime
import csv
from loguru import logger

from app.rag.embeddings import EmbeddingManager, EmbeddingConfig
from app.rag.retriever import DocumentRetriever, RetrievalConfig


class KnowledgeDocument:
    """
    Model for knowledge documents.
    
    This class represents a document to be added to the knowledge base.
    """
    
    def __init__(
        self,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
        document_id: Optional[str] = None,
    ) -> None:
        """
        Initialize a knowledge document.
        
        Args:
            content: Document content
            metadata: Document metadata
            document_id: Optional document ID
        """
        self.content = content
        self.metadata = metadata or {}
        self.document_id = document_id
        
        # Add timestamp
        if "timestamp" not in self.metadata:
            self.metadata["timestamp"] = datetime.now().isoformat()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "content": self.content,
            "metadata": self.metadata,
            "id": self.document_id,
        }


class DatabaseBuilder:
    """
    Builder for the ChromaDB knowledge base.
    
    This class handles building and populating the ChromaDB knowledge base
    with fruit information from various sources.
    """
    
    def __init__(
        self,
        embedding_manager: Optional[EmbeddingManager] = None,
        retriever: Optional[DocumentRetriever] = None,
        documents_dir: Optional[Path] = None,
    ) -> None:
        """
        Initialize the database builder.
        
        Args:
            embedding_manager: EmbeddingManager instance
            retriever: DocumentRetriever instance
            documents_dir: Directory containing knowledge documents
        """
        self.embedding_manager = embedding_manager or EmbeddingManager()
        self.retriever = retriever or DocumentRetriever()
        self.documents_dir = documents_dir or Path("app/rag/documents")
        
        # Create documents directory
        self.documents_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"DatabaseBuilder initialized with documents dir: {self.documents_dir}")
    
    async def build_from_json(self, json_file: Path) -> int:
        """
        Build database from a JSON file.
        
        Args:
            json_file: Path to JSON file
            
        Returns:
            int: Number of documents added
        """
        if not json_file.exists():
            logger.error(f"JSON file not found: {json_file}")
            return 0
        
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            documents = []
            
            if isinstance(data, list):
                for item in data:
                    doc = KnowledgeDocument(
                        content=item.get("content", item.get("text", "")),
                        metadata=item.get("metadata", {}),
                        document_id=item.get("id"),
                    )
                    documents.append(doc)
            elif isinstance(data, dict):
                for key, value in data.items():
                    doc = KnowledgeDocument(
                        content=value.get("content", value.get("text", "")),
                        metadata=value.get("metadata", {}),
                        document_id=value.get("id", key),
                    )
                    documents.append(doc)
            
            return await self._add_documents(documents)
            
        except Exception as e:
            logger.error(f"Failed to build from JSON: {e}")
            return 0
    
    async def build_from_csv(self, csv_file: Path) -> int:
        """
        Build database from a CSV file.
        
        Args:
            csv_file: Path to CSV file
            
        Returns:
            int: Number of documents added
        """
        if not csv_file.exists():
            logger.error(f"CSV file not found: {csv_file}")
            return 0
        
        try:
            documents = []
            
            with open(csv_file, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                
                for row in reader:
                    # Try to find content column
                    content = None
                    for col in ["content", "text", "description", "info"]:
                        if col in row and row[col]:
                            content = row[col]
                            break
                    
                    if not content:
                        continue
                    
                    # Extract metadata (all other columns)
                    metadata = {}
                    for key, value in row.items():
                        if key not in ["content", "text", "description", "info"]:
                            metadata[key] = value
                    
                    doc = KnowledgeDocument(
                        content=content,
                        metadata=metadata,
                    )
                    documents.append(doc)
            
            return await self._add_documents(documents)
            
        except Exception as e:
            logger.error(f"Failed to build from CSV: {e}")
            return 0
    
    async def build_from_text_files(self, directory: Path) -> int:
        """
        Build database from text files in a directory.
        
        Args:
            directory: Directory containing text files
            
        Returns:
            int: Number of documents added
        """
        if not directory.exists():
            logger.error(f"Directory not found: {directory}")
            return 0
        
        try:
            documents = []
            
            for file_path in directory.glob("*.txt"):
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                metadata = {
                    "source_file": file_path.name,
                    "source_type": "text_file",
                }
                
                doc = KnowledgeDocument(
                    content=content,
                    metadata=metadata,
                )
                documents.append(doc)
            
            return await self._add_documents(documents)
            
        except Exception as e:
            logger.error(f"Failed to build from text files: {e}")
            return 0
    
    async def build_from_default_knowledge(self) -> int:
        """
        Build database from default fruit knowledge.
        
        Returns:
            int: Number of documents added
        """
        documents = self._get_default_knowledge()
        return await self._add_documents(documents)
    
    def _get_default_knowledge(self) -> List[KnowledgeDocument]:
        """
        Get default fruit knowledge documents.
        
        Returns:
            List[KnowledgeDocument]: Default knowledge documents
        """
        knowledge = [
            {
                "fruit": "apple",
                "content": """
                Apples are one of the most widely cultivated fruits. They come in many varieties including 
                Red Delicious, Granny Smith, Fuji, Gala, and Honeycrisp. Apples are typically round with 
                red, green, or yellow skin. They have a crisp, white flesh and a sweet or tart taste.
                
                Storage: Apples should be stored in a cool, dark place. They can be refrigerated to extend 
                shelf life. Keep away from other fruits as they release ethylene gas.
                
                Quality indicators: Fresh apples should be firm, have smooth skin, and be free from 
                bruises or soft spots. The stem should be intact. A fresh apple will have a pleasant, 
                sweet aroma.
                
                Shelf life: Apples can last 1-2 weeks at room temperature and up to 4-6 weeks in the 
                refrigerator.
                
                Nutritional value: Apples are rich in fiber, vitamin C, and various antioxidants.
                """,
                "metadata": {
                    "fruit_name": "apple",
                    "category": "pome_fruit",
                    "season": "fall",
                }
            },
            {
                "fruit": "banana",
                "content": """
                Bananas are a tropical fruit that grow in clusters. They have a curved shape with yellow 
                skin when ripe. The flesh is soft, creamy, and sweet. Bananas are rich in potassium and 
                are a good source of energy.
                
                Storage: Bananas should be stored at room temperature. They ripen quickly and can be 
                refrigerated once ripe to extend shelf life. The peel will turn brown in the refrigerator 
                but the fruit inside will remain good.
                
                Quality indicators: Ripe bananas should have yellow skin with some brown spots. They 
                should be firm but yield slightly to pressure. Overripe bananas have brown skin and very 
                soft flesh.
                
                Shelf life: Bananas typically last 2-7 days depending on ripeness at purchase.
                
                Nutritional value: Bananas are rich in potassium, vitamin B6, vitamin C, and dietary fiber.
                """,
                "metadata": {
                    "fruit_name": "banana",
                    "category": "tropical",
                    "season": "year-round",
                }
            },
            {
                "fruit": "orange",
                "content": """
                Oranges are a citrus fruit with a round shape and orange skin. They have a thick rind 
                with a sweet, juicy interior divided into segments. Oranges are known for their high 
                vitamin C content.
                
                Storage: Oranges should be stored at room temperature or in the refrigerator. They can 
                last 1-2 weeks at room temperature and up to 3-4 weeks in the refrigerator.
                
                Quality indicators: Fresh oranges should be heavy for their size, have bright orange 
                skin, and be free from soft spots or mold. A fresh orange will have a pleasant citrus 
                aroma.
                
                Shelf life: Oranges typically last 1-2 weeks at room temperature and up to 3-4 weeks 
                refrigerated.
                
                Nutritional value: Oranges are rich in vitamin C, folate, and potassium. They also 
                contain various antioxidants.
                """,
                "metadata": {
                    "fruit_name": "orange",
                    "category": "citrus",
                    "season": "winter",
                }
            },
            {
                "fruit": "strawberry",
                "content": """
                Strawberries are a berry fruit that grow on low plants. They have a distinctive red 
                color, cone shape, and are covered in small seeds. Strawberries are sweet, juicy, and 
                highly aromatic.
                
                Storage: Strawberries should be refrigerated and consumed within a few days. Do not 
                wash until just before eating as moisture promotes mold growth. Remove any damaged 
                berries to prevent spread of spoilage.
                
                Quality indicators: Fresh strawberries should be bright red, firm, and have green stems. 
                They should have a strong strawberry aroma. Avoid berries that are soft, bruised, or 
                showing signs of mold.
                
                Shelf life: Strawberries typically last 2-3 days in the refrigerator.
                
                Nutritional value: Strawberries are rich in vitamin C, manganese, and various antioxidants.
                """,
                "metadata": {
                    "fruit_name": "strawberry",
                    "category": "berry",
                    "season": "spring",
                }
            },
            {
                "fruit": "grape",
                "content": """
                Grapes are a berry fruit that grow in clusters on vines. They come in various colors 
                including green, red, purple, and black. Grapes are sweet and can be eaten fresh or 
                used to make wine, juice, and raisins.
                
                Storage: Grapes should be refrigerated and consumed within a week. Keep them in a 
                perforated bag to allow air circulation. Do not wash until just before eating.
                
                Quality indicators: Fresh grapes should be plump, firmly attached to the stem, and 
                have a powdery bloom (natural protective coating). They should be free from wrinkles 
                or soft spots.
                
                Shelf life: Grapes typically last 5-7 days in the refrigerator.
                
                Nutritional value: Grapes are rich in vitamin K, vitamin C, and various antioxidants.
                """,
                "metadata": {
                    "fruit_name": "grape",
                    "category": "berry",
                    "season": "late-summer",
                }
            },
        ]
        
        documents = []
        for item in knowledge:
            doc = KnowledgeDocument(
                content=item["content"].strip(),
                metadata=item["metadata"],
            )
            documents.append(doc)
        
        return documents
    
    async def _add_documents(self, documents: List[KnowledgeDocument]) -> int:
        """
        Add documents to the knowledge base.
        
        Args:
            documents: List of knowledge documents
            
        Returns:
            int: Number of documents added
        """
        if not documents:
            return 0
        
        try:
            # Prepare documents for insertion
            texts = [doc.content for doc in documents]
            metadatas = [doc.metadata for doc in documents]
            
            # Generate embeddings
            embeddings = await self.embedding_manager.encode(texts)
            
            # Add to retriever
            added = await self.retriever.add_documents(
                documents=texts,
                embeddings=embeddings,
                metadatas=metadatas,
            )
            
            logger.info(f"Added {added} documents to knowledge base")
            return added
            
        except Exception as e:
            logger.error(f"Failed to add documents: {e}")
            return 0
    
    async def build_database(
        self,
        sources: Optional[List[Path]] = None,
        use_default: bool = True,
    ) -> Dict[str, int]:
        """
        Build the database from multiple sources.
        
        Args:
            sources: List of source files to process
            use_default: Whether to include default knowledge
            
        Returns:
            Dict[str, int]: Results by source type
        """
        results = {
            "default": 0,
            "json": 0,
            "csv": 0,
            "text": 0,
            "total": 0,
        }
        
        # Clear existing collection
        await self.retriever.clear_collection()
        
        # Add default knowledge
        if use_default:
            results["default"] = await self.build_from_default_knowledge()
            results["total"] += results["default"]
        
        # Process sources
        if sources:
            for source in sources:
                if not source.exists():
                    logger.warning(f"Source not found: {source}")
                    continue
                
                if source.suffix.lower() == ".json":
                    count = await self.build_from_json(source)
                    results["json"] += count
                elif source.suffix.lower() == ".csv":
                    count = await self.build_from_csv(source)
                    results["csv"] += count
                elif source.suffix.lower() == ".txt":
                    # Add to text count through directory processing
                    results["text"] += await self.build_from_text_files(source.parent)
                else:
                    logger.warning(f"Unsupported source type: {source.suffix}")
            
            results["total"] += results["json"] + results["csv"] + results["text"]
        
        logger.info(
            f"Database build complete. Total documents: {results['total']} "
            f"(default: {results['default']}, json: {results['json']}, "
            f"csv: {results['csv']}, text: {results['text']})"
        )
        
        return results
    
    async def update_knowledge(
        self,
        fruit_name: str,
        knowledge: Dict[str, Any],
    ) -> bool:
        """
        Update knowledge for a specific fruit.
        
        Args:
            fruit_name: Name of the fruit
            knowledge: Knowledge data
            
        Returns:
            bool: True if successful
        """
        try:
            # Format knowledge as text
            content = f"FRUIT: {fruit_name}\n\n"
            
            for key, value in knowledge.items():
                if key != "metadata":
                    content += f"{key.upper()}: {value}\n"
            
            # Create document
            doc = KnowledgeDocument(
                content=content,
                metadata={
                    "fruit_name": fruit_name.lower(),
                    "updated_at": datetime.now().isoformat(),
                    "knowledge_type": "updated",
                },
            )
            
            # Add to database
            added = await self._add_documents([doc])
            
            return added > 0
            
        except Exception as e:
            logger.error(f"Failed to update knowledge for {fruit_name}: {e}")
            return False
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get builder statistics.
        
        Returns:
            Dict[str, Any]: Statistics
        """
        return {
            "embedding_stats": self.embedding_manager.get_stats(),
            "retriever_stats": self.retriever.get_stats(),
            "documents_dir": str(self.documents_dir),
        }


async def build_default_database() -> None:
    """
    Build the default database with fruit knowledge.
    
    This is a convenience function for building the initial database.
    """
    builder = DatabaseBuilder()
    results = await builder.build_database(use_default=True)
    
    print(f"Database built: {results['total']} documents added")
    print(f"  Default: {results['default']}")


if __name__ == "__main__":
    # Run database build
    asyncio.run(build_default_database())



