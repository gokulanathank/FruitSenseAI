"""
FruitSense AI - Database Module

This module provides database connection management, session handling,
and initialization for the FruitSense AI system using SQLAlchemy.
"""

from typing import Optional, Generator, Dict, Any
from contextlib import contextmanager
from pathlib import Path
from sqlalchemy import create_engine, event
from sqlalchemy.orm import declarative_base, sessionmaker, Session, scoped_session
from sqlalchemy.pool import QueuePool
from loguru import logger

from app.utils.config import get_config

# Create base class for models
Base = declarative_base()


class DatabaseManager:
    """
    Database manager for the FruitSense AI system.
    
    This class handles database connections, session management,
    and initialization using SQLAlchemy.
    """
    
    _instance = None
    _engine = None
    _session_factory = None
    _scoped_session = None
    
    def __new__(cls):
        """Singleton pattern implementation."""
        if cls._instance is None:
            cls._instance = super(DatabaseManager, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self) -> None:
        """Initialize the database manager."""
        if self._initialized:
            return
        
        self._config = get_config("database", {})
        self._initialize_engine()
        self._initialize_session()
        self._initialized = True
        
        logger.info("Database manager initialized")
    
    def _initialize_engine(self) -> None:
        """
        Initialize the SQLAlchemy engine.
        
        Raises:
            ValueError: If database URL is not configured
        """
        database_url = self._config.get("url")
        
        if not database_url:
            # Default to SQLite
            db_path = Path("data/fruitsense.db")
            db_path.parent.mkdir(parents=True, exist_ok=True)
            database_url = f"sqlite:///{db_path}"
            logger.warning(f"Using default SQLite database: {db_path}")
        
        # Engine configuration
        engine_kwargs = {
            "pool_size": self._config.get("pool_size", 10),
            "max_overflow": self._config.get("max_overflow", 20),
            "pool_pre_ping": True,
            "pool_recycle": 3600,
            "echo": self._config.get("echo", False),
        }
        
        # SQLite specific settings
        if database_url.startswith("sqlite"):
            engine_kwargs["connect_args"] = {"check_same_thread": False}
        
        self._engine = create_engine(
            database_url,
            **engine_kwargs
        )
        
        logger.info(f"Database engine initialized: {database_url}")
    
    def _initialize_session(self) -> None:
        """Initialize the session factory."""
        self._session_factory = sessionmaker(
            bind=self._engine,
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
        )
        
        self._scoped_session = scoped_session(self._session_factory)
        
        logger.info("Session factory initialized")
    
    def get_session(self) -> Session:
        """
        Get a database session.
        
        Returns:
            Session: SQLAlchemy session
        """
        return self._scoped_session()
    
    @contextmanager
    def session_context(self) -> Generator[Session, None, None]:
        """
        Context manager for database sessions.
        
        Yields:
            Session: SQLAlchemy session
        """
        session = self.get_session()
        try:
            yield session
            session.commit()
        except Exception as e:
            session.rollback()
            logger.error(f"Session error: {e}", exc_info=True)
            raise
        finally:
            session.close()
    
    def init_db(self, drop_tables: bool = False) -> None:
        """
        Initialize the database by creating all tables.
        
        Args:
            drop_tables: Whether to drop existing tables
        """
        if drop_tables:
            logger.warning("Dropping all tables...")
            Base.metadata.drop_all(bind=self._engine)
        
        logger.info("Creating all tables...")
        Base.metadata.create_all(bind=self._engine)
        logger.info("Database initialized successfully")
    
    def close(self) -> None:
        """Close the database connection."""
        if self._scoped_session:
            self._scoped_session.remove()
        
        if self._engine:
            self._engine.dispose()
        
        logger.info("Database connection closed")
    
    def get_engine(self):
        """Get the SQLAlchemy engine."""
        return self._engine
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get database statistics.
        
        Returns:
            Dict[str, Any]: Database statistics
        """
        stats = {
            "url": str(self._engine.url),
            "pool_size": self._engine.pool.size(),
            "pool_checkedin": self._engine.pool.checkedin(),
            "pool_overflow": self._engine.pool.overflow(),
            "pool_total": self._engine.pool.total(),
        }
        
        return stats


# Global instance
_db_manager = DatabaseManager()


def get_session() -> Session:
    """
    Get a database session.
    
    Returns:
        Session: SQLAlchemy session
    """
    return _db_manager.get_session()


@contextmanager
def get_db() -> Generator[Session, None, None]:
    """
    Context manager for database sessions.
    
    Yields:
        Session: SQLAlchemy session
    """
    with _db_manager.session_context() as session:
        yield session


def init_db(drop_tables: bool = False) -> None:
    """
    Initialize the database.
    
    Args:
        drop_tables: Whether to drop existing tables
    """
    _db_manager.init_db(drop_tables)


def close_db() -> None:
    """Close the database connection."""
    _db_manager.close()


# Export commonly used objects
SessionLocal = _db_manager.get_session
engine = _db_manager.get_engine()



