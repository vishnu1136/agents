"""
Database models and utilities for the AI Research Agent System.
Implements async SQLAlchemy models and database operations.
"""
from datetime import datetime
from typing import Optional, List, Dict, Any, AsyncGenerator
from uuid import uuid4
import json

from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy import String, DateTime, Text, JSON, ForeignKey, Integer, Boolean
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.sql import func
import os
from dotenv import load_dotenv

load_dotenv()

# Database engine and session
DATABASE_URL = os.getenv("DATABASE_URL")
engine = create_async_engine(DATABASE_URL, echo=True)
AsyncSessionLocal = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


class Base(DeclarativeBase):
    """Base class for all database models."""
    pass


class ResearchTask(Base):
    """Main research task entity."""
    __tablename__ = "research_tasks"
    
    id: Mapped[str] = mapped_column(UUID, primary_key=True, default=lambda: str(uuid4()))
    topic: Mapped[str] = mapped_column(String(500), nullable=False)
    status: Mapped[str] = mapped_column(String(50), default="created")  # created, processing, completed, failed
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now(), onupdate=func.now())
    
    # Relationships
    documents: Mapped[List["Document"]] = relationship(back_populates="task", cascade="all, delete-orphan")
    agent_calls: Mapped[List["AgentCall"]] = relationship(back_populates="task", cascade="all, delete-orphan")
    reports: Mapped[List["Report"]] = relationship(back_populates="task", cascade="all, delete-orphan")


class Document(Base):
    """Collected source documents."""
    __tablename__ = "documents"
    
    id: Mapped[str] = mapped_column(UUID, primary_key=True, default=lambda: str(uuid4()))
    task_id: Mapped[str] = mapped_column(UUID, ForeignKey("research_tasks.id"), nullable=False)
    title: Mapped[str] = mapped_column(String(1000), nullable=False)
    url: Mapped[Optional[str]] = mapped_column(String(2000))
    content: Mapped[str] = mapped_column(Text, nullable=False)
    source_type: Mapped[str] = mapped_column(String(50))  # news, rss, web, etc.
    collected_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    metadata_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON)
    
    # Relationships
    task: Mapped["ResearchTask"] = relationship(back_populates="documents")


class AgentCall(Base):
    """Log of all A2A agent calls for traceability."""
    __tablename__ = "agent_calls"
    
    id: Mapped[str] = mapped_column(UUID, primary_key=True, default=lambda: str(uuid4()))
    task_id: Mapped[str] = mapped_column(UUID, ForeignKey("research_tasks.id"), nullable=False)
    agent_name: Mapped[str] = mapped_column(String(100), nullable=False)  # data_collector, trend_analyzer, etc.
    method_name: Mapped[str] = mapped_column(String(100), nullable=False)  # collect_sources, analyze_trends, etc.
    request_payload: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False)
    response_payload: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String(50), default="pending")  # pending, success, error
    error_message: Mapped[Optional[str]] = mapped_column(Text)
    started_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime)
    duration_ms: Mapped[Optional[int]] = mapped_column(Integer)
    
    # Relationships
    task: Mapped["ResearchTask"] = relationship(back_populates="agent_calls")


class Report(Base):
    """Generated research reports."""
    __tablename__ = "reports"
    
    id: Mapped[str] = mapped_column(UUID, primary_key=True, default=lambda: str(uuid4()))
    task_id: Mapped[str] = mapped_column(UUID, ForeignKey("research_tasks.id"), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    format: Mapped[str] = mapped_column(String(50), default="markdown")
    generated_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    metadata_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON)
    has_visualization: Mapped[bool] = mapped_column(Boolean, default=False)
    
    # Relationships
    task: Mapped["ResearchTask"] = relationship(back_populates="reports")


class EmbeddingCache(Base):
    """Cache for document embeddings to reduce API calls."""
    __tablename__ = "embedding_cache"
    
    id: Mapped[str] = mapped_column(UUID, primary_key=True, default=lambda: str(uuid4()))
    content_hash: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    embedding: Mapped[List[float]] = mapped_column(JSON, nullable=False)
    model: Mapped[str] = mapped_column(String(100), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


# Utility Functions

async def init_database():
    """Initialize the database tables."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def get_async_session() -> AsyncGenerator[AsyncSession, None]:
    """Get an async database session generator for FastAPI dependency."""
    async with AsyncSessionLocal() as session:
        yield session


async def get_or_create_task(topic: str) -> ResearchTask:
    """Get or create a research task by topic."""
    async with AsyncSessionLocal() as session:
        task = ResearchTask(topic=topic)
        session.add(task)
        await session.commit()
        await session.refresh(task)
        return task


async def update_task_status(task_id: str, status: str):
    """Update task status."""
    async with AsyncSessionLocal() as session:
        task = await session.get(ResearchTask, task_id)
        if task:
            task.status = status
            task.updated_at = datetime.utcnow()
            await session.commit()


async def save_agent_call(
    task_id: str,
    agent_name: str,
    method_name: str,
    request_payload: Dict[str, Any],
    response_payload: Optional[Dict[str, Any]] = None,
    status: str = "pending",
    error_message: Optional[str] = None,
    duration_ms: Optional[int] = None
) -> str:
    """Save an agent call record."""
    async with AsyncSessionLocal() as session:
        agent_call = AgentCall(
            task_id=task_id,
            agent_name=agent_name,
            method_name=method_name,
            request_payload=request_payload,
            response_payload=response_payload,
            status=status,
            error_message=error_message,
            duration_ms=duration_ms
        )
        if status in ["success", "error"]:
            agent_call.completed_at = datetime.utcnow()
            
        session.add(agent_call)
        await session.commit()
        await session.refresh(agent_call)
        return agent_call.id


async def save_documents(task_id: str, documents_data: List[Dict[str, Any]]):
    """Save collected documents."""
    async with AsyncSessionLocal() as session:
        documents = [
            Document(
                task_id=task_id,
                title=doc.get("title", ""),
                url=doc.get("url"),
                content=doc.get("content", ""),
                source_type=doc.get("source_type", "unknown"),
                metadata_json=doc.get("metadata", {})
            )
            for doc in documents_data
        ]
        session.add_all(documents)
        await session.commit()


async def save_report(task_id: str, content: str, metadata: Optional[Dict[str, Any]] = None) -> str:
    """Save a generated report."""
    async with AsyncSessionLocal() as session:
        report = Report(
            task_id=task_id,
            content=content,
            metadata_json=metadata or {}
        )
        session.add(report)
        await session.commit()
        await session.refresh(report)
        return report.id


async def get_research_task(task_id: str) -> Optional[ResearchTask]:
    """Get a research task by ID with all related data."""
    async with AsyncSessionLocal() as session:
        from sqlalchemy.orm import selectinload
        from sqlalchemy import select
        
        stmt = select(ResearchTask).where(ResearchTask.id == task_id).options(
            selectinload(ResearchTask.documents),
            selectinload(ResearchTask.agent_calls),
            selectinload(ResearchTask.reports)
        )
        result = await session.execute(stmt)
        return result.scalar_one_or_none()


async def get_cached_embedding(content_hash: str) -> Optional[List[float]]:
    """Get cached embedding by content hash."""
    async with AsyncSessionLocal() as session:
        from sqlalchemy import select
        
        stmt = select(EmbeddingCache).where(EmbeddingCache.content_hash == content_hash)
        result = await session.execute(stmt)
        cache_entry = result.scalar_one_or_none()
        return cache_entry.embedding if cache_entry else None


async def save_embedding_cache(content_hash: str, embedding: List[float], model: str):
    """Save embedding to cache."""
    async with AsyncSessionLocal() as session:
        cache_entry = EmbeddingCache(
            content_hash=content_hash,
            embedding=embedding,
            model=model
        )
        session.add(cache_entry)
        await session.commit()