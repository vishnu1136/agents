"""
Main API Gateway - External interface for the AI Research Agent System.
Refactored to use LangChain Orchestrator instead of sequential agent calls.
"""
import asyncio
import os
from datetime import datetime
from typing import Dict, Any, Optional, List
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, BackgroundTasks, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn
from dotenv import load_dotenv

from orchestrator.lang_agent import ResearchOrchestrator
from common.database import init_database, get_research_task

load_dotenv()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handle application lifespan events."""
    # Startup
    await init_database()
    print("Database initialized successfully")
    yield
    # Shutdown (if needed)
    pass


app = FastAPI(
    title="AI Research Agent System API",
    description="Orchestrated multi-agent research system using LangChain and A2A protocol",
    version="2.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify allowed origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global orchestrator instance
orchestrator = ResearchOrchestrator()

# Request/Response Models

class ResearchTopicRequest(BaseModel):
    """Request model for creating research topics."""
    topic: str = Field(..., min_length=3, max_length=500, description="Research topic")
    max_sources: Optional[int] = Field(default=20, ge=5, le=100, description="Maximum sources to collect")
    analysis_depth: Optional[str] = Field(default="comprehensive", description="Analysis depth (basic, comprehensive, detailed)")


class ResearchTopicResponse(BaseModel):
    """Response model for research topic creation."""
    task_id: str = Field(..., description="Unique task identifier")
    topic: str = Field(..., description="Research topic")
    status: str = Field(..., description="Task status")
    created_at: str = Field(..., description="Task creation timestamp")
    estimated_completion_time: str = Field(..., description="Estimated completion time")


class TaskStatusResponse(BaseModel):
    """Response model for task status."""
    task_id: str
    topic: str
    status: str
    created_at: str
    updated_at: str
    document_count: int
    agent_call_count: int
    report_count: int
    progress_details: Optional[Dict[str, Any]] = None


class ResearchResultResponse(BaseModel):
    """Response model for research results."""
    task_id: str
    topic: str
    status: str
    reports: List[Dict[str, Any]]
    execution_metadata: Optional[Dict[str, Any]] = None
    error_details: Optional[Dict[str, Any]] = None


# Background task storage (in production, use Redis or database)
background_tasks_status = {}


async def run_research_pipeline_background(task_id: str, topic: str):
    """
    Background task to run the research pipeline.
    
    Args:
        task_id: Task identifier
        topic: Research topic
    """
    try:
        print(f"Starting background research for task {task_id}: {topic}")
        
        # Update background task status
        background_tasks_status[task_id] = {
            "status": "running",
            "started_at": datetime.utcnow().isoformat(),
            "current_step": "orchestrating"
        }
        
        # Run the orchestrated pipeline
        result = await orchestrator.run_pipeline_with_langchain(topic, task_id)
        
        # Update background task status
        background_tasks_status[task_id] = {
            "status": "completed" if result.get("success") else "failed",
            "completed_at": datetime.utcnow().isoformat(),
            "result": result
        }
        
        print(f"Background research completed for task {task_id}")
        
    except Exception as e:
        print(f"Background research failed for task {task_id}: {e}")
        
        # Update background task status
        background_tasks_status[task_id] = {
            "status": "failed",
            "failed_at": datetime.utcnow().isoformat(),
            "error": str(e)
        }


# API Endpoints

@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "AI Research Agent System",
        "version": "2.0.0",
        "description": "Orchestrated multi-agent research system using LangChain and A2A protocol",
        "endpoints": {
            "create_research": "POST /research/topics",
            "get_task_status": "GET /research/topics/{task_id}",
            "get_results": "GET /research/topics/{task_id}/results",
            "health_check": "GET /health"
        },
        "architecture": "LangChain Orchestrator + A2A Protocol + FastAPI Agents",
        "timestamp": datetime.utcnow().isoformat()
    }


@app.post("/research/topics", response_model=ResearchTopicResponse)
async def create_research_topic(
    request: ResearchTopicRequest,
    background_tasks: BackgroundTasks
):
    """
    Create a new research topic and start the orchestrated research pipeline.
    
    Args:
        request: Research topic request
        background_tasks: FastAPI background tasks
    
    Returns:
        Task creation response
    """
    try:
        # Create a unique task identifier
        task_id = str(uuid.uuid4())
        
        # Add research pipeline to background tasks
        background_tasks.add_task(
            run_research_pipeline_background,
            task_id=task_id,
            topic=request.topic
        )
        
        # Initialize background task status
        background_tasks_status[task_id] = {
            "status": "queued",
            "queued_at": datetime.utcnow().isoformat(),
            "topic": request.topic
        }
        
        return ResearchTopicResponse(
            task_id=task_id,
            topic=request.topic,
            status="queued",
            created_at=datetime.utcnow().isoformat(),
            estimated_completion_time="3-5 minutes"
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to create research topic: {str(e)}")


@app.get("/research/topics/{task_id}", response_model=TaskStatusResponse)
async def get_task_status(task_id: str):
    """
    Get the status of a research task.
    
    Args:
        task_id: Task identifier
    
    Returns:
        Task status information
    """
    try:
        # First check orchestrator status
        orchestrator_status = await orchestrator.get_task_status(task_id)
        
        if orchestrator_status and not orchestrator_status.get("error"):
            return TaskStatusResponse(
                task_id=orchestrator_status["task_id"],
                topic=orchestrator_status["topic"],
                status=orchestrator_status["status"],
                created_at=orchestrator_status["created_at"],
                updated_at=orchestrator_status["updated_at"],
                document_count=orchestrator_status["document_count"],
                agent_call_count=orchestrator_status["agent_call_count"],
                report_count=orchestrator_status["report_count"],
                progress_details=None
            )
        
        # Fallback to background task status
        bg_status = background_tasks_status.get(task_id)
        if bg_status:
            return TaskStatusResponse(
                task_id=task_id,
                topic=bg_status.get("topic", "Unknown"),
                status=bg_status.get("status", "unknown"),
                created_at=bg_status.get("started_at", bg_status.get("queued_at", "")),
                updated_at=bg_status.get("completed_at", bg_status.get("failed_at", "")),
                document_count=0,
                agent_call_count=0,
                report_count=0,
                progress_details=bg_status
            )
        
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found")
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get task status: {str(e)}")


@app.get("/research/topics/{task_id}/results", response_model=ResearchResultResponse)
async def get_research_results(task_id: str):
    """
    Get the results of a completed research task.
    
    Args:
        task_id: Task identifier
    
    Returns:
        Research results including generated reports
    """
    try:
        # Get task status from orchestrator
        task_status = await orchestrator.get_task_status(task_id)
        
        if not task_status:
            # Check background tasks
            bg_status = background_tasks_status.get(task_id)
            if not bg_status:
                raise HTTPException(status_code=404, detail=f"Task {task_id} not found")
            
            return ResearchResultResponse(
                task_id=task_id,
                topic=bg_status.get("topic", "Unknown"),
                status=bg_status.get("status", "unknown"),
                reports=[],
                execution_metadata=bg_status,
                error_details={"error": bg_status.get("error")} if bg_status.get("error") else None
            )
        
        if task_status.get("error"):
            return ResearchResultResponse(
                task_id=task_id,
                topic="Unknown",
                status="error",
                reports=[],
                error_details={"error": task_status["error"]}
            )
        
        # Get background task results if available
        bg_status = background_tasks_status.get(task_id, {})
        execution_metadata = bg_status.get("result", {}).get("execution_metadata", {})
        
        return ResearchResultResponse(
            task_id=task_status["task_id"],
            topic=task_status["topic"],
            status=task_status["status"],
            reports=task_status.get("reports", []),
            execution_metadata=execution_metadata,
            error_details=None
        )
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get research results: {str(e)}")


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    try:
        # Basic health check
        return {
            "status": "healthy",
            "timestamp": datetime.utcnow().isoformat(),
            "service": "api_gateway",
            "version": "2.0.0",
            "architecture": "langchain_orchestrated",
            "components": {
                "orchestrator": "healthy",
                "database": "healthy",  # Could add actual DB ping
                "a2a_agents": "unknown"  # Could add agent health checks
            }
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "error": str(e),
            "timestamp": datetime.utcnow().isoformat()
        }


# Development endpoints (remove in production)

@app.get("/debug/tasks")
async def debug_background_tasks():
    """Debug endpoint to view background task status."""
    return {
        "background_tasks": background_tasks_status,
        "total_tasks": len(background_tasks_status)
    }


@app.delete("/debug/tasks/{task_id}")
async def debug_clear_task(task_id: str):
    """Debug endpoint to clear a background task."""
    if task_id in background_tasks_status:
        del background_tasks_status[task_id]
        return {"message": f"Task {task_id} cleared"}
    else:
        raise HTTPException(status_code=404, detail="Task not found")


if __name__ == "__main__":
    uvicorn.run(
        "main_api:app",
        host="0.0.0.0",
        port=9080,
        reload=True
    )