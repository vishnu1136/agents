"""
Agent-to-Agent (A2A) Protocol Implementation
Based on Google A2A Protocol specification with JSON-RPC 2.0 over HTTP.
"""
from typing import Dict, List, Any, Optional, Union, Literal
from datetime import datetime
from dataclasses import dataclass, asdict
from enum import Enum
import json
import hashlib
import asyncio
import time
import random

import httpx
from pydantic import BaseModel, Field


class TaskState(str, Enum):
    """Task execution states."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class MessageRole(str, Enum):
    """Message roles in A2A communication."""
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class PartType(str, Enum):
    """Types of message parts."""
    TEXT = "text"
    FUNCTION_CALL = "function_call"
    FUNCTION_RESPONSE = "function_response"
    MEDIA = "media"


@dataclass
class A2APart:
    """Individual part of an A2A message."""
    type: PartType
    content: str
    metadata: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class A2AMessage:
    """A2A Protocol message structure."""
    role: MessageRole
    parts: List[A2APart]
    timestamp: Optional[datetime] = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.utcnow()
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "role": self.role.value,
            "parts": [part.to_dict() for part in self.parts],
            "timestamp": self.timestamp.isoformat() if self.timestamp else None
        }


class AgentCard(BaseModel):
    """Agent capability description card."""
    name: str = Field(..., description="Agent name")
    description: str = Field(..., description="Agent description")
    version: str = Field(..., description="Agent version")
    capabilities: List[str] = Field(..., description="List of agent capabilities")
    methods: Dict[str, Dict[str, Any]] = Field(..., description="Available methods and their schemas")
    health_status: Literal["healthy", "degraded", "unhealthy"] = Field(default="healthy")
    last_updated: datetime = Field(default_factory=datetime.utcnow)


class A2ARequest(BaseModel):
    """A2A Protocol request structure (JSON-RPC 2.0)."""
    jsonrpc: str = Field(default="2.0", description="JSON-RPC version")
    method: str = Field(..., description="Method to call")
    params: Dict[str, Any] = Field(default_factory=dict, description="Method parameters")
    id: str = Field(..., description="Unique request identifier")
    sender: str = Field(..., description="Sender agent identifier")
    trace_id: Optional[str] = Field(None, description="Distributed tracing ID")
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class A2AResponse(BaseModel):
    """A2A Protocol response structure (JSON-RPC 2.0)."""
    jsonrpc: str = Field(default="2.0", description="JSON-RPC version")
    id: str = Field(..., description="Request identifier")
    result: Optional[Dict[str, Any]] = Field(None, description="Success result")
    error: Optional[Dict[str, Any]] = Field(None, description="Error details")
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# A2A Protocol Implementation

def generate_trace_id() -> str:
    """Generate a unique trace ID for request tracking."""
    return f"trace_{int(time.time() * 1000)}_{random.randint(1000, 9999)}"


def generate_request_id() -> str:
    """Generate a unique request ID."""
    return f"req_{int(time.time() * 1000)}_{random.randint(1000, 9999)}"


def make_a2a_message(
    method: str,
    params: Dict[str, Any],
    sender: str,
    trace_id: Optional[str] = None
) -> Dict[str, Any]:
    """
    Create an A2A protocol compliant message envelope.
    
    Args:
        method: The method to call on the target agent
        params: Parameters for the method
        sender: Identifier of the sending agent
        trace_id: Optional trace ID for request tracking
    
    Returns:
        A2A message dictionary
    """
    request = A2ARequest(
        method=method,
        params=params,
        id=generate_request_id(),
        sender=sender,
        trace_id=trace_id or generate_trace_id()
    )
    
    return request.model_dump(mode="json")


async def send_a2a_request(
    url: str,
    method: str,
    params: Dict[str, Any],
    sender: str,
    token: str,
    timeout: int = 30,
    max_retries: int = 3,
    trace_id: Optional[str] = None
) -> Dict[str, Any]:
    """
    Send an A2A request with retry logic, exponential backoff, and authentication.
    
    Args:
        url: Target agent URL
        method: Method to call
        params: Method parameters
        sender: Sender identifier
        token: Authentication token
        timeout: Request timeout in seconds
        max_retries: Maximum number of retries
        trace_id: Optional trace ID
    
    Returns:
        A2A response dictionary
        
    Raises:
        httpx.HTTPError: On HTTP errors after all retries
        Exception: On other errors
    """
    message = make_a2a_message(method, params, sender, trace_id)
    
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "X-Trace-Id": message.get("trace_id", ""),
        "User-Agent": f"A2AClient-{sender}/1.0"
    }
    
    # Exponential backoff configuration
    base_delay = 1.0
    max_delay = 60.0
    exponential_base = 2.0
    jitter = True
    
    last_exception = None
    
    for attempt in range(max_retries + 1):
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(
                    f"{url}/a2a/{sender}",
                    json=message,
                    headers=headers
                )
                
                # Handle HTTP errors
                if response.status_code >= 400:
                    if response.status_code < 500 and attempt == 0:
                        # Client errors (4xx) should not be retried
                        response.raise_for_status()
                    elif response.status_code >= 500:
                        # Server errors (5xx) should be retried
                        raise httpx.HTTPStatusError(
                            f"Server error: {response.status_code}",
                            request=response.request,
                            response=response
                        )
                
                # Parse and validate response
                response_data = response.json()
                
                # Validate A2A response structure
                if "jsonrpc" not in response_data or response_data["jsonrpc"] != "2.0":
                    raise ValueError("Invalid A2A response: missing or invalid jsonrpc field")
                
                if "id" not in response_data:
                    raise ValueError("Invalid A2A response: missing id field")
                
                if response_data["id"] != message["id"]:
                    raise ValueError("Invalid A2A response: id mismatch")
                
                # Check for errors in response
                if "error" in response_data and response_data["error"]:
                    error_code = response_data["error"].get("code", -1)
                    error_message = response_data["error"].get("message", "Unknown error")
                    raise ValueError(f"A2A error {error_code}: {error_message}")
                
                return response_data
                
        except (httpx.ConnectError, httpx.TimeoutException, httpx.HTTPStatusError) as e:
            last_exception = e
            
            # Don't retry on the last attempt
            if attempt == max_retries:
                break
            
            # Calculate delay with exponential backoff and jitter
            delay = min(base_delay * (exponential_base ** attempt), max_delay)
            if jitter:
                delay = delay * (0.5 + random.random() * 0.5)
            
            print(f"A2A request failed (attempt {attempt + 1}/{max_retries + 1}): {e}")
            print(f"Retrying in {delay:.2f} seconds...")
            
            await asyncio.sleep(delay)
            
        except Exception as e:
            # Non-retryable errors
            last_exception = e
            break
    
    # All retries exhausted
    if last_exception:
        raise last_exception
    else:
        raise Exception("A2A request failed after all retries")


def create_success_response(request_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Create a successful A2A response.
    
    Args:
        request_id: ID from the original request
        payload: Success response payload
    
    Returns:
        A2A success response dictionary
    """
    response = A2AResponse(
        id=request_id,
        result={
            "status": "success",
            "payload": payload,
            "timestamp": datetime.utcnow().isoformat()
        }
    )
    
    return response.model_dump(mode="json")


def create_error_response(
    request_id: str,
    error_code: int,
    error_message: str,
    error_data: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Create an error A2A response.
    
    Args:
        request_id: ID from the original request
        error_code: Error code
        error_message: Error message
        error_data: Optional additional error data
    
    Returns:
        A2A error response dictionary
    """
    response = A2AResponse(
        id=request_id,
        error={
            "code": error_code,
            "message": error_message,
            "data": error_data or {},
            "timestamp": datetime.utcnow().isoformat()
        }
    )
    
    return response.model_dump(mode="json")


def validate_a2a_request(request_data: Dict[str, Any]) -> bool:
    """
    Validate A2A request structure.
    
    Args:
        request_data: Request data to validate
    
    Returns:
        True if valid, raises ValueError if invalid
    """
    try:
        A2ARequest(**request_data)
        return True
    except Exception as e:
        raise ValueError(f"Invalid A2A request: {e}")


# Content hashing utilities
def hash_content(content: str) -> str:
    """Generate SHA-256 hash of content for caching."""
    return hashlib.sha256(content.encode('utf-8')).hexdigest()