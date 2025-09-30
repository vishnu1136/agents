"""
Authentication and security utilities for A2A Protocol.
Implements Bearer token validation and rate limiting.
"""
from typing import Optional
import os
import time
from collections import defaultdict, deque
from datetime import datetime, timedelta

from fastapi import HTTPException, Security, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from dotenv import load_dotenv

load_dotenv()

# Authentication configuration
A2A_TOKEN = os.getenv("A2A_TOKEN")
api_key_header = HTTPBearer(auto_error=False)

# Rate limiting storage (in production, use Redis)
rate_limit_storage = defaultdict(deque)
RATE_LIMIT_REQUESTS = 100  # requests per window
RATE_LIMIT_WINDOW = 60  # window in seconds


def validate_a2a_token(authorization: Optional[HTTPAuthorizationCredentials] = Security(api_key_header)) -> str:
    """
    Validate A2A Bearer token from Authorization header.
    
    Args:
        authorization: HTTPAuthorizationCredentials object from FastAPI
    
    Returns:
        Sender identifier if valid
        
    Raises:
        HTTPException: If token is invalid or missing
    """
    if not authorization:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Authorization header",
            headers={"WWW-Authenticate": "Bearer"}
        )
    
    token = authorization.credentials
    
    if not A2A_TOKEN:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Server configuration error: A2A_TOKEN not set"
        )
    
    if token != A2A_TOKEN:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid A2A token",
            headers={"WWW-Authenticate": "Bearer"}
        )
    
    return "authenticated"  # In a real system, this would return sender identity


def check_rate_limit(client_id: str, max_requests: int = RATE_LIMIT_REQUESTS, 
                    window_seconds: int = RATE_LIMIT_WINDOW) -> bool:
    """
    Check if client has exceeded rate limit.
    
    Args:
        client_id: Client identifier (IP, user ID, etc.)
        max_requests: Maximum requests allowed in window
        window_seconds: Time window in seconds
    
    Returns:
        True if under limit, False if exceeded
    """
    now = time.time()
    window_start = now - window_seconds
    
    # Clean old entries
    client_requests = rate_limit_storage[client_id]
    while client_requests and client_requests[0] < window_start:
        client_requests.popleft()
    
    # Check if over limit
    if len(client_requests) >= max_requests:
        return False
    
    # Add current request
    client_requests.append(now)
    return True


def enforce_rate_limit(client_id: str, max_requests: int = RATE_LIMIT_REQUESTS,
                      window_seconds: int = RATE_LIMIT_WINDOW):
    """
    Enforce rate limiting with HTTP 429 response.
    
    Args:
        client_id: Client identifier
        max_requests: Maximum requests allowed in window
        window_seconds: Time window in seconds
        
    Raises:
        HTTPException: If rate limit exceeded
    """
    if not check_rate_limit(client_id, max_requests, window_seconds):
        retry_after = window_seconds
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded. Maximum {max_requests} requests per {window_seconds} seconds.",
            headers={"Retry-After": str(retry_after)}
        )


def get_client_identifier(request) -> str:
    """
    Extract client identifier from request for rate limiting.
    In production, this could use JWT claims, API keys, etc.
    
    Args:
        request: FastAPI request object
    
    Returns:
        Client identifier string
    """
    # Use X-Forwarded-For if behind a proxy, otherwise use client IP
    forwarded_for = request.headers.get("X-Forwarded-For")
    if forwarded_for:
        return forwarded_for.split(",")[0].strip()
    
    client_host = getattr(request.client, "host", "unknown")
    return client_host


class A2ASecurityDependency:
    """FastAPI dependency for A2A authentication and rate limiting."""
    
    def __init__(self, enable_rate_limit: bool = True):
        self.enable_rate_limit = enable_rate_limit
    
    def __call__(self, request, token: str = Security(api_key_header)) -> str:
        """
        Validate A2A request with authentication and rate limiting.
        
        Args:
            request: FastAPI request object
            token: Extracted bearer token
            
        Returns:
            Authenticated sender identifier
        """
        # Validate token
        sender = validate_a2a_token(token)
        
        # Apply rate limiting
        if self.enable_rate_limit:
            client_id = get_client_identifier(request)
            enforce_rate_limit(client_id)
        
        return sender


# Create dependency instances
require_a2a_auth = A2ASecurityDependency(enable_rate_limit=True)
require_a2a_auth_no_rate_limit = A2ASecurityDependency(enable_rate_limit=False)