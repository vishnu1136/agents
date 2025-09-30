"""
Data Collector Agent - Specialized FastAPI service for collecting research sources.
Implements A2A protocol endpoints for source collection via NewsAPI/RSS.
"""
import asyncio
import os
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
import re
import hashlib

import httpx
from fastapi import FastAPI, HTTPException, Depends, Request, Security
from fastapi.security import HTTPBearer
from pydantic import BaseModel
import uvicorn
from dotenv import load_dotenv
import feedparser

from common.a2a import (
    A2ARequest, AgentCard, create_success_response, create_error_response,
    validate_a2a_request
)
from common.auth import require_a2a_auth, validate_a2a_token

load_dotenv()

app = FastAPI(
    title="Data Collector Agent",
    description="Specialized agent for collecting research sources via NewsAPI and RSS",
    version="1.0.0"
)

# Configuration
NEWSAPI_KEY = os.getenv("NEWSAPI_KEY")
NEWSAPI_BASE_URL = "https://newsapi.org/v2"

# Agent metadata
AGENT_CARD = AgentCard(
    name="data_collector",
    description="Collects research sources from news APIs, RSS feeds, and web sources",
    version="1.0.0",
    capabilities=[
        "news_collection",
        "rss_parsing",
        "content_deduplication",
        "text_cleaning",
        "source_metadata_extraction"
    ],
    methods={
        "collect_sources": {
            "description": "Collect research sources on a given topic",
            "parameters": {
                "topic": {"type": "string", "required": True, "description": "Research topic"},
                "max_sources": {"type": "integer", "required": False, "default": 20, "description": "Maximum number of sources to collect"},
                "source_types": {"type": "array", "required": False, "default": ["news"], "description": "Types of sources to collect"},
                "date_range": {"type": "integer", "required": False, "default": 7, "description": "Days to look back for sources"}
            },
            "returns": {
                "sources": {"type": "array", "description": "List of collected source documents"},
                "metadata": {"type": "object", "description": "Collection metadata"}
            }
        }
    }
)


class CollectSourcesRequest(BaseModel):
    """Request model for collect_sources method."""
    topic: str
    max_sources: Optional[int] = 20
    source_types: Optional[List[str]] = ["news"]
    date_range: Optional[int] = 7


def clean_text(text: str) -> str:
    """Clean and normalize text content."""
    if not text:
        return ""
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Remove HTML tags if any
    text = re.sub(r'<[^>]+>', '', text)
    
    # Remove special characters but keep basic punctuation
    text = re.sub(r'[^\w\s\.\,\!\?\-\:]', ' ', text)
    
    # Remove extra spaces
    text = ' '.join(text.split())
    
    return text.strip()


def deduplicate_sources(sources: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Remove duplicate sources based on content similarity."""
    seen_hashes = set()
    unique_sources = []
    
    for source in sources:
        # Create hash from title and first 200 chars of content
        content_sample = (source.get('title', '') + ' ' + source.get('content', ''))[:200]
        content_hash = hashlib.md5(content_sample.lower().encode()).hexdigest()
        
        if content_hash not in seen_hashes:
            seen_hashes.add(content_hash)
            unique_sources.append(source)
    
    return unique_sources


async def collect_news_sources(topic: str, max_sources: int, date_range: int) -> List[Dict[str, Any]]:
    """Collect sources from NewsAPI."""
    if not NEWSAPI_KEY:
        return []
    
    sources = []
    
    try:
        # Calculate date range
        end_date = datetime.now()
        start_date = end_date - timedelta(days=date_range)
        
        # Prepare NewsAPI request
        params = {
            'q': topic,
            'apiKey': NEWSAPI_KEY,
            'sortBy': 'relevancy',
            'pageSize': min(max_sources, 100),
            'from': start_date.strftime('%Y-%m-%d'),
            'to': end_date.strftime('%Y-%m-%d'),
            'language': 'en'
        }
        
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.get(f"{NEWSAPI_BASE_URL}/everything", params=params)
            response.raise_for_status()
            
            data = response.json()
            articles = data.get('articles', [])
            
            for article in articles:
                if len(sources) >= max_sources:
                    break
                
                # Extract and clean article data
                title = clean_text(article.get('title', ''))
                description = clean_text(article.get('description', ''))
                content = clean_text(article.get('content', ''))
                
                # Combine description and content
                full_content = f"{description} {content}".strip()
                
                if title and full_content:
                    source_doc = {
                        'title': title,
                        'url': article.get('url', ''),
                        'content': full_content,
                        'source_type': 'news',
                        'metadata': {
                            'author': article.get('author'),
                            'source_name': article.get('source', {}).get('name'),
                            'published_at': article.get('publishedAt'),
                            'url_to_image': article.get('urlToImage')
                        }
                    }
                    sources.append(source_doc)
    
    except Exception as e:
        print(f"Error collecting news sources: {e}")
    
    return sources


RSS_FEEDS = [
    # Tech/AI
    "https://www.technologyreview.com/feed/",
    "https://techcrunch.com/feed/",
    "https://www.wired.com/feed/rss",
    "https://venturebeat.com/category/ai/feed/",
    "https://www.zdnet.com/topic/artificial-intelligence/rss.xml",
    "https://feeds.arstechnica.com/arstechnica/index",
    "https://www.theverge.com/rss/index.xml",
    # Global News
    "https://feeds.bbci.co.uk/news/rss.xml",
    "http://rss.cnn.com/rss/edition.rss",
    "http://feeds.reuters.com/Reuters/worldNews",
    "https://www.theguardian.com/world/rss",
    "https://www.aljazeera.com/xml/rss/all.xml",
    "https://apnews.com/rss",
    "https://feeds.npr.org/1001/rss.xml",
    "https://rss.nytimes.com/services/xml/rss/nyt/HomePage.xml",
    "https://news.google.com/rss",
    # Indian News
    "http://feeds.feedburner.com/NDTV-LatestNews",
    "https://www.indiatoday.in/rss/home",
    "https://indianexpress.com/feed",
    "https://timesofindia.indiatimes.com/rssfeedstopstories.cms",
    "https://www.freepressjournal.in/rss-feed",
    "https://www.nseindia.com/rss-feed",
]


async def collect_rss_sources(topic: str, max_sources: int) -> List[Dict[str, Any]]:
    """Collect sources from RSS feeds using feedparser."""
    sources = []
    for feed_url in RSS_FEEDS:
        try:
            parsed = feedparser.parse(feed_url)
            for entry in parsed.entries:
                if len(sources) >= max_sources:
                    break
                # Basic topic filter (in title or summary)
                title = entry.get('title', '')
                summary = entry.get('summary', '')
                if topic.lower() in title.lower() or topic.lower() in summary.lower():
                    source_doc = {
                        'title': clean_text(title),
                        'url': entry.get('link', ''),
                        'content': clean_text(summary),
                        'source_type': 'rss',
                        'metadata': {
                            'published_at': entry.get('published', ''),
                            'feed_url': feed_url
                        }
                    }
                    sources.append(source_doc)
        except Exception as e:
            print(f"Error parsing RSS feed {feed_url}: {e}")
    return sources


async def collect_sources_impl(
    topic: str,
    max_sources: int = 20,
    source_types: List[str] = None,
    date_range: int = 7
) -> Dict[str, Any]:
    """
    Implementation of the collect_sources method.
    
    Args:
        topic: Research topic
        max_sources: Maximum number of sources to collect
        source_types: Types of sources to collect
        date_range: Days to look back for sources
    
    Returns:
        Dictionary containing collected sources and metadata
    """
    if source_types is None:
        source_types = ["news"]
    
    all_sources = []
    collection_metadata = {
        'topic': topic,
        'requested_max_sources': max_sources,
        'source_types': source_types,
        'date_range_days': date_range,
        'collection_started_at': datetime.utcnow().isoformat(),
        'collection_stats': {}
    }
    
    # Collect from different source types
    for source_type in source_types:
        try:
            if source_type == "news":
                sources = await collect_news_sources(topic, max_sources, date_range)
                all_sources.extend(sources)
                collection_metadata['collection_stats']['news_collected'] = len(sources)
            
            elif source_type == "rss":
                sources = await collect_rss_sources(topic, max_sources)
                all_sources.extend(sources)
                collection_metadata['collection_stats']['rss_collected'] = len(sources)
            
        except Exception as e:
            collection_metadata['collection_stats'][f'{source_type}_error'] = str(e)
    
    # Deduplicate sources
    unique_sources = deduplicate_sources(all_sources)
    
    # Limit to max_sources
    final_sources = unique_sources[:max_sources]
    
    # Update metadata
    collection_metadata.update({
        'total_sources_found': len(all_sources),
        'unique_sources_found': len(unique_sources),
        'final_sources_returned': len(final_sources),
        'collection_completed_at': datetime.utcnow().isoformat()
    })
    
    return {
        'sources': final_sources,
        'metadata': collection_metadata
    }


# A2A Protocol Endpoints

@app.get("/test-endpoint")
async def test_endpoint():
    """Test endpoint to verify code updates."""
    return {"message": "Code updated successfully", "timestamp": datetime.utcnow().isoformat()}


@app.post("/simple-test/{sender}")
async def simple_test_endpoint(sender: str, body: dict):
    """Simple test endpoint without A2ARequest."""
    return {"message": "Simple endpoint working", "sender": sender, "body": body}


@app.post("/test-a2a-no-auth/{sender}")
async def test_a2a_no_auth_endpoint(
    sender: str,
    a2a_request: A2ARequest
):
    """Test A2A endpoint without auth dependency."""
    return {"message": "A2A no auth working", "sender": sender, "method": a2a_request.method}


@app.post("/test-a2a/{sender}")
async def test_a2a_endpoint(
    sender: str,
    a2a_request: A2ARequest,
    _auth: str = Depends(require_a2a_auth)
):
    """Test A2A endpoint with simplified structure."""
    return {"message": "A2A endpoint working", "sender": sender, "method": a2a_request.method}


@app.post("/debug-a2a/{sender}")
async def debug_a2a_endpoint(sender: str, request: Request):
    """Debug endpoint to test manual request parsing."""
    try:
        body = await request.json()
        return {"sender": sender, "body": body, "message": "Debug endpoint working"}
    except Exception as e:
        return {"error": str(e)}


@app.post("/a2a/{sender}")
async def a2a_endpoint(
    sender: str,
    request: Request,
    _auth: str = Depends(validate_a2a_token)
):
    """
    Main A2A protocol endpoint for the Data Collector Agent.
    """
    try:
        # Manually parse the request body as A2ARequest
        body = await request.json()
        a2a_request = A2ARequest(**body)
        
        # Validate A2A request structure
        validate_a2a_request(a2a_request.model_dump())
        
        # Route to appropriate method
        if a2a_request.method == "collect_sources":
            # Extract and validate parameters
            params = a2a_request.params
            topic = params.get("topic")
            
            if not topic:
                return create_error_response(
                    a2a_request.id,
                    -32602,  # Invalid params
                    "Missing required parameter: topic"
                )
            
            # Execute collection
            result = await collect_sources_impl(
                topic=topic,
                max_sources=params.get("max_sources", 20),
                source_types=params.get("source_types", ["news"]),
                date_range=params.get("date_range", 7)
            )
            
            return create_success_response(a2a_request.id, result)
        
        else:
            return create_error_response(
                a2a_request.id,
                -32601,  # Method not found
                f"Method '{a2a_request.method}' not found"
            )
    
    except Exception as e:
        return create_error_response(
            a2a_request.id,
            -32603,  # Internal error
            f"Internal error: {str(e)}"
        )


@app.get("/agent-card", response_model=AgentCard)
async def get_agent_card():
    """Return agent capability card."""
    return AGENT_CARD


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "agent": "data_collector",
        "version": "1.0.0"
    }


if __name__ == "__main__":
    uvicorn.run(
        "data_collector:app",
        host="0.0.0.0",
        port=9081,
        reload=True
    )