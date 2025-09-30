"""
Trend Analyzer Agent - Specialized FastAPI service for analyzing trends in collected data.
Implements A2A protocol endpoints for document clustering and LLM-based analysis.
"""
import asyncio
import os
import hashlib
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple
import json

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
import httpx
from fastapi import FastAPI, HTTPException, Depends, Request, Request, Security
from fastapi.security import APIKeyHeader
from pydantic import BaseModel
import uvicorn
from dotenv import load_dotenv
import openai

from common.a2a import (
    A2ARequest, AgentCard, create_success_response, create_error_response,
    validate_a2a_request, hash_content
)
from common.auth import require_a2a_auth, validate_a2a_token
from common.database import get_cached_embedding, save_embedding_cache

load_dotenv()

app = FastAPI(
    title="Trend Analyzer Agent", 
    description="Specialized agent for analyzing trends and patterns in collected documents",
    version="1.0.0"
)

# Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
openai.api_key = OPENAI_API_KEY

# Agent metadata
AGENT_CARD = AgentCard(
    name="trend_analyzer",
    description="Analyzes trends, patterns, and sentiments in collected research documents",
    version="1.0.0",
    capabilities=[
        "document_clustering",
        "trend_analysis",
        "sentiment_analysis", 
        "entity_extraction",
        "embedding_generation",
        "pattern_recognition"
    ],
    methods={
        "analyze_trends": {
            "description": "Analyze trends and patterns in collected documents",
            "parameters": {
                "sources": {"type": "array", "required": True, "description": "List of source documents to analyze"},
                "analysis_types": {"type": "array", "required": False, "default": ["trends", "sentiment", "entities"], "description": "Types of analysis to perform"},
                "num_clusters": {"type": "integer", "required": False, "default": 5, "description": "Number of clusters for document grouping"},
                "min_cluster_size": {"type": "integer", "required": False, "default": 2, "description": "Minimum documents per cluster"}
            },
            "returns": {
                "analysis": {"type": "object", "description": "Comprehensive trend analysis results"},
                "clusters": {"type": "array", "description": "Document clusters with analysis"},
                "metadata": {"type": "object", "description": "Analysis metadata and statistics"}
            }
        }
    }
)


class AnalyzeTrendsRequest(BaseModel):
    """Request model for analyze_trends method."""
    sources: List[Dict[str, Any]]
    analysis_types: Optional[List[str]] = ["trends", "sentiment", "entities"]
    num_clusters: Optional[int] = 5
    min_cluster_size: Optional[int] = 2


async def generate_embeddings(texts: List[str]) -> List[List[float]]:
    """
    Generate embeddings for texts using OpenAI API with caching.
    
    Args:
        texts: List of text strings
    
    Returns:
        List of embedding vectors
    """
    embeddings = []
    
    for text in texts:
        try:
            # Check cache first
            text_hash = hash_content(text)
            cached_embedding = await get_cached_embedding(text_hash)
            
            if cached_embedding:
                embeddings.append(cached_embedding)
            else:
                # Generate new embedding
                async with httpx.AsyncClient(timeout=60.0) as client:
                    response = await client.post(
                        "https://api.openai.com/v1/embeddings",
                        headers={
                            "Authorization": f"Bearer {OPENAI_API_KEY}",
                            "Content-Type": "application/json"
                        },
                        json={
                            "model": "text-embedding-ada-002",
                            "input": text[:8000]  # Limit input length
                        }
                    )
                    response.raise_for_status()
                    
                    data = response.json()
                    embedding = data["data"][0]["embedding"]
                    
                    # Cache the embedding
                    await save_embedding_cache(text_hash, embedding, "text-embedding-ada-002")
                    embeddings.append(embedding)
        
        except Exception as e:
            print(f"Error generating embedding: {e}")
            # Fallback to zero vector
            embeddings.append([0.0] * 1536)  # Ada-002 dimension
    
    return embeddings


def cluster_documents(documents: List[Dict[str, Any]], embeddings: List[List[float]], 
                     num_clusters: int, min_cluster_size: int) -> List[List[Dict[str, Any]]]:
    """
    Cluster documents based on embeddings.
    
    Args:
        documents: List of document dictionaries
        embeddings: List of embedding vectors
        num_clusters: Number of clusters
        min_cluster_size: Minimum documents per cluster
    
    Returns:
        List of document clusters
    """
    if len(documents) < num_clusters:
        # If we have fewer documents than clusters, put each doc in its own cluster
        return [[doc] for doc in documents]
    
    try:
        # Convert embeddings to numpy array
        embedding_matrix = np.array(embeddings)
        
        # Perform K-means clustering
        kmeans = KMeans(n_clusters=num_clusters, random_state=42)
        cluster_labels = kmeans.fit_predict(embedding_matrix)
        
        # Group documents by cluster
        clusters = [[] for _ in range(num_clusters)]
        for i, label in enumerate(cluster_labels):
            clusters[label].append(documents[i])
        
        # Filter out clusters that are too small
        valid_clusters = [cluster for cluster in clusters if len(cluster) >= min_cluster_size]
        
        # If no valid clusters, create one big cluster
        if not valid_clusters:
            valid_clusters = [documents]
        
        return valid_clusters
    
    except Exception as e:
        print(f"Error clustering documents: {e}")
        # Fallback: single cluster with all documents
        return [documents]


async def analyze_cluster_with_llm(cluster: List[Dict[str, Any]], analysis_types: List[str]) -> Dict[str, Any]:
    """
    Analyze a document cluster using LLM.
    
    Args:
        cluster: List of documents in the cluster
        analysis_types: Types of analysis to perform
    
    Returns:
        Analysis results for the cluster
    """
    # Prepare cluster content for analysis
    cluster_titles = [doc.get('title', '') for doc in cluster]
    cluster_content = [doc.get('content', '') for doc in cluster]
    
    # Create analysis prompt
    analysis_prompt = f"""
    Analyze the following group of {len(cluster)} related documents and provide insights on:

    {"- Trending topics and themes" if "trends" in analysis_types else ""}
    {"- Overall sentiment and emotional tone" if "sentiment" in analysis_types else ""}  
    {"- Key entities, people, organizations mentioned" if "entities" in analysis_types else ""}

    Documents:
    """
    
    for i, (title, content) in enumerate(zip(cluster_titles, cluster_content)):
        # Limit content length to avoid token limits
        limited_content = content[:500] if len(content) > 500 else content
        analysis_prompt += f"\n{i+1}. Title: {title}\nContent: {limited_content}\n"
    
    analysis_prompt += """
    
    Please provide a structured analysis in the following JSON format:
    {
        "main_themes": ["theme1", "theme2", "theme3"],
        "sentiment": {
            "overall": "positive/negative/neutral",
            "confidence": 0.8,
            "reasoning": "explanation"
        },
        "key_entities": {
            "people": ["person1", "person2"],
            "organizations": ["org1", "org2"],
            "locations": ["location1", "location2"],
            "topics": ["topic1", "topic2"]
        },
        "trends": {
            "emerging_patterns": ["pattern1", "pattern2"],
            "significance": "high/medium/low",
            "insights": "detailed analysis"
        },
        "summary": "Brief summary of key findings"
    }
    """
    
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {OPENAI_API_KEY}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": "gpt-3.5-turbo",
                    "messages": [
                        {"role": "system", "content": "You are an expert research analyst. Provide structured, insightful analysis of document clusters."},
                        {"role": "user", "content": analysis_prompt}
                    ],
                    "temperature": 0.3,
                    "max_tokens": 1500
                }
            )
            response.raise_for_status()
            
            data = response.json()
            analysis_text = data["choices"][0]["message"]["content"]
            
            # Try to parse JSON from the response
            try:
                # Extract JSON from response (handle cases where LLM adds extra text)
                json_start = analysis_text.find('{')
                json_end = analysis_text.rfind('}') + 1
                if json_start >= 0 and json_end > json_start:
                    analysis_json = json.loads(analysis_text[json_start:json_end])
                    return analysis_json
                else:
                    raise ValueError("No JSON found in response")
            except (json.JSONDecodeError, ValueError):
                # Fallback: create structured response from text
                return {
                    "main_themes": ["Content analysis"],
                    "sentiment": {
                        "overall": "neutral",
                        "confidence": 0.5,
                        "reasoning": "Could not parse structured analysis"
                    },
                    "key_entities": {
                        "people": [],
                        "organizations": [],
                        "locations": [],
                        "topics": []
                    },
                    "trends": {
                        "emerging_patterns": [],
                        "significance": "unknown",
                        "insights": analysis_text[:500]
                    },
                    "summary": analysis_text[:200] + "..." if len(analysis_text) > 200 else analysis_text
                }
    
    except Exception as e:
        print(f"Error in LLM analysis: {e}")
        return {
            "main_themes": ["Analysis error"],
            "sentiment": {"overall": "neutral", "confidence": 0.0, "reasoning": f"Error: {str(e)}"},
            "key_entities": {"people": [], "organizations": [], "locations": [], "topics": []},
            "trends": {"emerging_patterns": [], "significance": "unknown", "insights": f"Error occurred: {str(e)}"},
            "summary": f"Analysis failed due to error: {str(e)}"
        }


async def analyze_trends_impl(
    sources: List[Dict[str, Any]],
    analysis_types: List[str] = None,
    num_clusters: int = 5,
    min_cluster_size: int = 2
) -> Dict[str, Any]:
    """
    Implementation of the analyze_trends method.
    
    Args:
        sources: List of source documents
        analysis_types: Types of analysis to perform
        num_clusters: Number of clusters for grouping
        min_cluster_size: Minimum documents per cluster
    
    Returns:
        Comprehensive trend analysis results
    """
    if analysis_types is None:
        analysis_types = ["trends", "sentiment", "entities"]
    
    analysis_metadata = {
        'analysis_started_at': datetime.utcnow().isoformat(),
        'total_sources': len(sources),
        'analysis_types': analysis_types,
        'clustering_config': {
            'num_clusters': num_clusters,
            'min_cluster_size': min_cluster_size
        }
    }
    
    if not sources:
        return {
            'analysis': {
                'overall_sentiment': 'neutral',
                'main_themes': [],
                'key_insights': 'No sources provided for analysis'
            },
            'clusters': [],
            'metadata': analysis_metadata
        }
    
    try:
        # Step 1: Generate embeddings for all documents
        print(f"Generating embeddings for {len(sources)} documents...")
        document_texts = [f"{doc.get('title', '')} {doc.get('content', '')}" for doc in sources]
        embeddings = await generate_embeddings(document_texts)
        
        # Step 2: Cluster documents
        print(f"Clustering documents into {num_clusters} clusters...")
        clusters = cluster_documents(sources, embeddings, num_clusters, min_cluster_size)
        
        # Step 3: Analyze each cluster with LLM
        print(f"Analyzing {len(clusters)} clusters...")
        cluster_analyses = []
        for i, cluster in enumerate(clusters):
            print(f"Analyzing cluster {i+1}/{len(clusters)} with {len(cluster)} documents...")
            cluster_analysis = await analyze_cluster_with_llm(cluster, analysis_types)
            cluster_analyses.append({
                'cluster_id': i,
                'document_count': len(cluster),
                'documents': cluster,
                'analysis': cluster_analysis
            })
        
        # Step 4: Aggregate overall analysis
        all_themes = []
        all_entities = {'people': [], 'organizations': [], 'locations': [], 'topics': []}
        sentiment_scores = []
        all_insights = []
        
        for cluster_result in cluster_analyses:
            analysis = cluster_result['analysis']
            all_themes.extend(analysis.get('main_themes', []))
            
            # Aggregate entities
            entities = analysis.get('key_entities', {})
            for entity_type in all_entities:
                all_entities[entity_type].extend(entities.get(entity_type, []))
            
            # Collect sentiment info
            sentiment = analysis.get('sentiment', {})
            if sentiment.get('overall') == 'positive':
                sentiment_scores.append(1)
            elif sentiment.get('overall') == 'negative':
                sentiment_scores.append(-1)
            else:
                sentiment_scores.append(0)
            
            # Collect insights
            trends = analysis.get('trends', {})
            if trends.get('insights'):
                all_insights.append(trends['insights'])
        
        # Calculate overall sentiment
        if sentiment_scores:
            avg_sentiment = sum(sentiment_scores) / len(sentiment_scores)
            if avg_sentiment > 0.2:
                overall_sentiment = 'positive'
            elif avg_sentiment < -0.2:
                overall_sentiment = 'negative'
            else:
                overall_sentiment = 'neutral'
        else:
            overall_sentiment = 'neutral'
        
        # Deduplicate and rank themes/entities
        unique_themes = list(set(all_themes))[:10]  # Top 10 themes
        for entity_type in all_entities:
            # Count occurrences and take top items
            entity_counts = {}
            for entity in all_entities[entity_type]:
                entity_counts[entity] = entity_counts.get(entity, 0) + 1
            all_entities[entity_type] = sorted(entity_counts.keys(), key=lambda x: entity_counts[x], reverse=True)[:10]
        
        # Overall analysis
        overall_analysis = {
            'overall_sentiment': overall_sentiment,
            'sentiment_distribution': {
                'positive': len([s for s in sentiment_scores if s > 0]),
                'neutral': len([s for s in sentiment_scores if s == 0]),
                'negative': len([s for s in sentiment_scores if s < 0])
            },
            'main_themes': unique_themes,
            'key_entities': all_entities,
            'key_insights': ' '.join(all_insights[:3]),  # Top 3 insights
            'cluster_count': len(clusters),
            'total_documents_analyzed': len(sources)
        }
        
        analysis_metadata.update({
            'analysis_completed_at': datetime.utcnow().isoformat(),
            'clusters_created': len(clusters),
            'embeddings_generated': len(embeddings),
            'llm_calls_made': len(cluster_analyses)
        })
        
        return {
            'analysis': overall_analysis,
            'clusters': cluster_analyses,
            'metadata': analysis_metadata
        }
    
    except Exception as e:
        print(f"Error in trend analysis: {e}")
        analysis_metadata['error'] = str(e)
        
        return {
            'analysis': {
                'overall_sentiment': 'neutral',
                'main_themes': [],
                'key_insights': f'Analysis failed: {str(e)}'
            },
            'clusters': [],
            'metadata': analysis_metadata
        }


# A2A Protocol Endpoints

@app.post("/a2a/{sender}")
async def a2a_endpoint(
    sender: str,
    request: Request,
    _auth: str = Depends(validate_a2a_token)
):
    """
    Main A2A protocol endpoint for the Trend Analyzer Agent.
    """
    try:
        # Manually parse the request body as A2ARequest
        body = await request.json()
        a2a_request = A2ARequest(**body)
        
        # Validate A2A request structure
        validate_a2a_request(a2a_request.model_dump())
        
        # Route to appropriate method
        if a2a_request.method == "analyze_trends":
            # Extract and validate parameters
            params = a2a_request.params
            sources = params.get("sources")
            
            if not sources or not isinstance(sources, list):
                return create_error_response(
                    a2a_request.id,
                    -32602,  # Invalid params
                    "Missing or invalid required parameter: sources (must be a list)"
                )
            
            # Execute analysis
            result = await analyze_trends_impl(
                sources=sources,
                analysis_types=params.get("analysis_types", ["trends", "sentiment", "entities"]),
                num_clusters=params.get("num_clusters", 5),
                min_cluster_size=params.get("min_cluster_size", 2)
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
        "agent": "trend_analyzer",
        "version": "1.0.0"
    }


if __name__ == "__main__":
    uvicorn.run(
        "trend_analyzer:app",
        host="0.0.0.0",
        port=9082,
        reload=True
    )