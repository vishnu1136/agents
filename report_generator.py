"""
Report Generator Agent - Specialized FastAPI service for generating research reports.
Implements A2A protocol endpoints for creating comprehensive Markdown reports with optional visualizations.
"""
import asyncio
import os
from datetime import datetime
from typing import Dict, List, Any, Optional
import base64

import httpx
from fastapi import FastAPI, HTTPException, Depends, Request, Security
from pydantic import BaseModel
import uvicorn
from dotenv import load_dotenv
import openai

from common.a2a import (
    A2ARequest, AgentCard, create_success_response, create_error_response,
    validate_a2a_request
)
from common.auth import require_a2a_auth, api_key_header, validate_a2a_token

load_dotenv()

app = FastAPI(
    title="Report Generator Agent",
    description="Specialized agent for generating comprehensive research reports with optional visualizations",
    version="1.0.0"
)

# Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
openai.api_key = OPENAI_API_KEY

# Agent metadata
AGENT_CARD = AgentCard(
    name="report_generator",
    description="Generates comprehensive research reports in Markdown format with optional DALL-E visualizations",
    version="1.0.0",
    capabilities=[
        "markdown_report_generation",
        "executive_summary_creation",
        "data_visualization_prompting",
        "image_generation_dalle",
        "citation_formatting",
        "structured_analysis_reporting"
    ],
    methods={
        "generate_report": {
            "description": "Generate a comprehensive research report from analyzed data",
            "parameters": {
                "analysis_data": {"type": "object", "required": True, "description": "Analysis results from trend analyzer"},
                "topic": {"type": "string", "required": True, "description": "Research topic"},
                "report_format": {"type": "string", "required": False, "default": "markdown", "description": "Output format"},
                "include_visualization": {"type": "boolean", "required": False, "default": True, "description": "Whether to generate visualization"},
                "report_style": {"type": "string", "required": False, "default": "comprehensive", "description": "Report style (executive, comprehensive, technical)"}
            },
            "returns": {
                "report": {"type": "string", "description": "Generated report content"},
                "visualization": {"type": "object", "description": "Optional visualization data"},
                "metadata": {"type": "object", "description": "Report generation metadata"}
            }
        }
    }
)


class GenerateReportRequest(BaseModel):
    """Request model for generate_report method."""
    analysis_data: Dict[str, Any]
    topic: str
    report_format: Optional[str] = "markdown"
    include_visualization: Optional[bool] = True
    report_style: Optional[str] = "comprehensive"


def format_sentiment_section(sentiment_data: Dict[str, Any]) -> str:
    """Format sentiment analysis section for the report."""
    sentiment = sentiment_data.get('overall', 'neutral')
    distribution = sentiment_data.get('sentiment_distribution', {})
    
    section = f"""## Sentiment Analysis

**Overall Sentiment:** {sentiment.title()}

**Sentiment Distribution:**
- Positive: {distribution.get('positive', 0)} document clusters
- Neutral: {distribution.get('neutral', 0)} document clusters  
- Negative: {distribution.get('negative', 0)} document clusters
"""
    
    return section


def format_themes_section(themes: List[str]) -> str:
    """Format main themes section for the report."""
    if not themes:
        return "## Main Themes\n\nNo significant themes identified in the analysis.\n"
    
    section = "## Main Themes\n\n"
    for i, theme in enumerate(themes[:10], 1):  # Top 10 themes
        section += f"{i}. **{theme}**\n"
    
    return section + "\n"


def format_entities_section(entities: Dict[str, List[str]]) -> str:
    """Format key entities section for the report."""
    section = "## Key Entities\n\n"
    
    for entity_type, entity_list in entities.items():
        if entity_list:
            section += f"### {entity_type.title()}\n"
            for entity in entity_list[:8]:  # Top 8 per category
                section += f"- {entity}\n"
            section += "\n"
    
    if not any(entities.values()):
        section += "No significant entities identified in the analysis.\n"
    
    return section


def format_cluster_analysis(clusters: List[Dict[str, Any]]) -> str:
    """Format detailed cluster analysis for the report."""
    if not clusters:
        return "## Detailed Analysis\n\nNo cluster analysis available.\n"
    
    section = "## Detailed Analysis\n\n"
    
    for i, cluster in enumerate(clusters, 1):
        analysis = cluster.get('analysis', {})
        doc_count = cluster.get('document_count', 0)
        
        section += f"### Cluster {i}: {doc_count} Documents\n\n"
        
        # Main themes for this cluster
        themes = analysis.get('main_themes', [])
        if themes:
            section += f"**Themes:** {', '.join(themes[:5])}\n\n"
        
        # Sentiment for this cluster
        sentiment = analysis.get('sentiment', {})
        if sentiment:
            section += f"**Sentiment:** {sentiment.get('overall', 'neutral')} "
            confidence = sentiment.get('confidence', 0)
            if confidence:
                section += f"(confidence: {confidence:.2f})\n"
            else:
                section += "\n"
            
            reasoning = sentiment.get('reasoning', '')
            if reasoning:
                section += f"*Reasoning: {reasoning}*\n\n"
        
        # Trends and insights
        trends = analysis.get('trends', {})
        insights = trends.get('insights', '')
        if insights:
            section += f"**Key Insights:** {insights}\n\n"
        
        # Emerging patterns
        patterns = trends.get('emerging_patterns', [])
        if patterns:
            section += f"**Emerging Patterns:**\n"
            for pattern in patterns[:3]:
                section += f"- {pattern}\n"
            section += "\n"
        
        section += "---\n\n"
    
    return section


async def generate_visualization_prompt(analysis_data: Dict[str, Any], topic: str) -> Optional[str]:
    """
    Generate a DALL-E prompt for visualizing the research findings.
    
    Args:
        analysis_data: Analysis results
        topic: Research topic
    
    Returns:
        DALL-E prompt string or None
    """
    try:
        analysis = analysis_data.get('analysis', {})
        themes = analysis.get('main_themes', [])
        sentiment = analysis.get('overall_sentiment', 'neutral')
        
        # Create context for visualization
        context_prompt = f"""
        Based on research about "{topic}", create a DALL-E prompt for a professional infographic that visualizes:
        - Main themes: {', '.join(themes[:5])}
        - Overall sentiment: {sentiment}
        - Number of data clusters analyzed: {analysis.get('cluster_count', 0)}
        
        The visualization should be:
        - Professional and clean
        - Suitable for a research report
        - Abstract/conceptual rather than literal
        - Use modern infographic style
        
        Create a concise DALL-E prompt (under 400 characters):
        """
        
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {OPENAI_API_KEY}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": "gpt-3.5-turbo",
                    "messages": [
                        {"role": "system", "content": "You are an expert at creating visual design prompts. Create concise, effective DALL-E prompts."},
                        {"role": "user", "content": context_prompt}
                    ],
                    "temperature": 0.7,
                    "max_tokens": 200
                }
            )
            response.raise_for_status()
            
            data = response.json()
            prompt = data["choices"][0]["message"]["content"].strip()
            
            # Clean up the prompt (remove quotes, extra formatting)
            prompt = prompt.replace('"', '').strip()
            return prompt[:400]  # Ensure under DALL-E limit
    
    except Exception as e:
        print(f"Error generating visualization prompt: {e}")
        return None


async def generate_dalle_visualization(prompt: str) -> Optional[Dict[str, Any]]:
    """
    Generate visualization using DALL-E API.
    
    Args:
        prompt: DALL-E prompt
    
    Returns:
        Visualization data dictionary or None
    """
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                "https://api.openai.com/v1/images/generations",
                headers={
                    "Authorization": f"Bearer {OPENAI_API_KEY}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": "dall-e-3",
                    "prompt": prompt,
                    "size": "1024x1024",
                    "quality": "standard",
                    "n": 1
                }
            )
            response.raise_for_status()
            
            data = response.json()
            image_url = data["data"][0]["url"]
            
            # Download and encode image
            image_response = await client.get(image_url)
            image_response.raise_for_status()
            
            image_data = base64.b64encode(image_response.content).decode('utf-8')
            
            return {
                "type": "dalle_visualization",
                "prompt": prompt,
                "image_url": image_url,
                "image_data_base64": image_data,
                "generated_at": datetime.utcnow().isoformat()
            }
    
    except Exception as e:
        print(f"Error generating DALL-E visualization: {e}")
        return None


async def generate_report_with_llm(
    analysis_data: Dict[str, Any],
    topic: str,
    report_style: str = "comprehensive"
) -> str:
    """
    Generate the main report content using LLM.
    
    Args:
        analysis_data: Analysis results
        topic: Research topic
        report_style: Report style
    
    Returns:
        Generated report content
    """
    analysis = analysis_data.get('analysis', {})
    clusters = analysis_data.get('clusters', [])
    metadata = analysis_data.get('metadata', {})
    
    # Create comprehensive prompt for report generation
    report_prompt = f"""
    Create a comprehensive research report on "{topic}" based on the following analysis:

    ANALYSIS OVERVIEW:
    - Total documents analyzed: {analysis.get('total_documents_analyzed', 0)}
    - Overall sentiment: {analysis.get('overall_sentiment', 'neutral')}
    - Main themes: {', '.join(analysis.get('main_themes', [])[:10])}
    - Number of clusters: {analysis.get('cluster_count', 0)}

    KEY INSIGHTS: {analysis.get('key_insights', 'No specific insights available')}

    DETAILED CLUSTER FINDINGS:
    """
    
    # Add cluster summaries
    for i, cluster in enumerate(clusters[:5], 1):  # Top 5 clusters
        cluster_analysis = cluster.get('analysis', {})
        report_prompt += f"""
    
    Cluster {i} ({cluster.get('document_count', 0)} documents):
    - Themes: {', '.join(cluster_analysis.get('main_themes', []))}
    - Sentiment: {cluster_analysis.get('sentiment', {}).get('overall', 'neutral')}
    - Insights: {cluster_analysis.get('trends', {}).get('insights', 'No insights')[:200]}
        """
    
    report_prompt += f"""
    
    Please generate a {report_style} research report with the following structure:
    
    1. Executive Summary (2-3 paragraphs)
    2. Key Findings (bullet points)
    3. Detailed Analysis (organized by main themes)
    4. Sentiment Analysis Overview
    5. Implications and Recommendations
    6. Conclusion
    
    Format in clean Markdown. Be professional, insightful, and data-driven.
    Limit to approximately 1500-2000 words.
    """
    
    try:
        async with httpx.AsyncClient(timeout=180.0) as client:
            response = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {OPENAI_API_KEY}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": "gpt-4",  # Use GPT-4 for better report quality
                    "messages": [
                        {"role": "system", "content": "You are an expert research analyst and report writer. Create comprehensive, professional research reports based on data analysis."},
                        {"role": "user", "content": report_prompt}
                    ],
                    "temperature": 0.3,
                    "max_tokens": 3000
                }
            )
            response.raise_for_status()
            
            data = response.json()
            return data["choices"][0]["message"]["content"]
    
    except Exception as e:
        print(f"Error generating report with LLM: {e}")
        
        # Fallback: generate basic report structure
        return generate_basic_report(analysis_data, topic)


def generate_basic_report(analysis_data: Dict[str, Any], topic: str) -> str:
    """Generate basic report using template (fallback)."""
    analysis = analysis_data.get('analysis', {})
    
    report = f"""# Research Report: {topic}

*Generated on {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} UTC*

## Executive Summary

This report analyzes {analysis.get('total_documents_analyzed', 0)} documents related to "{topic}". The overall sentiment of the analyzed content is {analysis.get('overall_sentiment', 'neutral')}.

## Key Findings

- **Document Coverage:** {analysis.get('total_documents_analyzed', 0)} sources analyzed
- **Sentiment:** {analysis.get('overall_sentiment', 'neutral').title()}
- **Main Themes:** {len(analysis.get('main_themes', []))} primary themes identified
- **Analysis Clusters:** {analysis.get('cluster_count', 0)} distinct topic clusters

{format_themes_section(analysis.get('main_themes', []))}

{format_sentiment_section(analysis)}

{format_entities_section(analysis.get('key_entities', {}))}

{format_cluster_analysis(analysis_data.get('clusters', []))}

## Conclusion

The analysis of "{topic}" reveals a {analysis.get('overall_sentiment', 'neutral')} overall sentiment across the analyzed sources. The research identified {len(analysis.get('main_themes', []))} main themes and provided insights across {analysis.get('cluster_count', 0)} distinct topic clusters.

Key insights: {analysis.get('key_insights', 'Analysis completed successfully.')[:500]}

---

*This report was generated automatically using AI analysis of collected research sources.*
"""
    
    return report


async def generate_report_impl(
    analysis_data: Dict[str, Any],
    topic: str,
    report_format: str = "markdown",
    include_visualization: bool = True,
    report_style: str = "comprehensive"
) -> Dict[str, Any]:
    """
    Implementation of the generate_report method.
    
    Args:
        analysis_data: Analysis results from trend analyzer
        topic: Research topic
        report_format: Output format
        include_visualization: Whether to include visualization
        report_style: Report style
    
    Returns:
        Generated report data
    """
    generation_metadata = {
        'generation_started_at': datetime.utcnow().isoformat(),
        'topic': topic,
        'report_format': report_format,
        'report_style': report_style,
        'include_visualization': include_visualization,
        'input_analysis_clusters': len(analysis_data.get('clusters', [])),
        'input_total_documents': analysis_data.get('analysis', {}).get('total_documents_analyzed', 0)
    }
    
    try:
        # Generate main report content
        print("Generating report content with LLM...")
        if report_style == "executive":
            # For executive reports, use simplified structure
            report_content = generate_basic_report(analysis_data, topic)
        else:
            # Use LLM for comprehensive reports
            report_content = await generate_report_with_llm(analysis_data, topic, report_style)
        
        visualization_data = None
        if include_visualization:
            print("Generating visualization...")
            # Generate visualization prompt
            viz_prompt = await generate_visualization_prompt(analysis_data, topic)
            if viz_prompt:
                generation_metadata['visualization_prompt'] = viz_prompt
                # Generate DALL-E image
                visualization_data = await generate_dalle_visualization(viz_prompt)
                if visualization_data:
                    generation_metadata['visualization_generated'] = True
                else:
                    generation_metadata['visualization_generated'] = False
                    generation_metadata['visualization_error'] = "Failed to generate DALL-E image"
        
        generation_metadata.update({
            'generation_completed_at': datetime.utcnow().isoformat(),
            'report_length_chars': len(report_content),
            'report_length_words': len(report_content.split())
        })
        
        return {
            'report': report_content,
            'visualization': visualization_data,
            'metadata': generation_metadata
        }
    
    except Exception as e:
        print(f"Error generating report: {e}")
        generation_metadata['error'] = str(e)
        
        # Fallback report
        fallback_report = f"""# Research Report: {topic}

*Report generation encountered an error. This is a fallback summary.*

## Error Summary

An error occurred during report generation: {str(e)}

## Available Data

The analysis covered {analysis_data.get('analysis', {}).get('total_documents_analyzed', 0)} documents with an overall sentiment of {analysis_data.get('analysis', {}).get('overall_sentiment', 'neutral')}.

Please try regenerating the report or contact support.
"""
        
        return {
            'report': fallback_report,
            'visualization': None,
            'metadata': generation_metadata
        }


# A2A Protocol Endpoints

@app.post("/a2a/{sender}")
async def a2a_endpoint(
    sender: str,
    request: Request,
    _auth: str = Depends(validate_a2a_token)
):
    """
    Main A2A protocol endpoint for the Report Generator Agent.
    """
    try:
        # Manually parse the request body as A2ARequest
        body = await request.json()
        a2a_request = A2ARequest(**body)
        
        # Validate A2A request structure
        validate_a2a_request(a2a_request.model_dump())
        
        # Route to appropriate method
        if a2a_request.method == "generate_report":
            # Extract and validate parameters
            params = a2a_request.params
            analysis_data = params.get("analysis_data")
            topic = params.get("topic")
            
            if not analysis_data or not isinstance(analysis_data, dict):
                return create_error_response(
                    a2a_request.id,
                    -32602,  # Invalid params
                    "Missing or invalid required parameter: analysis_data (must be a dict)"
                )
            
            if not topic:
                return create_error_response(
                    a2a_request.id,
                    -32602,  # Invalid params
                    "Missing required parameter: topic"
                )
            
            # Execute report generation
            result = await generate_report_impl(
                analysis_data=analysis_data,
                topic=topic,
                report_format=params.get("report_format", "markdown"),
                include_visualization=params.get("include_visualization", True),
                report_style=params.get("report_style", "comprehensive")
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
        "agent": "report_generator", 
        "version": "1.0.0"
    }


if __name__ == "__main__":
    uvicorn.run(
        "report_generator:app",
        host="0.0.0.0",
        port=9083,
        reload=True
    )