"""
LangChain Tools for A2A Protocol Integration.
Bridges LangChain agents with A2A protocol for remote agent communication.
"""
import os
from typing import Any, Dict, Optional, Type
from langchain.tools import BaseTool
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from common.a2a import send_a2a_request

load_dotenv()

# Agent service URLs
DATA_COLLECTOR_URL = os.getenv("DATA_COLLECTOR_URL", "http://localhost:9081")
TREND_ANALYZER_URL = os.getenv("TREND_ANALYZER_URL", "http://localhost:9082")  
REPORT_GENERATOR_URL = os.getenv("REPORT_GENERATOR_URL", "http://localhost:9083")
A2A_TOKEN = os.getenv("A2A_TOKEN")


class A2AToolInput(BaseModel):
    """Base input schema for A2A tools."""
    pass


class DataCollectorInput(A2AToolInput):
    """Input schema for data collector tool."""
    topic: str = Field(description="Research topic to collect sources for")


class TrendAnalyzerInput(A2AToolInput):
    """Input schema for trend analyzer tool."""
    sources_json: str = Field(description="JSON string of sources to analyze (from data collector)")


class ReportGeneratorInput(A2AToolInput):
    """Input schema for report generator tool."""
    analysis_data_json: str = Field(description="JSON string of analysis data (from trend analyzer)")
    topic: Optional[str] = Field(default="Research Analysis", description="Research topic for the report")


class A2ATool(BaseTool):
    """
    Base A2A Tool for LangChain integration.
    Handles communication with remote A2A agents.
    """
    agent_url: str = Field(..., description="URL of the target A2A agent")
    method_name: str = Field(..., description="A2A method to call")
    sender_id: str = Field(default="langchain_orchestrator", description="Sender identifier")
    
    def __init__(self, **kwargs):
        # Ensure sender_id is set properly
        if 'sender_id' not in kwargs:
            kwargs['sender_id'] = "langchain_orchestrator"
        super().__init__(**kwargs)
    
    class Config:
        arbitrary_types_allowed = True
    
    def _run(self, *args, **kwargs: Any) -> str:
        """
        Sync implementation of the tool.
        LangChain calls this method with tool arguments.
        """
        # Handle both positional and keyword arguments
        if args and len(args) == 1:
            if isinstance(args[0], dict):
                kwargs.update(args[0])
            elif isinstance(args[0], str):
                # Check if it's a JSON string that needs parsing
                try:
                    import json
                    parsed = json.loads(args[0])
                    if isinstance(parsed, dict):
                        kwargs.update(parsed)
                    else:
                        kwargs['topic'] = args[0]
                except (json.JSONDecodeError, ValueError):
                    kwargs['topic'] = args[0]
        
        # Run the async method in sync context
        import asyncio
        try:
            # Check if there's a running event loop
            loop = asyncio.get_running_loop()
            # If we're in a running loop, we can't use run_until_complete
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future = executor.submit(asyncio.run, self._arun_internal(**kwargs))
                return future.result(timeout=120)
        except RuntimeError:
            # No event loop is running, create a new one
            return asyncio.run(self._arun_internal(**kwargs))
    
    async def _arun(self, *args, **kwargs: Any) -> str:
        """Async implementation of the tool."""
        # Handle both positional and keyword arguments
        if args and len(args) == 1:
            if isinstance(args[0], dict):
                kwargs.update(args[0])
            elif isinstance(args[0], str):
                try:
                    import json
                    parsed = json.loads(args[0])
                    if isinstance(parsed, dict):
                        kwargs.update(parsed)
                    else:
                        kwargs['topic'] = args[0]
                except (json.JSONDecodeError, ValueError):
                    kwargs['topic'] = args[0]
        
        return await self._arun_internal(**kwargs)
    
    async def _arun_internal(self, **kwargs: Any) -> str:
        """
        Internal async implementation that handles A2A communication.
        
        Args:
            **kwargs: Tool input parameters
        
        Returns:
            String representation of the A2A response payload
        """
        try:
            # Prepare parameters for A2A call
            params = self._prepare_params(kwargs)
            
            # Make A2A request
            response = await send_a2a_request(
                url=self.agent_url,
                method=self.method_name,
                params=params,
                sender=self.sender_id,
                token=A2A_TOKEN,
                timeout=120,  # Extended timeout for complex operations
                max_retries=2
            )
            
            # Extract payload from A2A response
            if "result" in response and response["result"]:
                payload = response["result"].get("payload", {})
                return self._format_response(payload)
            elif "error" in response and response["error"]:
                error_msg = response["error"].get("message", "Unknown A2A error")
                return f"A2A Error: {error_msg}"
            else:
                return "A2A Error: Invalid response format"
        
        except Exception as e:
            return f"A2A Communication Error: {str(e)}"
    
    def _prepare_params(self, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """
        Prepare parameters for A2A call.
        Override in subclasses for specific parameter handling.
        
        Args:
            kwargs: Tool input parameters
        
        Returns:
            A2A method parameters
        """
        return kwargs
    
    def _format_response(self, payload: Dict[str, Any]) -> str:
        """
        Format A2A response payload for LangChain agent consumption.
        Override in subclasses for specific response formatting.
        
        Args:
            payload: A2A response payload
        
        Returns:
            Formatted string response
        """
        import json
        return json.dumps(payload, indent=2)


class DataCollectorTool(A2ATool):
    """LangChain tool for collecting research sources via A2A protocol."""
    
    name: str = "collect_sources"
    description: str = """
    Collect research sources on a given topic using news APIs and RSS feeds.
    Input: topic (string) - the research topic to collect sources for.
    Returns JSON with collected sources and metadata.
    """
    args_schema: Type[BaseModel] = DataCollectorInput
    agent_url: str = DATA_COLLECTOR_URL
    method_name: str = "collect_sources"
    
    def _prepare_params(self, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """Prepare parameters for data collector A2A call."""
        params = {
            "topic": kwargs.get("topic", ""),
            "max_sources": 20,  # Use default values
            "date_range": 7,
            "source_types": ["news"]  # Use default
        }
        
        return params
    
    def _format_response(self, payload: Dict[str, Any]) -> str:
        """Format data collector response for LangChain."""
        sources = payload.get("sources", [])
        metadata = payload.get("metadata", {})
        
        # Create summary for LangChain agent
        summary = f"""
Data Collection Results:
- Sources collected: {len(sources)}
- Topic: {metadata.get('topic', 'Unknown')}
- Collection completed: {metadata.get('collection_completed_at', 'Unknown')}

Sources data (JSON format for next step):
{self._json_dump_compact(sources)}

Metadata:
{self._json_dump_compact(metadata)}
"""
        return summary.strip()
    
    def _json_dump_compact(self, data: Any) -> str:
        """Dump JSON in compact format."""
        import json
        return json.dumps(data, separators=(',', ':'))


class TrendAnalyzerTool(A2ATool):
    """LangChain tool for analyzing trends in collected sources via A2A protocol."""
    
    name: str = "analyze_trends"
    description: str = """
    Analyze trends and patterns in collected research sources.
    Input: sources_json (string) - JSON string of sources from collect_sources tool.
    Returns JSON with comprehensive trend analysis results.
    """
    args_schema: Type[BaseModel] = TrendAnalyzerInput
    agent_url: str = TREND_ANALYZER_URL
    method_name: str = "analyze_trends"
    
    def _prepare_params(self, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """Prepare parameters for trend analyzer A2A call."""
        import json
        
        # Parse sources from JSON string
        sources_json = kwargs.get("sources_json", "[]")
        try:
            sources = json.loads(sources_json) if isinstance(sources_json, str) else sources_json
        except json.JSONDecodeError:
            sources = []
        
        params = {
            "sources": sources,
            "num_clusters": 5,  # Use defaults
            "min_cluster_size": 2,
            "analysis_types": ["trends", "sentiment", "entities"]  # Use defaults
        }
        
        return params
    
    def _format_response(self, payload: Dict[str, Any]) -> str:
        """Format trend analyzer response for LangChain."""
        analysis = payload.get("analysis", {})
        clusters = payload.get("clusters", [])
        metadata = payload.get("metadata", {})
        
        # Create summary for LangChain agent
        summary = f"""
Trend Analysis Results:
- Overall sentiment: {analysis.get('overall_sentiment', 'neutral')}
- Main themes: {', '.join(analysis.get('main_themes', [])[:5])}
- Document clusters: {len(clusters)}
- Total documents analyzed: {analysis.get('total_documents_analyzed', 0)}

Key insights: {analysis.get('key_insights', 'No specific insights available')[:200]}

Analysis data (JSON format for report generation):
{self._json_dump_compact(payload)}

Analysis completed at: {metadata.get('analysis_completed_at', 'Unknown')}
"""
        return summary.strip()
    
    def _json_dump_compact(self, data: Any) -> str:
        """Dump JSON in compact format."""
        import json
        return json.dumps(data, separators=(',', ':'))


class ReportGeneratorTool(A2ATool):
    """LangChain tool for generating research reports via A2A protocol."""
    
    name: str = "generate_report"
    description: str = """
    Generate a comprehensive research report from trend analysis data.
    Input: analysis_data_json (string) - JSON string from analyze_trends tool, topic (string) - research topic.
    Returns the final research report in Markdown format.
    """
    args_schema: Type[BaseModel] = ReportGeneratorInput
    agent_url: str = REPORT_GENERATOR_URL
    method_name: str = "generate_report"
    
    def _prepare_params(self, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """Prepare parameters for report generator A2A call."""
        import json
        analysis_data_json = kwargs.get("analysis_data_json", "{}")
        # Handle if it's already a dict (not a JSON string)
        if isinstance(analysis_data_json, dict):
            analysis_data = analysis_data_json
        elif isinstance(analysis_data_json, str):
            try:
                analysis_data = json.loads(analysis_data_json)
            except Exception:
                analysis_data = {}
        else:
            analysis_data = {}

        # Extract topic - try multiple sources in order of preference
        topic = None
        # 1. Try from kwargs directly
        if "topic" in kwargs and kwargs["topic"]:
            topic = kwargs["topic"]
        # 2. Try from analysis_data if it was embedded there
        if not topic and isinstance(analysis_data, dict):
            # Check if topic is at the root level of analysis_data
            if "topic" in analysis_data:
                topic = analysis_data["topic"]
                # Remove it so it's not duplicated
                if isinstance(analysis_data_json, dict):
                    analysis_data = {k: v for k, v in analysis_data.items() if k != "topic"}
            # Check metadata
            elif "metadata" in analysis_data:
                metadata = analysis_data.get("metadata", {})
                if isinstance(metadata, dict) and "topic" in metadata:
                    topic = metadata["topic"]
        # 3. Fallback to a default
        if not topic:
            topic = "Research Analysis"

        params = {
            "analysis_data": analysis_data,
            "topic": topic,
            "report_format": "markdown",
            "include_visualization": True,
            "report_style": "comprehensive"
        }
        return params
    
    def _format_response(self, payload: Dict[str, Any]) -> str:
        """Format report generator response for LangChain."""
        report = payload.get("report", "")
        visualization = payload.get("visualization", {})
        metadata = payload.get("metadata", {})
        
        # Create response including the full report
        response = f"""
Report Generation Completed Successfully!

Report Details:
- Length: {metadata.get('report_length_words', 0)} words
- Style: {metadata.get('report_style', 'unknown')}
- Visualization included: {metadata.get('visualization_generated', False)}
- Generated at: {metadata.get('generation_completed_at', 'Unknown')}

FINAL RESEARCH REPORT:
{'-' * 50}
{report}
{'-' * 50}

Report generation metadata:
{self._json_dump_compact(metadata)}
"""
        
        return response.strip()
    
    def _json_dump_compact(self, data: Any) -> str:
        """Dump JSON in compact format."""
        import json
        return json.dumps(data, separators=(',', ':'))


# Factory functions for creating tools

def create_data_collector_tool() -> DataCollectorTool:
    """Create and configure data collector tool."""
    return DataCollectorTool()


def create_trend_analyzer_tool() -> TrendAnalyzerTool:
    """Create and configure trend analyzer tool."""
    return TrendAnalyzerTool()


def create_report_generator_tool() -> ReportGeneratorTool:
    """Create and configure report generator tool."""  
    return ReportGeneratorTool()


def create_all_a2a_tools() -> list[A2ATool]:
    """Create all A2A tools for the orchestrator."""
    return [
        create_data_collector_tool(),
        create_trend_analyzer_tool(),
        create_report_generator_tool()
    ]