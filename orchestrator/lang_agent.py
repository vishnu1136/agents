"""
LangChain Research Orchestrator - The "Brain" of the AI Research Agent System.
Uses LangChain and OpenAI to coordinate the research workflow via A2A protocol.
"""
import asyncio
import os
from datetime import datetime
from typing import Dict, Any, Optional
import traceback

from langchain.agents import create_react_agent, AgentExecutor
from langchain.agents.react.base import ReActDocstoreAgent
from langchain.memory import ConversationBufferWindowMemory
from langchain.schema import AgentAction, AgentFinish
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

from common.langchain_tools import create_all_a2a_tools
from common.database import (
    get_or_create_task, update_task_status, save_agent_call,
    save_documents, save_report, get_research_task
)

load_dotenv()


class ResearchOrchestrator:
    """
    LangChain-powered research orchestrator that coordinates A2A agent calls.
    """
    
    def __init__(self, model_name: str = "gpt-4o-mini", temperature: float = 0.1):
        """
        Initialize the research orchestrator.
        
        Args:
            model_name: OpenAI model to use
            temperature: Model temperature for reproducibility
        """
        self.model_name = model_name
        self.temperature = temperature
        
        # Initialize OpenAI LLM
        self.llm = ChatOpenAI(
            model=model_name,
            temperature=temperature,
            openai_api_key=os.getenv("OPENAI_API_KEY")
        )
        
        # Initialize A2A tools
        self.a2a_tools = create_all_a2a_tools()
        
        # Initialize memory for conversation context
        self.memory = ConversationBufferWindowMemory(
            memory_key="chat_history",
            k=10,  # Remember last 10 interactions
            return_messages=True
        )
        
        # System prompt that enforces the research workflow
        self.system_prompt = """
You are an AI Research Orchestrator responsible for conducting comprehensive research using specialized agents.

YOUR MANDATORY WORKFLOW:
1. COLLECT sources using collect_sources tool
2. ANALYZE trends using analyze_trends tool (with sources from step 1)  
3. GENERATE report using generate_report tool (with analysis from step 2)

CRITICAL RULES:
- ALWAYS follow the exact order: collect_sources → analyze_trends → generate_report
- NEVER skip any step
- Pass data between steps correctly (sources → analysis → report)
- Use the JSON output from each step as input for the next step
- Provide the topic parameter to both collect_sources and generate_report tools
- Wait for each tool to complete before proceeding to the next step

TOOL USAGE GUIDELINES:
- collect_sources: Provide topic, optionally max_sources, source_types, date_range
- analyze_trends: Provide sources_json from collect_sources output
- generate_report: Provide analysis_data_json from analyze_trends output AND topic

When you complete all three steps successfully, summarize the research process and indicate that the final report has been generated.

If any tool fails, report the error and attempt to continue with available data if possible.
"""
        
        # Create a simple ReAct prompt template
        from langchain.prompts import PromptTemplate
        
        react_prompt_template = """You are an AI Research Orchestrator responsible for conducting comprehensive research using specialized agents.

YOUR MANDATORY WORKFLOW:
1. COLLECT sources using collect_sources tool
2. ANALYZE trends using analyze_trends tool (with sources from step 1)  
3. GENERATE report using generate_report tool (with analysis from step 2)

CRITICAL DATA PASSING RULES:
- After collect_sources returns, look for \"Sources data (JSON format for next step):\" in the observation
- COPY the actual JSON array that appears after that line
- Pass that COMPLETE JSON array (starting with [ and ending with ]) as sources_json to analyze_trends
- After analyze_trends returns, look for \"Analysis data (JSON format for report generation):\" in the observation
- COPY that complete JSON object and pass it as analysis_data_json to generate_report
- NEVER use placeholder text like \"[JSON from previous step]\" - always use the ACTUAL data

You have access to the following tools:
{tools}

Tool names: {tool_names}

Use the following format:

Question: {input}
Thought: I should start by collecting sources on this topic
Action: collect_sources
Action Input: {{\"topic\": \"the research topic\"}}
Observation: [observation with sources data will appear here]
Thought: I can see the sources JSON array in the observation. I need to copy the ENTIRE array starting with [ and pass it to analyze_trends
Action: analyze_trends  
Action Input: {{\"sources_json\": "<COPY THE ACTUAL JSON ARRAY FROM THE OBSERVATION HERE>"}}
Observation: [observation with analysis data will appear here]
Thought: I can see the analysis JSON in the observation. I need to copy it and pass it along with the topic to generate_report
Action: generate_report
Action Input: {{\"analysis_data_json\": "<COPY THE ACTUAL JSON OBJECT FROM THE OBSERVATION HERE>", \"topic\": \"the original research topic\"}}
Observation: [observation with final report will appear here]
Thought: I have completed all three steps successfully
Final Answer: Research completed! The final report has been generated.

{agent_scratchpad}"""

        prompt = PromptTemplate.from_template(react_prompt_template)
        
        # Create the ReAct agent
        self.agent_runnable = create_react_agent(
            llm=self.llm,
            tools=self.a2a_tools,
            prompt=prompt
        )
        
        # Create agent executor without memory to avoid the output key conflict
        self.agent = AgentExecutor(
            agent=self.agent_runnable,
            tools=self.a2a_tools,
            verbose=True,
            max_iterations=10,
            handle_parsing_errors=True,
            return_intermediate_steps=True
        )
    
    async def run_pipeline_with_langchain(self, topic: str, task_id: str) -> Dict[str, Any]:
        """
        Execute the research pipeline using LangChain agent coordination.
        
        Args:
            topic: Research topic
            task_id: Database task ID for tracking
        
        Returns:
            Pipeline execution results
        """
        pipeline_start_time = datetime.utcnow()
        
        try:
            # Update task status
            await update_task_status(task_id, "processing")
            
            # Prepare instruction for LangChain agent
            instruction = f"""
            Conduct comprehensive research on the topic: "{topic}"

            Follow the mandatory workflow:
            1. Collect sources on this topic
            2. Analyze the collected sources for trends and insights  
            3. Generate a comprehensive research report

            Topic: {topic}
            """
            
            # Execute LangChain agent
            print(f"Starting LangChain orchestration for topic: {topic}")
            result = await asyncio.get_event_loop().run_in_executor(
                None, 
                lambda: self.agent.invoke({"input": instruction})
            )
            
            # Parse agent result and extract final report
            agent_output = result.get("output", str(result)) if isinstance(result, dict) else str(result)
            pipeline_result = self._parse_agent_result(agent_output, topic, task_id)
            
            # Save final report if generated
            if pipeline_result.get("success") and pipeline_result.get("final_report"):
                await save_report(
                    task_id=task_id,
                    content=pipeline_result["final_report"],
                    metadata=pipeline_result.get("metadata", {})
                )
            
            # Update task status
            final_status = "completed" if pipeline_result.get("success") else "failed"
            await update_task_status(task_id, final_status)
            
            # Add execution metadata
            pipeline_result["execution_metadata"] = {
                "started_at": pipeline_start_time.isoformat(),
                "completed_at": datetime.utcnow().isoformat(),
                "orchestrator_model": self.model_name,
                "task_id": task_id
            }
            
            return pipeline_result
        
        except Exception as e:
            print(f"Error in LangChain orchestration: {e}")
            traceback.print_exc()
            
            # Update task status to failed
            await update_task_status(task_id, "failed")
            
            return {
                "success": False,
                "error": str(e),
                "traceback": traceback.format_exc(),
                "topic": topic,
                "task_id": task_id,
                "execution_metadata": {
                    "started_at": pipeline_start_time.isoformat(),
                    "failed_at": datetime.utcnow().isoformat(),
                    "orchestrator_model": self.model_name
                }
            }
    
    def _parse_agent_result(self, agent_result: str, topic: str, task_id: str) -> Dict[str, Any]:
        """
        Parse LangChain agent result to extract key information.
        
        Args:
            agent_result: Raw agent result string
            topic: Research topic
            task_id: Task ID
        
        Returns:
            Parsed result dictionary
        """
        try:
            # Look for the final report in the agent result
            final_report = None
            
            # The report should be between the final "FINAL RESEARCH REPORT:" markers
            if "FINAL RESEARCH REPORT:" in agent_result:
                # Extract the report content
                report_start = agent_result.find("FINAL RESEARCH REPORT:")
                if report_start != -1:
                    # Look for the section after the start marker
                    report_content_start = agent_result.find("-" * 50, report_start)
                    if report_content_start != -1:
                        report_content_end = agent_result.find("-" * 50, report_content_start + 50)
                        if report_content_end != -1:
                            final_report = agent_result[report_content_start + 50:report_content_end].strip()
                        else:
                            # Fallback: take everything after the first dashes
                            final_report = agent_result[report_content_start + 50:].strip()
            
            # Determine if the pipeline was successful
            success_indicators = [
                "Report Generation Completed Successfully",
                "FINAL RESEARCH REPORT:",
                "research process and indicate that the final report has been generated"
            ]
            
            success = any(indicator in agent_result for indicator in success_indicators)
            
            # Extract workflow steps completion
            steps_completed = {
                "collect_sources": "collect_sources" in agent_result.lower() and "sources collected" in agent_result.lower(),
                "analyze_trends": "analyze_trends" in agent_result.lower() and "trend analysis" in agent_result.lower(),
                "generate_report": "generate_report" in agent_result.lower() and final_report is not None
            }
            
            return {
                "success": success,
                "final_report": final_report,
                "agent_output": agent_result,
                "steps_completed": steps_completed,
                "topic": topic,
                "task_id": task_id,
                "metadata": {
                    "workflow_completion": all(steps_completed.values()),
                    "total_steps_completed": sum(steps_completed.values()),
                    "agent_output_length": len(agent_result)
                }
            }
        
        except Exception as e:
            print(f"Error parsing agent result: {e}")
            return {
                "success": False,
                "error": f"Failed to parse agent result: {str(e)}",
                "agent_output": agent_result,
                "topic": topic,
                "task_id": task_id,
                "metadata": {}
            }
    
    async def run_research_pipeline_async(self, topic: str) -> Dict[str, Any]:
        """
        Async wrapper for running the complete research pipeline.
        Creates a task record and orchestrates the research process.
        
        Args:
            topic: Research topic
        
        Returns:
            Pipeline execution results with task information
        """
        try:
            # Create research task
            task = await get_or_create_task(topic)
            task_id = task.id
            
            print(f"Created research task {task_id} for topic: {topic}")
            
            # Run the LangChain orchestrated pipeline
            result = await self.run_pipeline_with_langchain(topic, task_id)
            
            # Add task information to result
            result["task_id"] = task_id
            result["topic"] = topic
            
            return result
        
        except Exception as e:
            print(f"Error in async research pipeline: {e}")
            return {
                "success": False,
                "error": str(e),
                "topic": topic,
                "traceback": traceback.format_exc()
            }
    
    async def get_task_status(self, task_id: str) -> Optional[Dict[str, Any]]:
        """
        Get the status and results of a research task.
        
        Args:
            task_id: Task identifier
        
        Returns:
            Task status and results
        """
        try:
            task = await get_research_task(task_id)
            if not task:
                return None
            
            return {
                "task_id": task.id,
                "topic": task.topic,
                "status": task.status,
                "created_at": task.created_at.isoformat(),
                "updated_at": task.updated_at.isoformat(),
                "document_count": len(task.documents),
                "agent_call_count": len(task.agent_calls),
                "report_count": len(task.reports),
                "reports": [
                    {
                        "id": report.id,
                        "content": report.content,
                        "format": report.format,
                        "generated_at": report.generated_at.isoformat(),
                        "metadata": report.metadata_json
                    }
                    for report in task.reports
                ] if task.reports else []
            }
        
        except Exception as e:
            print(f"Error getting task status: {e}")
            return {
                "error": str(e),
                "task_id": task_id
            }