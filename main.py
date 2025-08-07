from dotenv import load_dotenv
from openai import OpenAI
import json
import os
import asyncio
from contextlib import asynccontextmanager
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
from uipath.tracing import traced
from dataclasses import dataclass


load_dotenv(override=True)

@dataclass
class AgentInput:
    query: str

class ReactAgent:

    def __init__(self):
        self.openai = OpenAI()
        self.mcp_session = None
        self.mcp_tools = []
        self.openai_tools = []

    @asynccontextmanager
    async def connect_mcp_server(self, url, headers=None, timeout=60):
        """Connect to a remote MCP server and load tools."""
        async with streamablehttp_client(
            url=url,
            headers=headers or {},
            timeout=timeout,
        ) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                self.mcp_session = session
                await self._load_mcp_tools()
                try:
                    yield self
                finally:
                    self.mcp_session = None
                    self.mcp_tools = []
                    self.openai_tools = []
    
    @traced(name="load_mcp_tools")
    async def _load_mcp_tools(self):
        """Load tools from the MCP session and convert them to OpenAI format."""
        if not self.mcp_session:
            return
        
        # Get available tools from MCP server
        tools_response = await self.mcp_session.list_tools()
        self.mcp_tools = tools_response.tools
        
        # Convert MCP tools to OpenAI tools format
        self.openai_tools = []
        for tool in self.mcp_tools:
            # Debug: Print the tool schema
            print(f"MCP Tool: {tool.name}")
            print(f"Input Schema: {tool.inputSchema}")
            
            # Ensure we have a valid parameters schema for OpenAI
            parameters = tool.inputSchema
            if parameters is None:
                # If no schema provided, use empty object schema
                parameters = {
                    "type": "object",
                    "properties": {},
                    "required": []
                }
            elif not isinstance(parameters, dict):
                # If schema is not a dict, wrap it in a basic object schema
                parameters = {
                    "type": "object",
                    "properties": {},
                    "required": []
                }
            else:
                # Ensure the schema has the required fields for OpenAI
                if "type" not in parameters:
                    parameters["type"] = "object"
                
                # OpenAI requires "properties" field when type is "object"
                if parameters.get("type") == "object" and "properties" not in parameters:
                    parameters["properties"] = {}
                
                # Add required field if missing (can be empty)
                if "required" not in parameters and parameters.get("type") == "object":
                    parameters["required"] = []
            
            openai_tool = {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description or "No description provided",
                    "parameters": parameters
                }
            }
            self.openai_tools.append(openai_tool)
            print(f"Converted OpenAI Tool: {json.dumps(openai_tool, indent=2)}")
            print("---")
    
    @traced(name="call_tool")
    async def handle_tool_call(self, tool_calls):
        """Handle tool calls using MCP session."""
        results = []
        for tool_call in tool_calls:
            tool_name = tool_call.function.name
            arguments = json.loads(tool_call.function.arguments)
            print(f"Tool called: {tool_name}", flush=True)
            
            if self.mcp_session:
                # Use MCP session to call the tool
                try:
                    result = await self.mcp_session.call_tool(tool_name, arguments)
                    content = json.dumps([content.text for content in result.content])
                except Exception as e:
                    content = f"Error calling tool {tool_name}: {str(e)}"
            else:
                # Fallback to local tools (original behavior)
                tool = globals().get(tool_name)
                result = tool(**arguments) if tool else {}
                content = json.dumps(result)
            
            results.append({
                "role": "tool",
                "content": content,
                "tool_call_id": tool_call.id
            })
        return results
    
    def system_prompt(self):
        system_prompt = f"You are a helpful assistant that can answer questions and help with tasks."
        return system_prompt
    
    @traced(name="LLM Call")
    async def chat(self, message, history):
        """Async chat method that handles MCP tool calls."""
        messages = [{"role": "system", "content": self.system_prompt()}] + history + [{"role": "user", "content": message}]
        done = False
        while not done:
            # Use MCP tools if available, otherwise empty tools list
            tools = self.openai_tools if self.mcp_tools else []
            response = self.openai.chat.completions.create(
                model="gpt-4o-mini", 
                messages=messages, 
                tools=tools
            )
            
            if response.choices[0].finish_reason == "tool_calls":
                message = response.choices[0].message
                tool_calls = message.tool_calls
                print("----tool_calls----")
                print(tool_calls)
                results = await self.handle_tool_call(tool_calls)
                messages.append(message)
                messages.extend(results)
            else:
                done = True
        return response.choices[0].message.content

    # def chat_sync(self, message, history):
    #     """Synchronous wrapper for chat method."""
    #     return asyncio.run(self.chat(message, history))
    

async def main(input: AgentInput):
    agent = ReactAgent()
    
    # # Example 1: Using without MCP server (original functionality)
    # print("=== Without MCP Server ===")
    # result = await agent.chat("What is the capital of France?", [])
    # print(result)
    
    # Example 2: Using with MCP server (if environment variables are set)
    mcp_url = os.getenv("UIPATH_MCP_SERVER_URL")
    access_token = os.getenv("UIPATH_ACCESS_TOKEN")
    
    if mcp_url and access_token:
        print("\n=== With MCP Server ===")
        headers = {"Authorization": f"Bearer {access_token}"}
        
        async with agent.connect_mcp_server(url=mcp_url, headers=headers, timeout=60) as connected_agent:
            print(f"Connected to MCP server. Available tools: {len(connected_agent.mcp_tools)}")
            for tool in connected_agent.mcp_tools:
                print(f"  - {tool.name}: {tool.description}")
            
            # Now use the agent with MCP tools
            result = await connected_agent.chat(input.query, [])
            print(result)
    else:
        print("\n=== MCP Server Configuration ===")
        print("To use MCP server, set these environment variables:")
        print("  UIPATH_MCP_SERVER_URL=<your-mcp-server-url>")
        print("  UIPATH_ACCESS_TOKEN=<your-access-token>")

    
