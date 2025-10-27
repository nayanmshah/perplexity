"""Part 2 - Basic Tools implementation using LangGraph.

This implementation focuses on:
- Detect when calculations are needed
- Use calculator for mathematical operations
- Format calculation results clearly
"""

import json
from typing import Dict, List, Optional, TypedDict, Annotated

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage, BaseMessage
from langchain_core.runnables import RunnableLambda
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

from perplexia_ai.core.chat_interface import ChatInterface
from perplexia_ai.tools.calculator import Calculator


# Create LangChain tool from Calculator class
@tool
def calculator_tool(expression: str) -> str:
    """Calculate mathematical expressions safely.
    
    Args:
        expression: A string containing a mathematical expression
                   e.g. "5 + 3" or "10 * (2 + 3)"
    
    Returns:
        str: The result of the evaluation, or an error message if invalid
    """
    calculator = Calculator()
    result = calculator.evaluate_expression(expression)
    return str(result)


# Create DateTime tool using Python code execution
@tool
def datetime_tool(python_code: str) -> str:
    """Execute Python code to handle datetime and time-related queries.
    
    This tool allows the LLM to generate Python code to answer complex datetime questions.
    The datetime, time, and calendar modules are already imported and available.
    You can use datetime.now(), time.time(), calendar.month_name, etc. directly.
    
    Args:
        python_code: Python code string that handles the datetime query
                    e.g. "datetime.now().strftime('%Y-%m-%d')"
    
    Returns:
        str: The result of executing the Python code, or an error message if invalid
    """
    from datetime import datetime, timedelta
    import time
    import calendar
    
    try:
        # Create a simple execution environment
        exec_globals = {
            'datetime': datetime,
            'timedelta': timedelta,
            'time': time,
            'calendar': calendar,
            'print': print,
        }
        
        # Try to evaluate as an expression first
        try:
            result = eval(python_code, exec_globals)
            return str(result)
        except Exception as eval_error:
            # If eval fails, try exec with print capture
            import sys
            from io import StringIO
            
            # Capture stdout
            old_stdout = sys.stdout
            sys.stdout = captured_output = StringIO()
            
            try:
                # Execute the code
                exec(python_code, exec_globals)
                
                # Get the output
                output = captured_output.getvalue()
                
                if output.strip():
                    return output.strip()
                else:
                    # If no output, try to get the result of the last expression
                    lines = python_code.strip().split('\n')
                    if lines:
                        last_line = lines[-1].strip()
                        if last_line and not last_line.startswith(('import', 'from', 'def', 'class', 'if', 'for', 'while', 'try', 'except', 'with')):
                            try:
                                result = eval(last_line, exec_globals)
                                return str(result)
                            except:
                                pass
                    
                    return f"Code executed but no output. Eval error: {str(eval_error)}"
                
            finally:
                # Restore stdout
                sys.stdout = old_stdout
        
    except Exception as e:
        return f"Error executing datetime code: {str(e)}"


class GraphState(TypedDict):
    """State for the LangGraph workflow."""
    messages: Annotated[List[BaseMessage], add_messages]
    question: str
    final_response: str


class BasicToolsChat(ChatInterface):
    """Week 1 Part 2 implementation adding calculator functionality using LangGraph."""
    
    def __init__(self):
        """Initialize components for basic tools using LangGraph with bind_tools.
        
        Students should:
        - Initialize the chat model
        - Build a graph with classifier, response, and tool nodes
        - Add calculator and datetime tool nodes
        - Set up conditional edges for routing
        - Compile the graph
        """
        # Initialize the chat model
        self.llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
        
        # Initialize calculator tool (keeping for compatibility)
        self.calculator = Calculator()
        
        # Define tools list
        self.tools = [calculator_tool, datetime_tool]
        
        # Tool mapping for execution
        self.tool_map = {
            'calculator_tool': calculator_tool,
            'datetime_tool': datetime_tool
        }
        
        # Build the graph
        self.graph = self._build_graph()
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow using bind_tools approach."""
        workflow = StateGraph(GraphState)
        
        # Add the main processing node
        workflow.add_node("process_with_tools", self._process_with_tools_node)
        
        # Set entry point
        workflow.set_entry_point("process_with_tools")
        
        # Add edge to end
        workflow.add_edge("process_with_tools", END)
        
        return workflow.compile()
    
    def _process_with_tools_node(self, state: GraphState) -> GraphState:
        """Process the question using bind_tools approach within the graph node."""
        question = state["question"]
        
        # Create prompt template for tool detection and response
        prompt = ChatPromptTemplate.from_template(
            """You are a helpful assistant that can perform calculations, handle datetime queries, and answer general questions.

            Available tools:
            - calculator_tool: For mathematical calculations (any math expression like "5 + 3", "10 * 2", etc.)
            - datetime_tool: For datetime and time-related queries. You should write Python code using datetime, time, or calendar modules.

            Guidelines:
            - If the user asks a mathematical question or needs a calculation, use the calculator_tool
            - If the user asks about dates, times, timezones, or time calculations, use the datetime_tool with appropriate Python code
            - For general questions, provide direct answers
            - Be clear and helpful in your responses
            - When using the calculator, extract the mathematical expression from the user's question
            - When using datetime_tool, write Python code that answers the specific datetime question

            Examples of datetime_tool usage:
            - "What's today's date?" → datetime_tool("datetime.now().strftime('%Y-%m-%d')")
            - "What time is it?" → datetime_tool("datetime.now().strftime('%H:%M:%S')")
            - "What day of the week is it?" → datetime_tool("datetime.now().strftime('%A')")
            - "How many days until Christmas?" → datetime_tool("(datetime(2024, 12, 25) - datetime.now()).days")
            
            IMPORTANT: The datetime, time, and calendar modules are already imported and available. 
            Do NOT use 'from datetime import datetime' or 'import datetime' - just use 'datetime.now()' directly.

            User question: {question}"""
        )
        
        # Create the bind_tools chain
        bind_tools_chain = prompt | self.llm.bind_tools(self.tools)
        
        try:
            # Step 1: Get model's initial response (may include tool calls)
            response = bind_tools_chain.invoke({"question": question})
            
            # Step 2: Execute tools if needed and get final response
            final_response = self._execute_tools(response)
            
            state["final_response"] = final_response
            return state
            
        except Exception as e:
            state["final_response"] = f"I encountered an error while processing your question: {str(e)}\n\nPlease try rephrasing your question or ask something else."
            return state
    
    def _execute_tools(self, response: AIMessage) -> str:
        """Execute tools based on LLM response and return final answer.
        
        This follows the bind_tools approach from the notebook:
        1. Check if the response contains tool calls
        2. Execute the tools manually
        3. Feed tool outputs back to the model for final response
        """
        tool_calls = response.additional_kwargs.get("tool_calls", [])
        
        if tool_calls:
            # Execute tools and collect results
            tool_messages = []
            
            for call in tool_calls:
                function_call = call['function']
                tool_name = function_call["name"]
                tool_args = json.loads(function_call["arguments"])
                tool_id = call["id"]
                
                # Execute the tool
                if tool_name in self.tool_map:
                    tool = self.tool_map[tool_name]
                    output = tool.invoke(tool_args)
                else:
                    output = "Tool not found."
                
                # Create ToolMessage for the result
                tool_msg = ToolMessage(tool_call_id=tool_id, content=str(output))
                tool_messages.append(tool_msg)
            
            # Feed tool outputs back to the model for final response
            if tool_messages:
                # Create a follow-up message with tool results
                followup_response = self.llm.invoke([
                    response,
                    *tool_messages
                ])
                return followup_response.content
            else:
                return response.content
        else:
            # No tool calls, return direct response
            return response.content
    
    def process_message(self, message: str, chat_history: Optional[List[Dict[str, str]]] = None) -> str:
        """Process a message with calculator support using LangGraph with bind_tools.
        
        Students should:
        - Initialize state with the question
        - Invoke the graph
        - Extract and return the response
        
        Args:
            message: The user's input message
            chat_history: Not used in Part 2
            
        Returns:
            str: The assistant's response
        """
        try:
            # Initialize state with the question
            initial_state = {
                "messages": [HumanMessage(content=message)],
                "question": message,
                "final_response": ""
            }
            
            # Invoke the graph
            final_state = self.graph.invoke(initial_state)
            
            # Extract and return the response
            return final_state["final_response"]
            
        except Exception as e:
            return f"I encountered an error while processing your question: {str(e)}\n\nPlease try rephrasing your question or ask something else."

