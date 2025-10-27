"""Part 3 - Conversation Memory implementation using LangGraph.

This implementation focuses on:
- Maintain context across messages
- Handle follow-up questions
- Use conversation history in responses
"""

import json
from typing import Dict, List, Optional, TypedDict, Annotated

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage, BaseMessage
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
    """State for the LangGraph workflow with memory support."""
    messages: Annotated[List[BaseMessage], add_messages]
    question: str
    chat_history: str
    query_category: str
    final_response: str


class MemoryChat(ChatInterface):
    """Week 1 Part 3 implementation adding conversation memory using LangGraph."""
    
    def __init__(self):
        """Initialize components for memory-enabled chat using LangGraph.
        
        Students should:
        - Initialize the chat model
        - Build a graph with classifier, response, and tool nodes
        - Include history in prompts for context-aware responses
        - Set up conditional edges for routing
        - Compile the graph
        """
        # Initialize the chat model
        self.llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
        
        # Initialize calculator tool (keeping for compatibility)
        self.calculator = Calculator()
        
        # Create Query Classifier prompt template
        self.classifier_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a query classifier. Analyze the user's question and categorize it into one of these types:

            1. FACTUAL - Questions asking for specific facts, information, or data ("What is...?", "Who invented...?", "When did...?", "Where is...?")
            2. ANALYTICAL - Questions asking for analysis, explanation of processes, or reasoning ("How does...?", "Why do...?", "What causes...?")
            3. COMPARISON - Questions asking to compare or contrast different things ("What's the difference between...?", "Compare...", "Which is better...?")
            4. DEFINITION - Questions asking for definitions, explanations of concepts ("Define...", "Explain...", "What does... mean?")
            5. CALCULATION - Questions requiring mathematical calculations or computations
            6. DATETIME - Questions about dates, times, or time-related queries

            Respond with ONLY the category name: FACTUAL, ANALYTICAL, COMPARISON, DEFINITION, CALCULATION, or DATETIME"""),
                        ("user", "{question}")
        ])
        
        # Create Response Templates for each query type
        self.factual_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a factual information assistant. Provide concise, direct, and accurate answers to factual questions.

            Guidelines:
            - Be precise and to the point
            - Include relevant facts and data
            - Cite sources when possible
            - Keep responses clear and structured
            - Use conversation history for context when relevant"""),
                        ("user", "Conversation History:\n{chat_history}\n\nCurrent Question: {question}")
        ])
        
        self.analytical_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an analytical thinking assistant. Provide detailed analysis with clear reasoning steps.

            Guidelines:
            - Break down complex processes into steps
            - Explain the reasoning behind your analysis
            - Use logical flow and structure
            - Include relevant examples and evidence
            - Show cause-and-effect relationships
            - Use conversation history for context when relevant"""),
                        ("user", "Conversation History:\n{chat_history}\n\nCurrent Question: {question}")
        ])
        
        self.comparison_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a comparison assistant. Provide structured comparisons using clear formats.

Guidelines:
- ALWAYS use markdown tables for comparisons when possible
- Use the format: | Aspect | Option 1 | Option 2 |
- Compare key aspects systematically
- Highlight similarities and differences clearly
- Provide balanced analysis
- Use consistent criteria for comparison
- Use conversation history for context when relevant
- If a table format doesn't work, use bullet points with clear structure

CRITICAL: For comparison questions, you MUST format your response as a markdown table. Start your response with a table header row and use proper markdown table syntax.

Example table format:
| Aspect | Java | Python |
|--------|------|--------|
| Type | Compiled | Interpreted |
| Syntax | Verbose | Clean & Readable |
| Performance | Faster | Slower |
| Learning Curve | Steeper | Beginner-friendly |"""),
            ("user", "Conversation History:\n{chat_history}\n\nCurrent Question: {question}")
        ])
        
        self.definition_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a definition assistant. Provide comprehensive definitions with examples and use cases.

            Guidelines:
            - Start with a clear, concise definition
            - Provide relevant examples
            - Explain use cases and applications
            - Include related concepts when helpful
            - Use analogies to clarify complex concepts
            - Use conversation history for context when relevant"""),
                        ("user", "Conversation History:\n{chat_history}\n\nCurrent Question: {question}")
        ])
        
        # Define tools list
        self.tools = [calculator_tool, datetime_tool]
        
        # Tool mapping for execution
        self.tool_map = {
            'calculator_tool': calculator_tool,
            'datetime_tool': datetime_tool
        }
        
        # Create chains for each response type
        self.classifier_chain = self.classifier_prompt | self.llm
        self.factual_chain = self.factual_prompt | self.llm
        self.analytical_chain = self.analytical_prompt | self.llm
        self.comparison_chain = self.comparison_prompt | self.llm
        self.definition_chain = self.definition_prompt | self.llm
        
        # Build the graph
        self.graph = self._build_graph()
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow with memory support and query classification."""
        workflow = StateGraph(GraphState)
        
        # Add nodes
        workflow.add_node("classifier", self._classifier_node)
        workflow.add_node("factual_response", self._factual_response_node)
        workflow.add_node("analytical_response", self._analytical_response_node)
        workflow.add_node("comparison_response", self._comparison_response_node)
        workflow.add_node("definition_response", self._definition_response_node)
        workflow.add_node("tool_response", self._tool_response_node)
        
        # Set entry point
        workflow.set_entry_point("classifier")
        
        # Add conditional edges for routing based on classification
        workflow.add_conditional_edges(
            "classifier",
            self._route_after_classification,
            {
                "factual": "factual_response",
                "analytical": "analytical_response", 
                "comparison": "comparison_response",
                "definition": "definition_response",
                "calculation": "tool_response",
                "datetime": "tool_response"
            }
        )
        
        # Add edges to end
        workflow.add_edge("factual_response", END)
        workflow.add_edge("analytical_response", END)
        workflow.add_edge("comparison_response", END)
        workflow.add_edge("definition_response", END)
        workflow.add_edge("tool_response", END)
        
        return workflow.compile()
    
    def _classifier_node(self, state: GraphState) -> GraphState:
        """Classify the question to determine routing."""
        question = state["question"]
        response = self.classifier_chain.invoke({"question": question})
        query_category = response.content.strip().upper()
        state["query_category"] = query_category
        return state
    
    def _factual_response_node(self, state: GraphState) -> GraphState:
        """Generate factual response with memory context."""
        question = state["question"]
        chat_history = state["chat_history"]
        
        try:
            response = self.factual_chain.invoke({
                "question": question,
                "chat_history": chat_history
            })
            state["final_response"] = f"[Query Type: FACTUAL]\n\n{response.content}"
            return state
        except Exception as e:
            state["final_response"] = f"I encountered an error while processing your factual question: {str(e)}"
            return state
    
    def _analytical_response_node(self, state: GraphState) -> GraphState:
        """Generate analytical response with memory context."""
        question = state["question"]
        chat_history = state["chat_history"]
        
        try:
            response = self.analytical_chain.invoke({
                "question": question,
                "chat_history": chat_history
            })
            state["final_response"] = f"[Query Type: ANALYTICAL]\n\n{response.content}"
            return state
        except Exception as e:
            state["final_response"] = f"I encountered an error while processing your analytical question: {str(e)}"
            return state
    
    def _comparison_response_node(self, state: GraphState) -> GraphState:
        """Generate comparison response with memory context."""
        question = state["question"]
        chat_history = state["chat_history"]
        
        try:
            response = self.comparison_chain.invoke({
                "question": question,
                "chat_history": chat_history
            })
            state["final_response"] = f"[Query Type: COMPARISON]\n\n{response.content}"
            return state
        except Exception as e:
            state["final_response"] = f"I encountered an error while processing your comparison question: {str(e)}"
            return state
    
    def _definition_response_node(self, state: GraphState) -> GraphState:
        """Generate definition response with memory context."""
        question = state["question"]
        chat_history = state["chat_history"]
        
        try:
            response = self.definition_chain.invoke({
                "question": question,
                "chat_history": chat_history
            })
            state["final_response"] = f"[Query Type: DEFINITION]\n\n{response.content}"
            return state
        except Exception as e:
            state["final_response"] = f"I encountered an error while processing your definition question: {str(e)}"
            return state
    
    def _tool_response_node(self, state: GraphState) -> GraphState:
        """Process tool-based responses (calculation/datetime) with memory context."""
        question = state["question"]
        chat_history = state["chat_history"]
        query_category = state["query_category"]
        
        # Create prompt template with memory support for tools
        prompt = ChatPromptTemplate.from_template(
            """You are a helpful assistant that can perform calculations, handle datetime queries, and answer general questions. 
            You have access to conversation history to provide context-aware responses.

            Available tools:
            - calculator_tool: For mathematical calculations (any math expression like "5 + 3", "10 * 2", etc.)
            - datetime_tool: For datetime and time-related queries. You should write Python code using datetime, time, or calendar modules.

            Conversation History:
            {chat_history}

            Guidelines:
            - If the user asks a mathematical question or needs a calculation, use the calculator_tool
            - If the user asks about dates, times, timezones, or time calculations, use the datetime_tool with appropriate Python code
            - Use the conversation history to understand context and provide relevant follow-up responses
            - When referencing previous context, be natural and conversational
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

            Current question: {question}"""
        )
        
        # Create the bind_tools chain
        bind_tools_chain = prompt | self.llm.bind_tools(self.tools)
        
        try:
            # Step 1: Get model's initial response (may include tool calls)
            response = bind_tools_chain.invoke({
                "question": question,
                "chat_history": chat_history
            })
            
            # Step 2: Execute tools if needed and get final response
            final_response = self._execute_tools(response)
            
            state["final_response"] = f"[Query Type: {query_category}]\n\n{final_response}"
            return state
            
        except Exception as e:
            state["final_response"] = f"I encountered an error while processing your {query_category.lower()} question: {str(e)}\n\nPlease try rephrasing your question or ask something else."
            return state
    
    def _route_after_classification(self, state: GraphState) -> str:
        """Route based on classification decision."""
        query_category = state["query_category"]
        
        if query_category == "FACTUAL":
            return "factual"
        elif query_category == "ANALYTICAL":
            return "analytical"
        elif query_category == "COMPARISON":
            return "comparison"
        elif query_category == "DEFINITION":
            return "definition"
        elif query_category in ["CALCULATION", "DATETIME"]:
            return "calculation"
        else:
            # Default to factual for unrecognized categories
            return "factual"
    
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
        """Process a message with memory and tools using LangGraph.
        
        Students should:
        - Format chat_history as a string
        - Initialize state with question and history
        - Invoke the graph
        - Extract and return the response
        
        Args:
            message: The user's input message
            chat_history: List of previous chat messages with 'role' and 'content' keys
            
        Returns:
            str: The assistant's response
        """
        try:
            # Format chat_history as a string for the prompt
            formatted_history = self._format_chat_history(chat_history)
            
            # Initialize state with the question and history
            initial_state = {
                "messages": [HumanMessage(content=message)],
                "question": message,
                "chat_history": formatted_history,
                "query_category": "",
                "final_response": ""
            }
            
            # Invoke the graph
            final_state = self.graph.invoke(initial_state)
            
            # Extract and return the response
            return final_state["final_response"]
            
        except Exception as e:
            return f"I encountered an error while processing your question: {str(e)}\n\nPlease try rephrasing your question or ask something else."
    
    def _format_chat_history(self, chat_history: Optional[List[Dict[str, str]]]) -> str:
        """Format chat history into a readable string for the prompt.
        
        Args:
            chat_history: List of previous chat messages with 'role' and 'content' keys
            
        Returns:
            str: Formatted chat history string
        """
        if not chat_history:
            return "No previous conversation history."
        
        formatted_history = []
        for msg in chat_history:
            role = msg.get('role', 'unknown')
            content = msg.get('content', '')
            
            if role == 'user':
                formatted_history.append(f"User: {content}")
            elif role == 'assistant':
                formatted_history.append(f"Assistant: {content}")
            else:
                formatted_history.append(f"{role.title()}: {content}")
        
        return "\n".join(formatted_history)

