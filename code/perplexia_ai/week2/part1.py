"""
Part 1 - Web Search implementation using LangGraph with Tracing.

This implementation focuses on:
- Setting up web search using Tavily
- Processing search results
- Formatting responses with citations
- Adding Opik Tracing for observability
"""

from typing import Dict, List, Optional, TypedDict, Annotated

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_community.tools.tavily_search import TavilySearchResults

from perplexia_ai.core.chat_interface import ChatInterface


class GraphState(TypedDict):
    """State for the web search LangGraph workflow."""
    messages: Annotated[List[BaseMessage], add_messages]
    question: str
    search_query: str
    search_results: List[Dict]
    formatted_response: str


class WebSearchChat(ChatInterface):
    """Week 2 Part 1 implementation for web search using LangGraph + Tracing."""
    
    def __init__(self):
        """Initialize the web search chat system."""
        self.llm = None
        self.search_tool = None
        self.graph = None
        self.tracer = None
    
    def initialize(self) -> None:
        """Initialize components for web search and tracing.
        
        Students should:
        - Initialize the LLM
        - Set up Tavily search tool
        - Create a LangGraph workflow for web search
        - Add Opik tracing for observability
        """
        # Initialize the LLM
        self.llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
        
        # Set up Tavily search tool with optimized settings
        self.search_tool = TavilySearchResults(
            max_results=5,  # Limit results to 5
            include_answer=True,  # Include Tavily's generated answer
            include_raw_content=True,  # Generate raw content
            search_depth="advanced"  # Use advanced search depth
        )
        
        # Build the LangGraph workflow
        self.graph = self._build_graph()
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow for web search."""
        workflow = StateGraph(GraphState)
        
        # Add nodes
        workflow.add_node("generate_query", self._generate_search_query_node)
        workflow.add_node("web_search", self._web_search_node)
        workflow.add_node("format_response", self._format_response_node)
        
        # Set entry point
        workflow.set_entry_point("generate_query")
        
        # Add edges
        workflow.add_edge("generate_query", "web_search")
        workflow.add_edge("web_search", "format_response")
        workflow.add_edge("format_response", END)
        
        return workflow.compile()
    
    def _generate_search_query_node(self, state: GraphState) -> GraphState:
        """Generate an optimized search query from the user's question."""
        question = state["question"]
        
        # Create prompt to generate search query
        query_prompt = ChatPromptTemplate.from_template(
            """You are a search query optimizer. Convert the user's question into an effective web search query.

            Guidelines:
            - Keep the query concise and focused
            - Use keywords that are likely to return relevant results
            - Avoid unnecessary words like "what is" or "tell me about"
            - Focus on the main topic or concept

            User Question: {question}

            Generate a search query:"""
        )
        
        try:
            response = (query_prompt | self.llm).invoke({"question": question})
            search_query = response.content.strip()
            state["search_query"] = search_query
            return state
        except Exception as e:
            # Fallback to original question if query generation fails
            state["search_query"] = question
            return state
    
    def _web_search_node(self, state: GraphState) -> GraphState:
        """Perform web search using Tavily."""
        search_query = state["search_query"]
        
        try:
            # Perform the search
            search_results = self.search_tool.invoke(search_query)
            state["search_results"] = search_results
            return state
        except Exception as e:
            # Handle search errors gracefully
            state["search_results"] = [{"error": f"Search failed: {str(e)}"}]
            return state
    
    def _format_response_node(self, state: GraphState) -> GraphState:
        """Format search results into a comprehensive response with citations."""
        question = state["question"]
        search_results = state["search_results"]
        
        # Create formatting prompt
        format_prompt = ChatPromptTemplate.from_template(
            """You are a helpful assistant that provides comprehensive answers based on web search results.

        Guidelines:
        - Provide a clear, well-structured answer to the user's question
        - Use information from the search results to support your answer
        - Include proper citations at the end in a "Sources:" section
        - Be factual and accurate
        - If search results are insufficient, mention this limitation
        - Format citations as: [1] Title - URL

        User Question: {question}

        Search Results: {search_results}

        Provide a comprehensive answer with citations:"""
        )
        
        try:
            # Format search results for the prompt
            formatted_results = self._format_search_results_for_prompt(search_results)
            
            response = (format_prompt | self.llm).invoke({
                "question": question,
                "search_results": formatted_results
            })
            
            state["formatted_response"] = response.content
            return state
        except Exception as e:
            state["formatted_response"] = f"I encountered an error while formatting the response: {str(e)}"
            return state
    
    def _format_search_results_for_prompt(self, search_results: List[Dict]) -> str:
        """Format search results for inclusion in the prompt."""
        if not search_results:
            return "No search results available."
        
        formatted = []
        for i, result in enumerate(search_results, 1):
            if "error" in result:
                formatted.append(f"[{i}] Error: {result['error']}")
            else:
                title = result.get("title", "No title")
                content = result.get("content", "No content available")
                url = result.get("url", "No URL")
                formatted.append(f"[{i}] {title}\nContent: {content}\nURL: {url}")
        
        return "\n\n".join(formatted)
    
    def process_message(self, message: str, chat_history: Optional[List[Dict[str, str]]] = None) -> str:
        """Process a message using web search and record trace.
        
        Args:
            message: The user's input message
            chat_history: Previous conversation history
            
        Returns:
            str: The assistant's response based on web search results
        """
        try:
            # Initialize state
            initial_state = {
                "messages": [HumanMessage(content=message)],
                "question": message,
                "search_query": "",
                "search_results": [],
                "formatted_response": ""
            }
            
            # Invoke the graph
            final_state = self.graph.invoke(initial_state)
            
            # Return the formatted response
            return final_state["formatted_response"]
            
        except Exception as e:
            return f"I encountered an error while processing your web search request: {str(e)}\n\nPlease try rephrasing your question or ask something else."
