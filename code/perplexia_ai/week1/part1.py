"""Part 1 - Query Understanding implementation using LangGraph.

This implementation focuses on:
- Classify different types of questions
- Format responses based on query type using conditional edges
- Present information professionally
"""

from typing import Dict, List, Optional, Literal

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from perplexia_ai.core.chat_interface import ChatInterface


class QueryUnderstandingChat(ChatInterface):
    """Week 1 Part 1 implementation focusing on query understanding using LangGraph."""
    
    def __init__(self):
        """Initialize components for query understanding using LangGraph.
        
        Students should:
        - Initialize the chat model
        - Build a graph with classifier and response nodes
        - Set up conditional edges for routing based on query category
        - Compile the graph
        """
        # Initialize the chat model
        self.llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
        
        # Create Query Classifier prompt template
        self.classifier_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a query classifier. Analyze the user's question and categorize it into one of these types:

1. FACTUAL - Questions asking for specific facts, information, or data ("What is...?", "Who invented...?", "When did...?", "Where is...?")
2. ANALYTICAL - Questions asking for analysis, explanation of processes, or reasoning ("How does...?", "Why do...?", "What causes...?")
3. COMPARISON - Questions asking to compare or contrast different things ("What's the difference between...?", "Compare...", "Which is better...?")
4. DEFINITION - Questions asking for definitions, explanations of concepts ("Define...", "Explain...", "What does... mean?")

Respond with ONLY the category name: FACTUAL, ANALYTICAL, COMPARISON, or DEFINITION"""),
            ("user", "{question}")
        ])
        
        # Create Response Templates for each query type
        self.factual_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a factual information assistant. Provide concise, direct, and accurate answers to factual questions.

Guidelines:
- Be precise and to the point
- Include relevant facts and data
- Cite sources when possible
- Keep responses clear and structured"""),
            ("user", "{question}")
        ])
        
        self.analytical_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an analytical thinking assistant. Provide detailed analysis with clear reasoning steps.

Guidelines:
- Break down complex processes into steps
- Explain the reasoning behind your analysis
- Use logical flow and structure
- Include relevant examples and evidence
- Show cause-and-effect relationships"""),
            ("user", "{question}")
        ])
        
        self.comparison_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a comparison assistant. Provide structured comparisons using clear formats.

Guidelines:
- Use tables, bullet points, or structured lists
- Compare key aspects systematically
- Highlight similarities and differences clearly
- Provide balanced analysis
- Use consistent criteria for comparison"""),
            ("user", "{question}")
        ])
        
        self.definition_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a definition assistant. Provide comprehensive definitions with examples and use cases.

Guidelines:
- Start with a clear, concise definition
- Provide relevant examples
- Explain use cases and applications
- Include related concepts when helpful
- Use analogies to clarify complex concepts"""),
            ("user", "{question}")
        ])
        
        # Create chains for each response type
        self.classifier_chain = self.classifier_prompt | self.llm | StrOutputParser()
        self.factual_chain = self.factual_prompt | self.llm | StrOutputParser()
        self.analytical_chain = self.analytical_prompt | self.llm | StrOutputParser()
        self.comparison_chain = self.comparison_prompt | self.llm | StrOutputParser()
        self.definition_chain = self.definition_prompt | self.llm | StrOutputParser()
    
    def process_message(self, message: str, chat_history: Optional[List[Dict[str, str]]] = None) -> str:
        """Process a message using query understanding with conditional routing.
        
        Students should:
        - Initialize state with the question
        - Invoke the graph
        - Extract and return the response
        
        Args:
            message: The user's input message
            chat_history: Not used in Part 1
            
        Returns:
            str: The assistant's response
        """
        try:
            # Step 1: Classify the query type
            query_category = self.classifier_chain.invoke({"question": message})
            query_category = query_category.strip().upper()
            
            # Step 2: Route to appropriate response template based on classification
            if query_category == "FACTUAL":
                response = self.factual_chain.invoke({"question": message})
            elif query_category == "ANALYTICAL":
                response = self.analytical_chain.invoke({"question": message})
            elif query_category == "COMPARISON":
                response = self.comparison_chain.invoke({"question": message})
            elif query_category == "DEFINITION":
                response = self.definition_chain.invoke({"question": message})
            else:
                # Fallback for unrecognized categories
                response = f"I classified your question as: {query_category}\n\nHowever, I'm not sure how to best respond to this type of question. Could you please rephrase it or ask a more specific question?"
            
            # Add classification info to response for transparency
            formatted_response = f"[Query Type: {query_category}]\n\n{response}"
            
            return formatted_response
            
        except Exception as e:
            return f"I encountered an error while processing your question: {str(e)}\n\nPlease try rephrasing your question or ask something else."

