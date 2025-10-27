"""Part 2 - Document RAG implementation using LangGraph.

This implementation focuses on:
- Setting up document loading and processing
- Creating vector embeddings and storage
- Implementing retrieval-augmented generation
- Formatting responses with citations from OPM documents
"""

import os
from typing import Dict, List, Optional, TypedDict, Annotated

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.documents import Document
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

from perplexia_ai.core.chat_interface import ChatInterface


class GraphState(TypedDict):
    """State for the document RAG LangGraph workflow."""
    messages: Annotated[List[BaseMessage], add_messages]
    question: str
    is_opm_related: bool
    retrieved_docs: List[Document]
    formatted_response: str


class DocumentRAGChat(ChatInterface):
    """Week 2 Part 2 implementation for document RAG."""
    
    def __init__(self):
        """Initialize the document RAG chat system."""
        self.llm = None
        self.embeddings = None
        self.vector_store = None
        self.document_paths = []
        self.graph = None
        self._documents_loaded = False
    
    def initialize(self) -> None:
        """Initialize components for document RAG.
        
        Students should:
        - Initialize the LLM
        - Set up document loading and processing (e.g., OPM annual reports)
        - Create vector embeddings
        - Build retrieval system
        - Create LangGraph for RAG workflow
        """
        # Initialize the LLM and embeddings
        self.llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        
        # Set up document paths for OPM reports
        self.document_paths = [
            "/Users/nshah/github/problem_first_ai/RAG Dataset/2019-annual-performance-report.pdf",
            "/Users/nshah/github/problem_first_ai/RAG Dataset/2020-annual-performance-report.pdf", 
            "/Users/nshah/github/problem_first_ai/RAG Dataset/2021-annual-performance-report.pdf",
            "/Users/nshah/github/problem_first_ai/RAG Dataset/2022-annual-performance-report.pdf"
        ]
        
        # Load and process documents
        self._load_and_process_documents()
        
        # Build the LangGraph workflow
        self.graph = self._build_graph()
    
    def _load_and_process_documents(self) -> None:
        """Load OPM PDF documents and create vector store."""
        if self._documents_loaded:
            return
            
        print("Loading OPM documents...")
        
        # Load all PDF documents
        all_documents = []
        for pdf_path in self.document_paths:
            if os.path.exists(pdf_path):
                loader = PyPDFLoader(pdf_path)
                documents = loader.load()
                
                # Add metadata to identify the source document
                for doc in documents:
                    doc.metadata["source"] = os.path.basename(pdf_path)
                    doc.metadata["year"] = self._extract_year_from_filename(pdf_path)
                
                all_documents.extend(documents)
                print(f"Loaded {len(documents)} pages from {os.path.basename(pdf_path)}")
            else:
                print(f"Warning: PDF file not found: {pdf_path}")
        
        if not all_documents:
            raise ValueError("No OPM documents were loaded. Please check the file paths.")
        
        # Split documents into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )
        
        split_documents = text_splitter.split_documents(all_documents)
        print(f"Split into {len(split_documents)} chunks")
        
        # Create vector store
        self.vector_store = Chroma.from_documents(
            documents=split_documents,
            embedding=self.embeddings,
            persist_directory="./chroma_db",
            collection_name="opm_documents"
        )
        
        self._documents_loaded = True
        print("Document processing complete!")
    
    def _extract_year_from_filename(self, filepath: str) -> str:
        """Extract year from filename like '2019-annual-performance-report.pdf'."""
        filename = os.path.basename(filepath)
        year = filename.split('-')[0]
        return year if year.isdigit() else "unknown"
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow for document RAG."""
        workflow = StateGraph(GraphState)
        
        # Add nodes
        workflow.add_node("classify_query", self._classify_query_node)
        workflow.add_node("retrieve_documents", self._retrieve_documents_node)
        workflow.add_node("generate_response", self._generate_response_node)
        workflow.add_node("reject_query", self._reject_query_node)
        
        # Set entry point
        workflow.set_entry_point("classify_query")
        
        # Add conditional edges
        workflow.add_conditional_edges(
            "classify_query",
            self._route_after_classification,
            {
                "opm_related": "retrieve_documents",
                "not_opm_related": "reject_query"
            }
        )
        
        workflow.add_edge("retrieve_documents", "generate_response")
        workflow.add_edge("generate_response", END)
        workflow.add_edge("reject_query", END)
        
        return workflow.compile()
    
    def _classify_query_node(self, state: GraphState) -> GraphState:
        """Classify whether the query is related to OPM documents."""
        question = state["question"]
        
        # Create classification prompt
        classification_prompt = ChatPromptTemplate.from_template(
            """You are a query classifier for federal employment and OPM (Office of Personnel Management) documents.

            Determine if the user's question is related to federal employment policies, benefits, or OPM operations.

            OPM documents cover topics like:
            - Federal employment policies and procedures
            - Employee benefits and compensation
            - Performance management and evaluation
            - Workforce planning and development
            - Federal hiring and recruitment
            - Employee rights and responsibilities
            - Government efficiency and management
            - Annual performance reports

            Question: {question}

            Respond with ONLY: "OPM_RELATED" or "NOT_OPM_RELATED"
            """
        )
        
        try:
            response = (classification_prompt | self.llm).invoke({"question": question})
            classification = response.content.strip().upper()
            
            state["is_opm_related"] = classification == "OPM_RELATED"
            return state
        except Exception as e:
            # Default to OPM related if classification fails
            state["is_opm_related"] = True
            return state
    
    def _retrieve_documents_node(self, state: GraphState) -> GraphState:
        """Retrieve relevant documents from the vector store."""
        question = state["question"]
        
        try:
            # Retrieve relevant documents
            retriever = self.vector_store.as_retriever(search_kwargs={"k": 6})
            retrieved_docs = retriever.invoke(question)
            
            state["retrieved_docs"] = retrieved_docs
            return state
        except Exception as e:
            state["retrieved_docs"] = []
            return state
    
    def _generate_response_node(self, state: GraphState) -> GraphState:
        """Generate response using retrieved documents."""
        question = state["question"]
        retrieved_docs = state["retrieved_docs"]
        
        # Create RAG prompt
        rag_prompt = ChatPromptTemplate.from_template(
            """You are a helpful assistant specializing in federal employment and OPM policies.

            Use the provided OPM document excerpts to answer the user's question accurately and comprehensively.

            Guidelines:
            - Base your answer strictly on the provided document excerpts
            - If the documents don't contain enough information, say so clearly
            - Be factual and precise
            - Focus on providing a comprehensive answer based on the OPM documents
            - Do NOT include any citations or source references in your response
            - Citations will be added automatically at the end based on the retrieved documents

            Document Excerpts:
            {context}

            Question: {question}

            Provide a comprehensive answer based on the OPM documents:"""
        )
        
        try:
            # Format context from retrieved documents
            context = self._format_documents_for_prompt(retrieved_docs)
            
            response = (rag_prompt | self.llm).invoke({
                "question": question,
                "context": context
            })
            
            # Add citations section
            citations = self._generate_citations(retrieved_docs)
            final_response = response.content + "\n\n" + citations
            
            state["formatted_response"] = final_response
            return state
        except Exception as e:
            state["formatted_response"] = f"I encountered an error while generating the response: {str(e)}"
            return state
    
    def _reject_query_node(self, state: GraphState) -> GraphState:
        """Reject queries not related to OPM documents."""
        state["formatted_response"] = (
            "I apologize, but I can only answer questions related to federal employment policies "
            "and OPM (Office of Personnel Management) operations based on the available OPM annual reports. "
            "Your question appears to be outside this scope. Please ask about federal employment policies, "
            "benefits, performance management, or other OPM-related topics."
        )
        return state
    
    def _route_after_classification(self, state: GraphState) -> str:
        """Route based on classification decision."""
        if state["is_opm_related"]:
            return "opm_related"
        else:
            return "not_opm_related"
    
    def _format_documents_for_prompt(self, documents: List[Document]) -> str:
        """Format retrieved documents for inclusion in the prompt."""
        if not documents:
            return "No relevant documents found."
        
        formatted = []
        for i, doc in enumerate(documents, 1):
            source = doc.metadata.get("source", "Unknown source")
            year = doc.metadata.get("year", "Unknown year")
            content = doc.page_content
            
            formatted.append(f"[{i}] Source: {source} ({year})\nContent: {content}")
        
        return "\n\n".join(formatted)
    
    def _generate_citations(self, documents: List[Document]) -> str:
        """Generate citations section similar to Week 2 Part 1."""
        if not documents:
            return ""
        
        citations = ["Sources:"]
        seen_sources = set()
        
        for i, doc in enumerate(documents, 1):
            source = doc.metadata.get("source", "Unknown source")
            year = doc.metadata.get("year", "Unknown year")
            
            # Create citation key to avoid duplicates
            citation_key = f"{source} ({year})"
            
            if citation_key not in seen_sources:
                # Format citation similar to Part 1: [1] Title - URL
                # For OPM documents, we'll use the filename as title
                title = source.replace("-annual-performance-report.pdf", " Annual Performance Report").replace("-", " ").title()
                citations.append(f"[{len(seen_sources) + 1}] {title} ({year})")
                seen_sources.add(citation_key)
        
        return "\n".join(citations)
    
    def process_message(self, message: str, chat_history: Optional[List[Dict[str, str]]] = None) -> str:
        """Process a message using document RAG.
        
        Should retrieve relevant information from documents and generate responses.
        
        Args:
            message: The user's input message
            chat_history: Previous conversation history
            
        Returns:
            str: The assistant's response based on document knowledge
        """
        try:
            # Initialize state
            initial_state = {
                "messages": [HumanMessage(content=message)],
                "question": message,
                "is_opm_related": False,
                "retrieved_docs": [],
                "formatted_response": ""
            }
            
            # Invoke the graph
            final_state = self.graph.invoke(initial_state)
            
            # Return the formatted response
            return final_state["formatted_response"]
            
        except Exception as e:
            return f"I encountered an error while processing your document RAG request: {str(e)}\n\nPlease try rephrasing your question or ask something else."

