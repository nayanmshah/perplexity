"""Part 3 - Corrective RAG implementation using LangGraph.

This implementation focuses on:
- Intelligent routing between document knowledge and web search
- Relevance assessment of document chunks
- Combining multiple knowledge sources
- Handling information conflicts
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
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_text_splitters import RecursiveCharacterTextSplitter

from perplexia_ai.core.chat_interface import ChatInterface


class GraphState(TypedDict):
    """State for the Corrective RAG LangGraph workflow."""
    messages: Annotated[List[BaseMessage], add_messages]
    question: str
    is_opm_related: bool
    retrieved_docs: List[Document]
    relevance_scores: List[float]
    is_sufficient: bool
    web_search_results: List[Dict]
    final_response: str
    sources: List[str]


class CorrectiveRAGChat(ChatInterface):
    """Week 2 Part 3 implementation for Corrective RAG."""
    
    def __init__(self):
        """Initialize the Corrective RAG chat system."""
        self.llm = None
        self.embeddings = None
        self.vector_store = None
        self.search_tool = None
        self.document_paths = []
        self.graph = None
        self._documents_loaded = False
    
    def initialize(self) -> None:
        """Initialize components for Corrective RAG.
        
        Students should:
        - Initialize the LLM
        - Set up document loading and processing
        - Create vector embeddings
        - Set up Tavily search tool
        - Build a Corrective RAG workflow using LangGraph
        - Implement relevance grading for documents
        - Add conditional routing between document RAG and web search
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
        
        # Set up Tavily search tool
        self.search_tool = TavilySearchResults(
            max_results=3,
            include_answer=True,
            include_raw_content=False,
            search_depth="basic"
        )
        
        # Load and process documents
        self._load_and_process_documents()
        
        # Build the LangGraph workflow
        self.graph = self._build_graph()
    
    def _load_and_process_documents(self) -> None:
        """Load OPM PDF documents and create vector store."""
        if self._documents_loaded:
            return
            
        print("Loading OPM documents for Corrective RAG...")
        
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
            persist_directory="./chroma_db_corrective",
            collection_name="opm_documents_corrective"
        )
        
        self._documents_loaded = True
        print("Document processing complete!")
    
    def _extract_year_from_filename(self, filepath: str) -> str:
        """Extract year from filename like '2019-annual-performance-report.pdf'."""
        filename = os.path.basename(filepath)
        year = filename.split('-')[0]
        return year if year.isdigit() else "unknown"
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow for Corrective RAG."""
        workflow = StateGraph(GraphState)
        
        # Add nodes
        workflow.add_node("classify_query", self._classify_query_node)
        workflow.add_node("retrieve_documents", self._retrieve_documents_node)
        workflow.add_node("assess_relevance", self._assess_relevance_node)
        workflow.add_node("web_search", self._web_search_node)
        workflow.add_node("document_response", self._document_response_node)
        workflow.add_node("web_response", self._web_response_node)
        
        # Set entry point
        workflow.set_entry_point("classify_query")
        
        # Add conditional edges
        workflow.add_conditional_edges(
            "classify_query",
            self._route_after_classification,
            {
                "opm_related": "retrieve_documents",
                "not_opm_related": "web_search"
            }
        )
        
        workflow.add_edge("retrieve_documents", "assess_relevance")
        
        workflow.add_conditional_edges(
            "assess_relevance",
            self._route_after_relevance_assessment,
            {
                "sufficient": "document_response",
                "insufficient": "web_search"
            }
        )
        
        workflow.add_edge("web_search", "web_response")
        workflow.add_edge("document_response", END)
        workflow.add_edge("web_response", END)
        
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
            print(f"Query Classification: '{question[:50]}...' → {classification}")
            return state
        except Exception as e:
            # Default to OPM related if classification fails
            state["is_opm_related"] = True
            print(f"Classification failed, defaulting to OPM related: {str(e)}")
            return state
    
    def _retrieve_documents_node(self, state: GraphState) -> GraphState:
        """Retrieve relevant documents from the vector store."""
        question = state["question"]
        
        try:
            # Retrieve relevant documents
            retriever = self.vector_store.as_retriever(search_kwargs={"k": 6})
            retrieved_docs = retriever.invoke(question)
            
            state["retrieved_docs"] = retrieved_docs
            print(f"Retrieved {len(retrieved_docs)} document chunks")
            return state
        except Exception as e:
            state["retrieved_docs"] = []
            print(f"Document retrieval failed: {str(e)}")
            return state
    
    def _assess_relevance_node(self, state: GraphState) -> GraphState:
        """Assess the relevance of retrieved documents."""
        question = state["question"]
        retrieved_docs = state["retrieved_docs"]
        
        if not retrieved_docs:
            state["is_sufficient"] = False
            state["relevance_scores"] = []
            return state
        
        # Check if question asks for recent/current information
        is_recency_sensitive = self._is_recency_sensitive(question)
        
        # Create relevance assessment prompt with stricter scoring
        relevance_prompt = ChatPromptTemplate.from_template(
            """You are a STRICT relevance assessor. You must be CONSERVATIVE and give LOW scores.

SCORING RULES:
1. ONLY give 0.9-1.0 if the chunk DIRECTLY and COMPLETELY answers the question
2. ONLY give 0.7-0.8 if the chunk provides MOST of the answer
3. Give 0.4-0.6 for PARTIAL relevance or GENERAL context
4. Give 0.1-0.3 for MINIMAL relevance or TANGENTIAL mentions
5. Give 0.0-0.1 for NO relevance

CRITICAL PENALTIES:
- If question asks for "latest/current/2024" but documents are 2019-2022: MAXIMUM 0.3
- If question is about specific procedures not covered: MAXIMUM 0.4
- If question is outside OPM scope: MAXIMUM 0.2
- If chunk only mentions topic briefly: MAXIMUM 0.3

BE HARSH - most chunks should score 0.2-0.5, not 0.8+!

Question: {question}
Recency Sensitive: {is_recency_sensitive}

Document Chunks:
{chunks}

Provide scores as a comma-separated list (e.g., "0.3, 0.2, 0.4, 0.1")"""
        )
        
        try:
            # Format chunks for assessment
            chunks_text = self._format_chunks_for_relevance_assessment(retrieved_docs)
            
            response = (relevance_prompt | self.llm).invoke({
                "question": question,
                "is_recency_sensitive": is_recency_sensitive,
                "chunks": chunks_text
            })
            
            # Parse scores
            scores_text = response.content.strip()
            scores = []
            for score_str in scores_text.split(','):
                try:
                    score = float(score_str.strip())
                    scores.append(max(0.0, min(1.0, score)))  # Clamp between 0 and 1
                except ValueError:
                    scores.append(0.0)
            
            # Ensure we have the right number of scores
            while len(scores) < len(retrieved_docs):
                scores.append(0.0)
            scores = scores[:len(retrieved_docs)]
            
            state["relevance_scores"] = scores
            
            # Determine if information is sufficient
            # Use threshold: if average score >= 0.6 and at least one score >= 0.7
            avg_score = sum(scores) / len(scores) if scores else 0.0
            max_score = max(scores) if scores else 0.0
            
            state["is_sufficient"] = avg_score >= 0.7 and max_score >= 0.8
            
            print(f"Relevance Scores: {[f'{s:.2f}' for s in scores]}")
            print(f"Average Score: {avg_score:.2f}, Max Score: {max_score:.2f}")
            print(f"Recency Sensitive: {is_recency_sensitive}")
            print(f"Sufficient: {state['is_sufficient']} (threshold: avg≥0.6 AND max≥0.7)")
            
            return state
        except Exception as e:
            # Default to insufficient if assessment fails
            state["is_sufficient"] = False
            state["relevance_scores"] = [0.0] * len(retrieved_docs)
            return state
    
    def _web_search_node(self, state: GraphState) -> GraphState:
        """Perform web search using Tavily."""
        question = state["question"]
        
        try:
            # Perform the search
            search_results = self.search_tool.invoke(question)
            state["web_search_results"] = search_results
            print(f"Web Search: Found {len(search_results)} results")
            return state
        except Exception as e:
            # Handle search errors gracefully
            state["web_search_results"] = [{"error": f"Search failed: {str(e)}"}]
            print(f"Web search failed: {str(e)}")
            return state
    
    def _document_response_node(self, state: GraphState) -> GraphState:
        """Generate response using only document knowledge."""
        question = state["question"]
        retrieved_docs = state["retrieved_docs"]
        relevance_scores = state["relevance_scores"]
        
        # Filter documents by relevance (only use scores >= 0.5)
        relevant_docs = []
        for doc, score in zip(retrieved_docs, relevance_scores):
            if score >= 0.5:
                relevant_docs.append(doc)
        
        if not relevant_docs:
            # Fallback to web search if no relevant documents
            state["is_sufficient"] = False
            print("No relevant documents found (score ≥ 0.5), falling back to web search")
            return state
        
        print(f"Using {len(relevant_docs)} relevant document chunks for response")
        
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
            # Format context from relevant documents
            context = self._format_documents_for_prompt(relevant_docs)
            
            response = (rag_prompt | self.llm).invoke({
                "question": question,
                "context": context
            })
            
            # Add citations
            citations = self._generate_document_citations(relevant_docs)
            final_response = response.content + "\n\n" + citations
            
            state["final_response"] = final_response
            state["sources"] = self._extract_document_sources(relevant_docs)
            print("Generated document-based response")
            return state
        except Exception as e:
            state["final_response"] = f"I encountered an error while generating the document response: {str(e)}"
            state["sources"] = []
            print(f"Document response generation failed: {str(e)}")
            return state
    
    def _web_response_node(self, state: GraphState) -> GraphState:
        """Generate response using web search results."""
        question = state["question"]
        web_search_results = state["web_search_results"]
        
        # Create web search prompt
        web_prompt = ChatPromptTemplate.from_template(
            """You are a helpful assistant that provides comprehensive answers based on web search results.

            Guidelines:
            - Provide a clear, well-structured answer to the user's question
            - Use information from the search results to support your answer
            - Be factual and accurate
            - If search results are insufficient, mention this limitation
            - Do NOT include any citations or source references in your response
            - Citations will be added automatically at the end

            Search Results: {search_results}

            Question: {question}

            Provide a comprehensive answer with citations:"""
        )
        
        try:
            # Format search results for the prompt
            formatted_results = self._format_web_results_for_prompt(web_search_results)
            
            response = (web_prompt | self.llm).invoke({
                "question": question,
                "search_results": formatted_results
            })
            
            # Add citations
            citations = self._generate_web_citations(web_search_results)
            final_response = response.content + "\n\n" + citations
            
            state["final_response"] = final_response
            state["sources"] = self._extract_web_sources(web_search_results)
            print("Generated web-based response")
            return state
        except Exception as e:
            state["final_response"] = f"I encountered an error while generating the web response: {str(e)}"
            state["sources"] = []
            print(f"Web response generation failed: {str(e)}")
            return state
    
    def _route_after_classification(self, state: GraphState) -> str:
        """Route based on classification decision."""
        if state["is_opm_related"]:
            print("Routing to document retrieval (OPM-related)")
            return "opm_related"
        else:
            print("Routing to web search (not OPM-related)")
            return "not_opm_related"
    
    def _route_after_relevance_assessment(self, state: GraphState) -> str:
        """Route based on relevance assessment."""
        if state["is_sufficient"]:
            print("Routing to document response (sufficient)")
            return "sufficient"
        else:
            print("Routing to web search (insufficient)")
            return "insufficient"
    
    def _format_chunks_for_relevance_assessment(self, documents: List[Document]) -> str:
        """Format document chunks for relevance assessment."""
        if not documents:
            return "No documents available."
        
        formatted = []
        for i, doc in enumerate(documents, 1):
            content = doc.page_content[:500]  # Truncate for assessment
            formatted.append(f"[{i}] {content}...")
        
        return "\n\n".join(formatted)
    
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
    
    def _format_web_results_for_prompt(self, search_results: List[Dict]) -> str:
        """Format web search results for inclusion in the prompt."""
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
    
    def _generate_document_citations(self, documents: List[Document]) -> str:
        """Generate citations for document sources."""
        if not documents:
            return ""
        
        citations = ["Sources:"]
        seen_sources = set()
        
        for i, doc in enumerate(documents, 1):
            source = doc.metadata.get("source", "Unknown source")
            year = doc.metadata.get("year", "Unknown year")
            
            citation_key = f"{source} ({year})"
            
            if citation_key not in seen_sources:
                title = source.replace("-annual-performance-report.pdf", " Annual Performance Report").replace("-", " ").title()
                citations.append(f"[{len(seen_sources) + 1}] {title} ({year})")
                seen_sources.add(citation_key)
        
        return "\n".join(citations)
    
    def _generate_web_citations(self, search_results: List[Dict]) -> str:
        """Generate citations for web sources."""
        if not search_results:
            return ""
        
        citations = ["Sources:"]
        seen_sources = set()
        
        for i, result in enumerate(search_results, 1):
            if "error" not in result:
                title = result.get("title", "Unknown title")
                url = result.get("url", "No URL")
                
                if url not in seen_sources:
                    citations.append(f"[{len(seen_sources) + 1}] {title} - {url}")
                    seen_sources.add(url)
        
        return "\n".join(citations)
    
    def _extract_document_sources(self, documents: List[Document]) -> List[str]:
        """Extract source information from documents."""
        sources = []
        for doc in documents:
            source = doc.metadata.get("source", "Unknown source")
            year = doc.metadata.get("year", "Unknown year")
            sources.append(f"{source} ({year})")
        return sources
    
    def _extract_web_sources(self, search_results: List[Dict]) -> List[str]:
        """Extract source information from web search results."""
        sources = []
        for result in search_results:
            if "error" not in result:
                url = result.get("url", "No URL")
                sources.append(url)
        return sources
    
    def _is_recency_sensitive(self, question: str) -> bool:
        """Check if question asks for recent/current information."""
        recency_keywords = ["latest", "current", "recent", "2024", "now", "today", "newest", "updated"]
        return any(keyword in question.lower() for keyword in recency_keywords)
    
    def process_message(self, message: str, chat_history: Optional[List[Dict[str, str]]] = None) -> str:
        """Process a message using Corrective RAG.
        
        Intelligently combines document knowledge with web search:
        - Uses documents when they contain relevant information
        - Falls back to web search when documents are insufficient
        - Combines information from both sources when appropriate
        
        Args:
            message: The user's input message
            chat_history: Previous conversation history
            
        Returns:
            str: The assistant's response combining document and web knowledge
        """
        try:
            # Initialize state
            initial_state = {
                "messages": [HumanMessage(content=message)],
                "question": message,
                "is_opm_related": False,
                "retrieved_docs": [],
                "relevance_scores": [],
                "is_sufficient": False,
                "web_search_results": [],
                "final_response": "",
                "sources": []
            }
            
            # Invoke the graph
            final_state = self.graph.invoke(initial_state)
            
            # Return the formatted response
            return final_state["final_response"]
            
        except Exception as e:
            return f"I encountered an error while processing your Corrective RAG request: {str(e)}\n\nPlease try rephrasing your question or ask something else."


