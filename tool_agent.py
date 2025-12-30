import streamlit as st
from langchain_community.tools import ArxivQueryRun, WikipediaQueryRun, DuckDuckGoSearchResults
from langchain_community.utilities import WikipediaAPIWrapper, ArxivAPIWrapper
from langchain.tools import Tool
from langchain_community.document_loaders import WebBaseLoader, PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.tools.retriever import create_retriever_tool
from langchain_groq import ChatGroq
from langchain import hub
from langchain.agents import create_openai_tools_agent, AgentExecutor
import os
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="AI Search Engine with Tools & Agents",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional look
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stTitle {
        color: #1f77b4;
        font-size: 2.5rem !important;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    .subtitle {
        color: #666;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    .tool-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        margin: 0.5rem 0;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .info-box {
        background-color: #d1ecf1;
        border: 1px solid #bee5eb;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.75rem;
        font-size: 1.1rem;
        font-weight: 600;
        border-radius: 8px;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(0,0,0,0.2);
    }
    .chat-message {
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .user-message {
        background-color: #e3f2fd;
        border-left: 4px solid #2196f3;
    }
    .assistant-message {
        background-color: #f5f5f5;
        border-left: 4px solid #4caf50;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'agent_executor' not in st.session_state:
    st.session_state.agent_executor = None
if 'tools_initialized' not in st.session_state:
    st.session_state.tools_initialized = False

# Header
st.title("🔍 AI-Powered Search Engine")
st.markdown('<p class="subtitle">Multi-source intelligent search with Wikipedia, ArXiv, DuckDuckGo & Custom RAG</p>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/artificial-intelligence.png", width=80)
    st.markdown("### ⚙️ Configuration")
    
    # API Key input
    api_key = st.text_input("🔑 Groq API Key", type="password", value=os.getenv("GROQ_API_KEY"))
    
    st.markdown("---")
    st.markdown("### 📚 Available Tools")
    st.markdown("""
    <div class="tool-card">
        <b>🌐 Wikipedia</b><br>
        General knowledge queries
    </div>
    <div class="tool-card">
        <b>📄 ArXiv</b><br>
        Scientific papers & research
    </div>
    <div class="tool-card">
        <b>🦆 DuckDuckGo</b><br>
        Web search results
    </div>
    <div class="tool-card">
        <b>📁 Custom RAG</b><br>
        Your uploaded documents
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("### 📊 Statistics")
    st.metric("Total Queries", len(st.session_state.chat_history))
    
    if st.button("🗑️ Clear History"):
        st.session_state.chat_history = []
        st.rerun()

# Main content area
col1, col2 = st.columns([2, 1])

with col2:
    st.markdown("### 📤 Upload Documents")
    
    # PDF Upload
    pdf_file = st.file_uploader("Upload PDF", type=['pdf'], key="pdf_upload")
    
    # Text Upload
    text_file = st.file_uploader("Upload Text File", type=['txt'], key="text_upload")
    
    # URL Input
    url = st.text_input("🌐 Or enter a URL", placeholder="https://example.com")
    
    initialize_button = st.button("🚀 Initialize Tools")

with col1:
    st.markdown("### 💬 Chat Interface")
    
    # Initialize tools when button is clicked
    if initialize_button:
        with st.spinner("🔄 Initializing AI tools..."):
            try:
                tools = []
                
                # Wikipedia tool
                api_wrapper_wiki = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=250)
                wiki = WikipediaQueryRun(api_wrapper=api_wrapper_wiki)
                tools.append(wiki)
                
                # ArXiv tool
                api_wrapper_arxiv = ArxivAPIWrapper(top_k_results=1, doc_content_chars_max=250)
                arxiv = ArxivQueryRun(api_wrapper=api_wrapper_arxiv)
                tools.append(arxiv)
                
                # DuckDuckGo tool
                duckduckgo_search = DuckDuckGoSearchResults()
                duck_tool = Tool(
                    name="DuckDuckGo_Search",
                    func=duckduckgo_search.invoke,
                    description="Useful for searching the web using DuckDuckGo."
                )
                tools.append(duck_tool)
                
                # Handle URL
                if url:
                    loader = WebBaseLoader(url)
                    docs = loader.load()
                    documents = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(docs)
                    vectordb = FAISS.from_documents(documents, HuggingFaceEmbeddings())
                    retriever = vectordb.as_retriever()
                    retriever_tool = create_retriever_tool(retriever, "URL_search_tool", "Search information from the provided URL")
                    tools.append(retriever_tool)
                
                # Handle PDF
                if pdf_file:
                    with open("temp.pdf", "wb") as f:
                        f.write(pdf_file.read())
                    loader = PyPDFLoader("temp.pdf")
                    docs = loader.load()
                    documents = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(docs)
                    vectordb = FAISS.from_documents(documents, HuggingFaceEmbeddings())
                    retriever = vectordb.as_retriever()
                    pdf_retriever_tool = create_retriever_tool(retriever, "pdf_retriever_tool", "Search information from uploaded PDF")
                    tools.append(pdf_retriever_tool)
                    os.remove("temp.pdf")
                
                # Handle Text file
                if text_file:
                    with open("temp.txt", "wb") as f:
                        f.write(text_file.read())
                    loader = TextLoader("temp.txt")
                    docs = loader.load()
                    documents = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(docs)
                    vectordb = FAISS.from_documents(documents, HuggingFaceEmbeddings())
                    retriever = vectordb.as_retriever()
                    text_retriever_tool = create_retriever_tool(retriever, "text_retriever_tool", "Search information from uploaded text file")
                    tools.append(text_retriever_tool)
                    os.remove("temp.txt")
                
                # Initialize LLM
                os.environ["GROQ_API_KEY"] = api_key
                llm = ChatGroq(api_key=api_key, model="llama-3.1-8b-instant")
                
                # Create agent
                prompt = hub.pull("hwchase17/openai-functions-agent")
                agent = create_openai_tools_agent(llm, tools, prompt)
                st.session_state.agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
                st.session_state.tools_initialized = True
                
                st.success("✅ Tools initialized successfully!")
                
            except Exception as e:
                st.error(f"❌ Error initializing tools: {str(e)}")
    
    # Display chat history
    chat_container = st.container()
    with chat_container:
        for i, chat in enumerate(st.session_state.chat_history):
            st.markdown(f"""
                <div class="chat-message user-message">
                    <b>👤 You:</b> {chat['question']}
                </div>
            """, unsafe_allow_html=True)
            
            st.markdown(f"""
                <div class="chat-message assistant-message">
                    <b>🤖 Assistant:</b> {chat['answer']}
                </div>
            """, unsafe_allow_html=True)
    
    # Query input
    if st.session_state.tools_initialized:
        with st.form(key="query_form", clear_on_submit=True):
            user_query = st.text_input("💭 Ask me anything...", placeholder="What would you like to know?", key="user_input")
            submit_button = st.form_submit_button("🔍 Search")
            
            if submit_button and user_query:
                with st.spinner("🤔 Thinking..."):
                    try:
                        response = st.session_state.agent_executor.invoke({"input": user_query})
                        
                        st.session_state.chat_history.append({
                            "question": user_query,
                            "answer": response['output'],
                            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        })
                        
                        st.rerun()
                        
                    except Exception as e:
                        st.error(f"❌ Error processing query: {str(e)}")
    else:
        st.markdown("""
            <div class="info-box">
                <b>ℹ️ Getting Started:</b><br>
                1. Enter your Groq API key in the sidebar<br>
                2. Optionally upload documents or provide a URL<br>
                3. Click "Initialize Tools" to start<br>
                4. Ask your questions!
            </div>
        """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("""
    <div style="text-align: center; color: #666; padding: 1rem;">
        <p>Built with ❤️ using LangChain, Groq, and Streamlit</p>
        <p style="font-size: 0.9rem;">Powered by Wikipedia, ArXiv, DuckDuckGo & Custom RAG</p>
    </div>
""", unsafe_allow_html=True)