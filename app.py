import streamlit as st
import os
import tempfile
from dotenv import load_dotenv
from backend.utils import load_and_split_pdf, initialize_vectorstore, get_retriever
from backend.agent import graph, AgentState
from backend.crew import run_deep_research_crew

# Load vars
load_dotenv()

st.set_page_config(page_title="Agentic AI PDF Tutor", layout="wide")

# --- CUSTOM CSS ---
def inject_custom_css():
    st.markdown("""
        <style>
        /* Academic Beige & Brown Theme */
        .stApp {
            background: linear-gradient(135deg, #fdfcf0 0%, #f5f5dc 100%);
            color: #3e2723 !important;
        }
        
        /* Glassmorphism for Cards/Containers */
        div.stButton > button {
            background: #8b4513 !important;
            border: 1px solid #5d4037 !important;
            color: white !important;
            border-radius: 8px;
            transition: all 0.3s ease;
            width: 100%;
            font-weight: bold;
        }
        
        div.stButton > button:hover {
            background: #5d4037 !important;
            border-color: #3e2723 !important;
            transform: translateY(-1px);
            box-shadow: 0 4px 12px rgba(93, 64, 55, 0.2);
        }

        /* Input styling */
        .stTextInput > div > div > input, .stTextArea > div > div > textarea {
            background: white !important;
            color: #3e2723 !important;
            border-radius: 8px !important;
            border: 1px solid #d7ccc8 !important;
        }

        /* Header styling */
        h1, h2, h3 {
            color: #5d4037 !important;
            font-family: 'Serif', 'Georgia', serif;
            font-weight: 700;
        }
        
        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background-color: #efebe9 !important;
            border-right: 1px solid #d7ccc8;
        }
        
        /* Tab styling */
        .stTabs [data-baseweb="tab-list"] {
            gap: 20px;
            background-color: transparent;
        }
        
        .stTabs [data-baseweb="tab"] {
            color: #8d6e63 !important;
            font-weight: 600;
        }
        
        .stTabs [aria-selected="true"] {
            color: #5d4037 !important;
            border-bottom-color: #5d4037 !important;
        }

        /* Success/Info/Error overrides for the theme */
        .stAlert {
            background-color: white !important;
            border: 1px solid #d7ccc8 !important;
            border-radius: 10px;
        }
        </style>
    """, unsafe_allow_html=True)

inject_custom_css()

st.title("🚀 Agentic AI PDF Tutor")
st.markdown("---")

# Sidebar for configuration
with st.sidebar:
    st.header("⚡ Core Engine")
    
    # Check for key silently
    if not os.getenv("GROQ_API_KEY"):
        st.error("⚠️ API Key missing in .env")
    else:
        st.success("✨ Engine Ready")
    
    uploaded_file = st.file_uploader("Upload PDF Document", type="pdf")

if "vectorstore_initialized" not in st.session_state:
    st.session_state.vectorstore_initialized = False

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

def process_pdf(file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(file.getvalue())
        tmp_path = tmp_file.name
    
    with st.spinner("🧠 Digesting Document..."):
        chunks = load_and_split_pdf(tmp_path)
        initialize_vectorstore(chunks)
        st.session_state.vectorstore_initialized = True
        st.balloons()
    
    os.remove(tmp_path)

if uploaded_file and not st.session_state.vectorstore_initialized:
    if st.button("🚀 Analyze & Initialize AI"):
        process_pdf(uploaded_file)

# Main Interface
if st.session_state.vectorstore_initialized:
    tab1, tab2, tab3, tab4 = st.tabs(["📝 Summarize", "🎓 Exam Mode", "💬 AI Chat", "🕵️ Deep Research"])
    
    # Retriever
    retriever = get_retriever()
    
    # Tab 1: Summarize
    with tab1:
        st.subheader("📝 Intelligent Summary")
        if st.button("✨ Generate Premium Summary"):
            with st.spinner("Synthesizing..."):
                docs = retriever.invoke("summary of the document") 
                context_text = "\n\n".join([d.page_content for d in docs])
                inputs = {"context": context_text, "question": "Summarize", "task": "summarize", "chat_history": []}
                result = graph.invoke(inputs)
                st.info(result["answer"])

    # Tab 2: Exam Mode
    with tab2:
        st.subheader("🎓 Exam Preparation")
        st.markdown("Generate detailed answers for specific topics or questions.")
        
        with st.container(border=True):
            exam_query = st.text_input("Enter your Exam Question or Topic:", placeholder="e.g. Explain the core mechanism of...")
            mark_choice = st.radio("Select Complexity:", ["5 Marks (Concise)", "10 Marks (Detailed)"], horizontal=True)
            
            if st.button("🎯 Submit to AI Tutor"):
                if not exam_query:
                    st.warning("Please enter a question first!")
                else:
                    task_type = "5_mark" if "5" in mark_choice else "10_mark"
                    with st.spinner(f"Drafting {mark_choice} response..."):
                        docs = retriever.invoke(exam_query)
                        context_text = "\n\n".join([d.page_content for d in docs])
                        inputs = {"context": context_text, "question": exam_query, "task": task_type, "chat_history": []}
                        result = graph.invoke(inputs)
                        st.subheader(f"✅ Result ({mark_choice})")
                        st.write(result["answer"])

    # Tab 3: Chat
    with tab3:
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])
        
        user_input = st.chat_input("Ask a question about the PDF...")
        if user_input:
            st.session_state.chat_history.append({"role": "user", "content": user_input})
            with st.chat_message("user"):
                st.write(user_input)
            
            with st.spinner("Processing..."):
                docs = retriever.invoke(user_input)
                context_text = "\n\n".join([d.page_content for d in docs])
                inputs = {"context": context_text, "question": user_input, "task": "qa", "chat_history": []}
                result = graph.invoke(inputs)
                answer = result["answer"]
                st.session_state.chat_history.append({"role": "assistant", "content": answer})
                with st.chat_message("assistant"):
                    st.write(answer)

    # Tab 4: Deep Research (CrewAI)
    with tab4:
        st.subheader("🕵️ Multi-Agent Deep Research")
        st.markdown("""
        Deploy a team of AI agents (Researcher & Writer) to perform a collaborative 
        deep dive into your document.
        """)
        
        research_query = st.text_input("What specific area should the crew investigate?", placeholder="e.g. The methodology section, the main conclusions...")
        
        if st.button("🚀 Deploy Crew"):
            if not research_query:
                st.warning("Please specify a research area!")
            else:
                with st.status("🛠️ Crew is working...", expanded=True) as status:
                    st.write("🕵️ Researcher is analyzing context...")
                    docs = retriever.invoke(research_query)
                    context_text = "\n\n".join([d.page_content for d in docs])
                    
                    st.write("✍️ Writer is crafting study guide...")
                    result = run_deep_research_crew(context_text, research_query)
                    status.update(label="✅ Research Complete!", state="complete", expanded=False)
                
                st.markdown("---")
                st.markdown(result.raw)
