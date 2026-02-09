# Agentic AI PDF Summarizer & Tutor

A Streamlit application powered by LangGraph and Groq (Llama 3) that allows you to upload PDFs and:
- **Summarize** the document.
- Generate **5-mark and 10-mark exam questions** with answers.
- **Chat** with the document (Q&A).

## Features
- **Free LLM**: Uses Groq's free tier.
- **RAG Architecture**: Uses ChromaDB for efficient retrieval.
- **Agentic Workflow**: Uses LangGraph for routing requests.
- **Sleek UI**: Built with Streamlit.

## Setup

1.  **Install Python 3.9+**
2.  **Install dependencies**:
    ```bash
    py -m pip install -r requirements.txt
    ```
3.  **Get a Groq API Key**:
    - Sign up at [https://console.groq.com/](https://console.groq.com/)
    - Create an API Key.
    - Copy `.env.example` to `.env` and paste your key OR enter it in the UI sidebar.

## Running the App

```bash
py -m streamlit run app.py
```

## How It Works
1.  **Upload PDF**: The app splits the PDF into chunks and stores them in a local vector database.
2.  **Select Mode**: Choose between Summary, Exam Mode, or Chat.
3.  **Get Results**: The LangGraph agent routes your request to the appropriate LLM prompt.
