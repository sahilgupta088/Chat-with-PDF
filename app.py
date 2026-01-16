"""
Chat with PDF - A RAG-based application using Streamlit, LangChain, and Google Gemini
This application allows users to upload PDFs and chat with them using Retrieval Augmented Generation.
"""

import streamlit as st
import os
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain.vectorstores import FAISS
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from dotenv import load_dotenv

# Load environment variables (optional, for .env file support)
load_dotenv()


def extract_text_from_pdf(pdf_file):
    """
    Extract text content from a PDF file.
    
    Args:
        pdf_file: Uploaded PDF file object from Streamlit
        
    Returns:
        str: Extracted text from the PDF
    """
    text = ""
    pdf_reader = PdfReader(pdf_file)
    for page in pdf_reader.pages:
        text += page.extract_text()
    return text


def get_text_chunks(text):
    """
    Split text into smaller chunks for processing.
    This is a critical part of RAG - breaking down large documents into manageable pieces.
    
    Args:
        text: The full text content from the PDF
        
    Returns:
        list: List of text chunks
    """
    # RecursiveCharacterTextSplitter intelligently splits text while preserving context
    # chunk_size=1000: Each chunk will be approximately 1000 characters
    # chunk_overlap=200: Overlap between chunks helps maintain context across boundaries
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    chunks = text_splitter.split_text(text)
    return chunks


def get_vector_store(text_chunks, api_key):
    """
    Create vector embeddings and store them in FAISS.
    This is the core of RAG - converting text into numerical representations (embeddings)
    that capture semantic meaning, allowing the system to find relevant information.
    
    Args:
        text_chunks: List of text chunks to embed
        api_key: Google API key for embeddings
        
    Returns:
        FAISS: Vector store containing the embeddings
    """
    # GoogleGenerativeAIEmbeddings converts text chunks into high-dimensional vectors
    # These vectors capture semantic meaning - similar texts have similar vectors
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/text-embedding-004",
        google_api_key=api_key
    )
    
    # FAISS (Facebook AI Similarity Search) stores these vectors efficiently
    # It allows fast similarity search - finding the most relevant chunks for a query
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
    
    return vector_store


def get_conversation_chain(vector_store, api_key):
    """
    Create a ConversationalRetrievalChain that combines:
    1. Retrieval: Finding relevant document chunks based on the query
    2. Generation: Using the LLM to generate an answer based on retrieved chunks
    3. Memory: Remembering previous conversation context
    
    This is the complete RAG pipeline.
    
    Args:
        vector_store: FAISS vector store with embedded PDF chunks
        api_key: Google API key for the LLM
        
    Returns:
        ConversationalRetrievalChain: The complete RAG chain
    """
    # Initialize the LLM (Google Gemini 2.0 Flash)
    # Note: Older models like gemini-pro and gemini-1.5-pro have been retired
    # Using gemini-2.0-flash-exp which is currently available
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash-exp",
        google_api_key=api_key,
        temperature=0.3,  # Lower temperature for more focused, factual responses
        convert_system_message_to_human=True
    )
    
    # ConversationBufferMemory stores the chat history
    # This allows the bot to remember previous questions and answers in the session
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer"
    )
    
    # ConversationalRetrievalChain is the complete RAG pipeline:
    # 1. Takes user query
    # 2. Searches vector store for relevant document chunks (RETRIEVAL)
    # 3. Passes query + relevant chunks to LLM (AUGMENTATION)
    # 4. LLM generates answer using both the query and retrieved context (GENERATION)
    # 5. Stores conversation in memory for context
    conversation_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vector_store.as_retriever(),
        memory=memory,
        return_source_documents=True,
        verbose=False
    )
    
    return conversation_chain


def handle_user_input(user_question, conversation_chain):
    """
    Process user question through the RAG chain and store the response.
    
    Args:
        user_question: The user's question about the PDF
        conversation_chain: The RAG conversation chain
        
    Returns:
        dict: Response containing answer and chat history
    """
    # The conversation_chain processes the question through the RAG pipeline:
    # - Retrieves relevant chunks from the PDF
    # - Generates an answer using the LLM with retrieved context
    # - Maintains conversation history
    response = conversation_chain({"question": user_question})
    
    # Update chat history in session state
    st.session_state.chat_history = response["chat_history"]
    
    return response


def main():
    """
    Main Streamlit application.
    """
    # Configure Streamlit page
    st.set_page_config(
        page_title="Chat with PDF",
        page_icon="📚",
        layout="wide"
    )
    
    st.header("📚 Chat with PDF ")
    st.markdown("Upload a PDF and ask questions ")
    
    # Sidebar for configuration
    with st.sidebar:
        st.title("⚙️ Configuration")
        
        # API Key input
        api_key = os.getenv("GOOGLE_API_KEY")
        
        # File uploader
        pdf_file = st.file_uploader(
            "Upload PDF",
            type=["pdf"],
            help="Select a PDF file to process"
        )
        
        # Process PDF button
        if st.button("Process PDF"):
            if not api_key:
                st.error("Please enter your Google API Key")
            elif not pdf_file:
                st.error("Please upload a PDF file")
            else:
                with st.spinner("Processing PDF..."):
                    try:
                        # Step 1: Extract text from PDF
                        raw_text = extract_text_from_pdf(pdf_file)
                        
                        if not raw_text:
                            st.error("Could not extract text from PDF. The PDF might be image-based or corrupted.")
                            return
                        
                        # Step 2: Split text into chunks (RAG: Document Preparation)
                        text_chunks = get_text_chunks(raw_text)
                        st.info(f"PDF processed! Created {len(text_chunks)} text chunks.")
                        
                        # Step 3: Create embeddings and vector store (RAG: Embedding & Indexing)
                        vector_store = get_vector_store(text_chunks, api_key)
                        
                        # Step 4: Create conversation chain (RAG: Complete Pipeline)
                        st.session_state.conversation = get_conversation_chain(vector_store, api_key)
                        
                        st.success("PDF processed successfully! You can now ask questions.")
                        st.session_state.pdf_processed = True
                        
                    except Exception as e:
                        st.error(f"Error processing PDF: {str(e)}")
        
        # Clear chat button
        if st.button("Clear Chat"):
            if "chat_history" in st.session_state:
                del st.session_state.chat_history
            if "conversation" in st.session_state:
                # Reset memory in the conversation chain
                if hasattr(st.session_state.conversation, "memory"):
                    st.session_state.conversation.memory.clear()
            st.rerun()
    
    # Initialize session state
    if "conversation" not in st.session_state:
        st.session_state.conversation = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "pdf_processed" not in st.session_state:
        st.session_state.pdf_processed = False
    
    # Main chat interface
    if st.session_state.pdf_processed and st.session_state.conversation:
        # Display chat history
        for message in st.session_state.chat_history:
            if hasattr(message, "content"):
                role = "user" if message.type == "human" else "assistant"
                with st.chat_message(role):
                    st.write(message.content)
        
        # Chat input
        user_question = st.chat_input("Ask a question about the PDF...")
        
        if user_question:
            with st.spinner("Thinking..."):
                response = handle_user_input(user_question, st.session_state.conversation)
            st.rerun()
    else:
        st.info("👈 Please upload a PDF file and click 'Process PDF' to get started.")
        
        # Information about RAG
        with st.expander("ℹ️ What is RAG?"):
            st.markdown("""
            **Retrieval Augmented Generation (RAG)** is a technique that enhances LLM responses by:
            
            1. **Retrieval**: When you ask a question, the system searches through the PDF chunks to find relevant information
            2. **Augmentation**: The relevant chunks are added as context to your question
            3. **Generation**: The LLM generates an answer using both your question and the retrieved context
            
            This allows the LLM to answer questions about your specific PDF content, even though it wasn't trained on it!
            """)


if __name__ == "__main__":
    main()
