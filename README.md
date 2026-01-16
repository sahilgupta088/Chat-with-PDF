# Chat with PDF - RAG Application

A modern web application that allows you to chat with PDF documents using Retrieval Augmented Generation (RAG) techniques.

## Features

- 📄 Upload and process PDF files
- 💬 Chat with your PDF using natural language
- 🧠 Conversational memory - the bot remembers previous questions
- 🔍 Semantic search using vector embeddings
- 🚀 Powered by Google Gemini Pro

## Tech Stack

- **Frontend**: Streamlit
- **LLM**: Google Gemini Pro (via `langchain-google-genai`)
- **Embeddings**: Google Generative AI Embeddings
- **Vector Store**: FAISS (CPU version)
- **PDF Processing**: PyPDF2

## Installation

1. Clone or download this repository

2. Install the required packages:
```bash
pip install -r requirements.txt
```

3. Get your Google API Key:
   - Visit [Google AI Studio](https://makersuite.google.com/app/apikey)
   - Create a new API key
   - Copy the API key

## Usage

1. Run the Streamlit application:
```bash
streamlit run app.py
```

2. In the sidebar:
   - Enter your Google API Key
   - Upload a PDF file
   - Click "Process PDF"

3. Once processed, start asking questions about your PDF in the chat interface!

## Optional: Using .env file

You can also store your API key in a `.env` file:

1. Create a `.env` file in the project root
2. Add: `GOOGLE_API_KEY=your_api_key_here`
3. The app will automatically load it

## How RAG Works

1. **Document Processing**: PDF text is extracted and split into chunks
2. **Embedding**: Each chunk is converted into a vector embedding
3. **Storage**: Embeddings are stored in FAISS for fast similarity search
4. **Retrieval**: When you ask a question, relevant chunks are retrieved
5. **Generation**: The LLM generates an answer using the retrieved context

## Project Structure

```
pdf-reader/
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
└── README.md          # This file
```

## Notes

- The vector store is created in memory and will be lost when you restart the app
- For production use, consider persisting the vector store to disk
- Make sure your PDF contains extractable text (not just images)
