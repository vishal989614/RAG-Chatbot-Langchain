# 🤖 RAG Chatbot using LangChain, FAISS & Ollama

An end-to-end Retrieval-Augmented Generation (RAG) chatbot built using **LangChain LCEL**, **FAISS**, **Hugging Face Embeddings**, and **Ollama (Llama 3.2)**.

The chatbot answers user questions based on custom PDF documents using semantic search instead of relying only on the LLM's pretrained knowledge.

---

## 🚀 Features

- 📄 Load multiple PDF documents
- ✂️ Intelligent document chunking
- 🧠 Generate embeddings using Hugging Face Sentence Transformers
- 🔍 Semantic search using FAISS Vector Database
- 🤖 Local LLM inference using Ollama (Llama 3.2)
- 🔗 Modern LangChain LCEL Retrieval Chain
- 💬 Interactive terminal-based chatbot
- 📚 Context-aware question answering

---

## 🛠️ Tech Stack

| Category | Technology |
|----------|------------|
| Language | Python |
| Framework | LangChain (LCEL) |
| LLM | Ollama - Llama 3.2 |
| Embeddings | all-MiniLM-L6-v2 |
| Vector Database | FAISS |
| Document Loader | PyPDFDirectoryLoader |
| PDF Processing | PyMuPDF |
| IDE | VS Code |

---

## 📂 Project Structure

```text
Chatbot/
│
├── Data/
│   ├── attention_is_all_you_need.pdf
│   ├── bert.pdf
│   ├── chromadb_docs.pdf
│   ├── faiss_docs.pdf
│   └── langchain_docs.pdf
│
├── faiss_index/
│   ├── index.faiss
│   └── index.pkl
│
├── src/
│   ├── load_data.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── search.py
│   └── llm.py
│
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/Chatbot.git
cd Chatbot
```

### 2. Create Virtual Environment

Windows

```bash
python -m venv myenv
myenv\Scripts\activate
```

Linux / macOS

```bash
python3 -m venv myenv
source myenv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 📥 Download Ollama

Download and install Ollama:

https://ollama.com/download

Pull the Llama 3.2 model:

```bash
ollama pull llama3.2
```

Start Ollama:

```bash
ollama serve
```

---

## 📄 Add Your Documents

Place all PDF files inside the **Data/** folder.

Example:

```text
Data/
│
├── bert.pdf
├── attention_is_all_you_need.pdf
├── langchain_docs.pdf
```

---

## ▶️ Build the Vector Database

Run:

```bash
python src/vector_store.py
```

This will:

- Load PDFs
- Split into chunks
- Generate embeddings
- Create FAISS index
- Save vector database

---

## 💬 Run the Chatbot

```bash
python src/llm.py
```

Example:

```
Ask Question:

What is BERT?
```

Output:

```
BERT (Bidirectional Encoder Representations from Transformers)
is a transformer-based language representation model...
```

---

## 📸 Project Workflow

```text
PDF Documents
      │
      ▼
Load PDFs
      │
      ▼
Split into Chunks
      │
      ▼
Generate Embeddings
      │
      ▼
Store in FAISS
      │
      ▼
Semantic Retrieval
      │
      ▼
LLM (Llama 3.2)
      │
      ▼
Final Answer
```

---

## 📦 Requirements

- Python 3.12+
- Ollama
- Llama 3.2
- FAISS
- LangChain
- Hugging Face Embeddings

---

## 🎯 Future Improvements

- ✅ Conversational Memory
- ✅ History-Aware Retriever
- ⏳ Streamlit Chat UI
- ⏳ PDF Upload from UI
- ⏳ Source Citation
- ⏳ Streaming Responses
- ⏳ Production Project Structure
- ⏳ Docker Support
- ⏳ Deployment

---

## 🤝 Contributing

Contributions, suggestions, and improvements are welcome.

Feel free to fork this repository and create a pull request.

---

## ⭐ If you found this project useful

Please consider giving it a ⭐ on GitHub.

---