import streamlit as st

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_huggingface import HuggingFaceEndpoint

from langchain_core.prompts import PromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain

import os
from dotenv import load_dotenv

load_dotenv()

# -----------------------------
# Streamlit
# -----------------------------

st.set_page_config(page_title="AI PDF Chatbot")

st.title("🤖 AI PDF Chatbot")

# -----------------------------
# Embedding Model
# -----------------------------

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# -----------------------------
# Load FAISS
# -----------------------------

vector_store = FAISS.load_local(
    "faiss_index",
    embedding_model,
    allow_dangerous_deserialization=True
)

retriever = vector_store.as_retriever(
    search_kwargs={"k":3}
)

# -----------------------------
# LLM
# -----------------------------

llm = HuggingFaceEndpoint(
    repo_id="google/flan-t5-base",
    temperature=0.3,
    max_new_tokens=256
)

# -----------------------------
# Prompt
# -----------------------------

prompt = PromptTemplate(
    input_variables=["context","question"],
    template="""
You are an AI assistant.

Answer ONLY from the provided context.

If the answer is not present in the context, say:
"I don't know."

Context:
{context}

Question:
{question}

Answer:
"""
)

# -----------------------------
# QA Chain
# -----------------------------

qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff",
    chain_type_kwargs={
        "prompt":prompt
    }
)

# -----------------------------
# UI
# -----------------------------

query = st.text_input("Ask a Question")

if st.button("Submit"):

    if query:

        answer = qa.invoke({"query":query})

        st.subheader("Answer")

        st.write(answer["result"])