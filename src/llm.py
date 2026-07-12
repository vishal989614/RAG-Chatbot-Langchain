from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

from langchain.chains.history_aware_retriever import create_history_aware_retriever
from langchain_core.prompts import MessagesPlaceholder

from langchain_core.prompts import ChatPromptTemplate

from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain

# --------------------------------------------------
# Load Embedding Model
# --------------------------------------------------

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# --------------------------------------------------
# Load FAISS Vector Database
# --------------------------------------------------

vector_store = FAISS.load_local(
    "faiss_index",
    embedding_model,
    allow_dangerous_deserialization=True
)

# --------------------------------------------------
# Create Retriever
# --------------------------------------------------

retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 3,
        "fetch_k": 10
        }
)

# --------------------------------------------------
# Load Hugging Face LLM
# --------------------------------------------------
from langchain_ollama import ChatOllama

llm = ChatOllama(
    model="llama3.2",
    temperature=0.3
)

# --------------------------------------------------
# Contextualize Question Prompt
# --------------------------------------------------

contextualize_q_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """Given the chat history and the latest user question,
rewrite the question so that it can be understood without
the chat history.

Do NOT answer the question.

Only rewrite it if necessary.
Otherwise return it unchanged.
"""
        ),

        MessagesPlaceholder("chat_history"),

        ("human", "{input}")
    ]
)
# --------------------------------------------------
# History Aware Retriever
# --------------------------------------------------

history_aware_retriever = create_history_aware_retriever(
    llm,
    retriever,
    contextualize_q_prompt
)

# --------------------------------------------------
# Prompt Template
# --------------------------------------------------
 
qa_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are an AI assistant.

Use ONLY the provided context.

If the answer is not available,
reply:

'I don't know based on the provided documents.'

Context:
{context}
"""
        ),

        MessagesPlaceholder("chat_history"),

        ("human", "{input}")
    ]
)

# --------------------------------------------------
# Create Document Chain
# --------------------------------------------------

document_chain = create_stuff_documents_chain(
    llm=llm,
    prompt=qa_prompt
)

# --------------------------------------------------
# Create Retrieval Chain
# --------------------------------------------------

retrieval_chain = create_retrieval_chain(
    history_aware_retriever,
    document_chain
)

# --------------------------------------------------
# Chat History Store
# --------------------------------------------------

store = {}

def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

# --------------------------------------------------
# Conversational Chain
# --------------------------------------------------

conversational_chain = RunnableWithMessageHistory(
    retrieval_chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history",
    output_messages_key="answer",
)

# --------------------------------------------------
# Chat Loop
# --------------------------------------------------

print("=" * 60)
print("RAG Chatbot Started")
print("Type 'exit' to quit")
print("=" * 60)

while True:

    question = input("\nAsk Question: ")

    if question.lower() == "exit":
        break

    response = conversational_chain.invoke(
    {"input": question},
    config={
        "configurable": {
            "session_id": "vishal"
        }
    }
)

    print("\nAnswer:\n")
    print(response["answer"])