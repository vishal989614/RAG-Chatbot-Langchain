from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_store = FAISS.load_local(
    "faiss_index",
    embedding_model,
    allow_dangerous_deserialization=True
)

query = "What is BERT?"

results = vector_store.similarity_search(query, k=3)

for i, doc in enumerate(results):
    print("=" * 60)
    print(f"Result {i+1}")
    print("=" * 60)

    print("Source :", doc.metadata["source"])
    print("Page   :", doc.metadata["page"])

    print("\nContent:\n")
    print(doc.page_content[:500])