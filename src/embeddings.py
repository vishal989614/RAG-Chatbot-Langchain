from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

# Load PDFs
loader = PyPDFDirectoryLoader("data")
documents = loader.load()

print(f"Total Pages Loaded : {len(documents)}")

# Split into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(documents)

print("Total Chunks:", len(chunks))

# Load embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("\n Loaded Embedded model")
# Generate embedding for the first chunk
embedding = embedding_model.embed_query(chunks[10].page_content)

print("\nEmbedding Length:", len(embedding))
print("\nFirst 10 Values:")
print(embedding[:10])