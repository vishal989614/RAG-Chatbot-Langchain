from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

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

vector = FAISS.from_documents(
    documents=chunks,
    embedding=embedding_model
)

vector.save_local("faiss_index")
print("Vector store created!")