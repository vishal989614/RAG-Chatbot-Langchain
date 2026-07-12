from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load PDFs
loader = PyPDFDirectoryLoader("data")
documents = loader.load()

print(f"Total Pages Loaded: {len(documents)}")

# Create Text Splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

# Split into chunks
chunks = text_splitter.split_documents(documents)

print(f"Total Chunks Created: {len(chunks)}")