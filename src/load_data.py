from langchain_community.document_loaders import PyPDFDirectoryLoader

loader = PyPDFDirectoryLoader("data")
documents = loader.load()

print("=" * 60)
print(f"Total Pages Loaded : {len(documents)}")
print("=" * 60)

for i, doc in enumerate(documents[:5]):
    print(f"\nDocument {i+1}")
    print("-" * 40)
    print("Source :", doc.metadata["source"])
    print("Page   :", doc.metadata["page"])
    print("Characters :", len(doc.page_content))
    print("\nPreview:")
    print(doc.page_content[:250])