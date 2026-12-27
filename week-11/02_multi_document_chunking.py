from pathlib import Path
import importlib.util
from collections import Counter
BASE_DIR = Path(__file__).resolve().parent
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
def load_pdf_loader():
    path = BASE_DIR/ "01_multi_pdf_loader.py"
    spec = importlib.util.spec_from_file_location("pdf_loader", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
def chunk_documents(documents):
    chunks = []
    for document in documents:
        text = document["text"]
        start = 0
        chunk_index = 0
        while start<len(text):
            end = start+CHUNK_SIZE
            chunk_text = text[start:end] # starts with 0 and end's at 1000
            chunk_id = (
                f"{document['document_id']}"
                f"_p{document['page_number']}"
                f"_c{chunk_index}"
            )
            chunks.append({
                "chunk_id": chunk_id,
                "document_id": document["document_id"],
                "filename": document["filename"],
                "page_number": document["page_number"],
                "chunk_index": chunk_index,
                "text": chunk_text
            })
            if end >= len(text):
                break
            start = end - CHUNK_OVERLAP
            chunk_index+=1
    return chunks
if __name__ == "__main__":
    loader = load_pdf_loader()
    documents = loader.load_all_pdfs()
    chunks = chunk_documents(documents)
    print("\n--- Chunking Summary ---")
    print("Extracted pages:", len(documents))
    print("Total chunks:", len(chunks))
    counts = Counter(chunk["filename"] for chunk in chunks)

    print("\n--- Chunks Per Document ---")
    for filename, count in counts.items():
        print(f"{filename}: {count}")

    if chunks:
        sample = chunks[0]

        print("\n--- Sample Chunk ---")
        print("Chunk ID:", sample["chunk_id"])
        print("Document ID:", sample["document_id"])
        print("Filename:", sample["filename"])
        print("Page Number:", sample["page_number"])
        print("Chunk Index:", sample["chunk_index"])
        print("Text:", sample["text"])
