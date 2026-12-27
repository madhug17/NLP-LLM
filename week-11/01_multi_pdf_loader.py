"""
Ramayana.pdf ──────┐
Mahabharata.pdf ────┤
Bhagavad_Gita.pdf ──┤
                    ↓
          Multi-PDF Loader
                    ↓
          Metadata Extraction
                    ↓
          Chunking + Embedding
                    ↓
          Unified ChromaDB
                    ↓
          Multi-Document Agent
"""
import pymupdf
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent
DOCUMENTS_DIR = BASE_DIR/"documents"
def load_all_pdfs():
    documents = []
    pdf_files = sorted(DOCUMENTS_DIR.glob("*.pdf"))
    print(f"Total PDFs found :{len(pdf_files)}")
    for pdf_path in pdf_files:
        print(f"\nLoading:{pdf_path.name}")
        document_id = pdf_path.stem
        with pymupdf.open(pdf_path) as pdf:
            for page_number,page in enumerate(pdf,start=1):
                text = page.get_text().strip() # re-use the context in the 02_multi_document 
                if not text:
                    continue
                document = {
                    "document_id": document_id,
                    "filename": pdf_path.name,
                    "page_number": page_number,
                    "text": text
                }
                documents.append(document)
    return documents
if __name__ == "__main__":
    documents = load_all_pdfs()
    print("\n--- Extraction Summary ---")
    print(f"Total extracted pages: {len(documents)}")
    if documents:
        print("\n--- Sample Document ---")
        sample = documents[0]
        print("Document ID:", sample["document_id"])
        print("Filename:", sample["filename"])
        print("Page Number:", sample["page_number"])
        print("Text:", sample["text"][:500])