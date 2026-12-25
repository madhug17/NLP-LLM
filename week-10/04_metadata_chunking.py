# metadata means information about the actual data.
# Rama was the son of King Dasharatha.
"""
Metadata :
{
    "source": "ramayana.pdf",
    "page_number": 25,
    "heading": "Bālakāndam",
    "chunk_index": 1
}

"""
from pathlib import Path
import importlib.util

BASE_DIR = Path(__file__).resolve().parent

# Import our previous extraction file
spec = importlib.util.spec_from_file_location(
    "extraction",
    BASE_DIR / "02_structured_extraction.py"
)

extraction = importlib.util.module_from_spec(spec)
spec.loader.exec_module(extraction)


def create_chunks(pages, chunk_size=1000, overlap=200):
    chunks = []
    for page in pages:
        text = page["text"]
        start = 0
        chunk_index = 1
        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end]
            chunk_data = {
                "chunk_id": f"page_{page['page_number']}_chunk_{chunk_index}",
                "text": chunk_text,
                "metadata": {
                    "source": page["source"],
                    "page_number": page["page_number"],
                    "heading": page["heading"],
                    "chunk_index": chunk_index
                }
            }
            chunks.append(chunk_data)
            if end >= len(text):
                break
            start += chunk_size - overlap
            chunk_index += 1
    return chunks
if __name__ == "__main__":

    pages = extraction.extract_structure()
    chunks = create_chunks(pages)

    print("\nTotal chunks:", len(chunks))

    for chunk in chunks[:5]:

        print("\n" + "=" * 40)
        print("Chunk ID:", chunk["chunk_id"])
        print("Metadata:", chunk["metadata"])
        print("Text:", chunk["text"][:300])