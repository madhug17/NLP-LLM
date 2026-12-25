import pymupdf
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent
doc= BASE_DIR / "documents" / "ramayana.pdf"
information = []
with pymupdf.open(doc) as document:
    print("Total pages:", len(document))
    for index, page in enumerate(document):
        text = page.get_text().strip()
        if not text:
            continue
        page_data = {
            "page_number": index + 1,
            "source" : doc.name,
            "text":text
        }
        information.append(page_data)
print("\nPages extracted:", len(information))
for item in information[:3]:
    print("\n====================")
    print("Page:", item["page_number"])
    print("Source:", item["source"])
    print("Text:", item["text"][:500])