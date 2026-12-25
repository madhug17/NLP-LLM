import pymupdf
import re
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent
DOCUMENT_DIR  = BASE_DIR / "documents" / "ramayana.pdf"
def clean_text(text):
    text = re.sub(r"\n{3,}", "\n\n",text)
    return text.strip()
def extraction(text):
    lines = text.split(text)
    for line in lines:
        line = line.strip()
        if lines and len(line)<100 and line.isupper():
            return line
    return "Unknown"
def extract_structure():
    pages = []
    with pymupdf.open(DOCUMENT_DIR)as document:
        print("Total Pages:",len(document))
        for page_num ,page in enumerate(document,start=1):
            text = page.get_text(sort=True)
            text = clean_text(text)
            if not text:
                continue
            heading = extraction(text)
            paragraphs = [
                p.strip()
                for p in text.split("\n\n")
                if p.strip()
            ]
            page_data = {
                "page_number": page_num,
                "source": DOCUMENT_DIR.name,
                "heading": heading,
                "paragraphs": paragraphs,
                "text": text
            }
            pages.append(page_data)
        return pages
if __name__ == "__main__":
    pages = extract_structure()
    print("\nPages extracted:", len(pages))
    for page in pages[:5]:
        print("\n" + "=" * 40)
        print("Page:", page["page_number"])
        print("Source:", page["source"])
        print("Heading:", page["heading"])

        print("Paragraphs:", len(page["paragraphs"]))
