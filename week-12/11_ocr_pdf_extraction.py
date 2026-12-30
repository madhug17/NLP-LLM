"""
Scanned PDF
    ↓
PyMuPDF
    ↓
Convert each page into an image
    ↓
Tesseract OCR
    ↓
Extract text from every page
    ↓
Save extracted text
"""
from PIL import Image
import io
from pathlib import Path
import pymupdf
import pytesseract
BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = BASE_DIR/ "documents" / "scanned_ramayana.pdf"
OUTPUT_PATH = BASE_DIR / "extracted_ocr.txt"
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)
# 2. PDF OCR EXTRACTION
def extract_scanned_pdf(pdf_path):
    extracted_pdf = []
    with pymupdf.open(pdf_path) as pdf:
        print("Total Pages:", len(pdf))
        for page_number,page in enumerate(pdf):
            print(f"Processing page {page_number + 1}...")
            # Convert PDF page into image
            pix = page.get_pixmap(
                matrix=pymupdf.Matrix(2,2),
                alpha = False
            )
            image = Image.open(
                io.BytesIO(pix.tobytes("png"))
            )
            # Extract text using OCR
            text = pytesseract.image_to_string(
                image,
                lang = "eng"
            )
            extracted_pdf.append({
                "page": page_number + 1,
                "text": text.strip()
            })
        return extracted_pdf
if __name__ == "__main__":
    pages = extract_scanned_pdf(pdf_path)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        for page in pages:
            file.write(
                f"\n--- PAGE {page['page']} ---\n"
            )
            file.write(
                f"\n--- PAGE {page['page']} ---\n"
            )
            file.write(page["text"])
            file.write("\n")
    print("\nOCR extraction completed!")
    print("Pages extracted:", len(pages))
    print("Output saved:", OUTPUT_PATH)