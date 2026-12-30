"""
We are going to learn how to extract text from images and scanned PDFs, including old historical documents and newly scanned documents.
The technique is called OCR (Optical Character Recognition).

text = page.get_text()
it might return an empty string because the page contains an image rather than selectable text.
Scanned PDF / Image
        ↓
Load image
        ↓
Preprocessing
        ↓
OCR Engine
        ↓
Recognize characters and words
        ↓
Extracted text
        ↓
Chunking
        ↓
Generate embeddings
        ↓
Store in ChromaDB
Library	Purpose
Tesseract OCR	Recognize text in images
Pytesseract  	Connect Python with Tesseract
Pillow	       Load and manipulate images
OpenCV	      Improve image quality
PyMuPDF	     Extract images from PDFs
"""
import pytessearct
from PIL import Image
# Tesseract installation path
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)
image = Image.open("documents/ramayana_page.png")
text = pytessearct.image_to_string(
    image,
    lang = "eng"
)
print("Extracted Text:")
print(text)