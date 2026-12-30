"""
PDF page
   ↓
Convert to image
   ↓
Convert to grayscale
   ↓
Remove noise
   ↓
Apply thresholding
   ↓
Tesseract OCR
   ↓
Extract text
"""
import cv2
import pytesseract
import pymupdf
import numpy as np

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

PDF_PATH = BASE_DIR / "documents" / "scanned_ramayana.pdf"

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


def preprocess_image(image):

    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Remove noise
    denoised = cv2.fastNlMeansDenoising(gray, None, 30, 7, 21)

    # Convert to black and white
    binary = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        10
    )

    return binary


def extract_text(pdf_path):

    with pymupdf.open(pdf_path) as pdf:

        # Test only the first page
        page = pdf[0]

        pix = page.get_pixmap(
            matrix=pymupdf.Matrix(3, 3),
            colorspace=pymupdf.csRGB,
            alpha=False
        )

        image = np.frombuffer(
            pix.samples, dtype=np.uint8
        ).reshape(pix.height, pix.width, 3)

        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        processed = preprocess_image(image)

        text = pytesseract.image_to_string(
            processed,
            lang="eng"
        )

        print("Extracted Text:")
        print(text)


if __name__ == "__main__":
    extract_text(PDF_PATH)