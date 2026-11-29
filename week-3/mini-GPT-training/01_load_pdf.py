import fitz
import pymupdf
pdf_path = "ramayan.pdf"
document = fitz.open(pdf_path)
print("Total pages:", len(document))

# 2. Extract text from every page
all_text = []
for page_number,page in enumerate(document):
    page_text = page.get_text("text")
    all_text.append(page_text)
    print(f"Extracted page {page_number + 1}")
full_text = "\n".join(all_text)
# 4. Save extracted text
with open("extracted_text.txt", "w", encoding="utf-8") as file:
    file.write(full_text)

print("\nExtraction completed!")
print("Total characters:", len(full_text))
print("\nFirst 1000 characters:\n")
print(full_text[:1000])

document.close()