import os

document_path = "../week-3/mini-GPT-training/cleaned_text.txt"

if not os.path.exists(document_path):
  raise FileNotFoundError(f"Document not found: {document_path}")

print("Document found!")

with open(document_path, "r", encoding="utf-8") as file:
  document_text = file.read()

print("Document loaded successfully!")

print("\nDocument Information")
print("------------------------")

print("Total characters:", len(document_text))

print("Total words:", len(document_text.split()))

print("Total lines:", len(document_text.splitlines()))

print("\nDocument Preview")
print("------------------------")

print(document_text[:1000])

if not document_text.strip():
  raise ValueError("The document is empty!")

print("\nDocument loading completed!")
