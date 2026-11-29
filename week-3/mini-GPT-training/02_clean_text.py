import re
import unicodedata
with open("extracted_text.txt",'r',encoding="utf-8") as file:
    text = file.read()
print("Original characters:", len(text))
text = unicodedata.normalize("NFC", text)

text = re.sub(r"\s+", " ", text)
text = "".join(
    char for char in text
    if char.isprintable() or char.isspace()
)
with open("cleaned_text.txt", "w", encoding="utf-8") as file:
    file.write(text.strip())
print("Cleaning completed!")
print("Cleaned characters:", len(text))
print("Cleaned words:", len(text.split()))

print("\nFirst 1000 characters:\n")
print(text[:1000])