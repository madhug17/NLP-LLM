
import re

with open("cleaned_text.txt", "r", encoding="utf-8") as file:
    text = file.read().lower()

characters = [
    "sita",
    "sītā",
    "hanuman",
    "hanumān",
    "lakshmana",
    "lakṣmaṇa",
    "ravana",
    "rāvaṇa",
    "sugriva",
    "sugrīva",
    "dasharatha",
    "daśaratha"
]

print("Searching character spellings in the book:\n")

for name in characters:

    count = len(
        re.findall(r"\b" + re.escape(name) + r"\b", text)
    )

    print(f"{name}: {count}")
