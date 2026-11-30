
import json
from collections import Counter

with open("vocabulary.json", "r", encoding="utf-8") as file:
    word_to_id = json.load(file)

with open("encoded_text.txt", "r", encoding="utf-8") as file:
    tokens = list(map(int, file.read().split()))

counts = Counter(tokens)

characters = [
    "rāma",
    "sita",
    "hanumān",
    "lakṣmaṇa",
    "rāvaṇa",
    "bharata",
    "sugrīva",
    "daśaratha"
]

print("Ramayana character frequency:\n")

for character in characters:

    if character in word_to_id:

        token_id = word_to_id[character]

        print(
            f"{character}: {counts[token_id]} occurrences"
        )

    else:
        print(f"{character}: Not found in vocabulary")
