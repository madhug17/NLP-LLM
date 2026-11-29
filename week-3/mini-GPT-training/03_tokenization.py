import re 
import json
with open("cleaned_text.txt","r",encoding="utf-8") as file:
    text = file.read().lower()
token = re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)
print("First 30 tokens:")
print(token[:30])
vocab = sorted(set(token))
print("\nVocabulary size:", len(vocab))
word_to_index = {
    word:index
    for index , word in enumerate(vocab)
}
id_to_word = {
    index:word
    for word,index in word_to_index.items()
}
encoded_text = [
    word_to_index[word]
    for word in token
]
print("\nFirst 30 encoded IDs:")
print(encoded_text[:30])
print("\nVocabulary sample:")
print(list(word_to_index.items())[:20])

with open("vocabulary.json", "w", encoding="utf-8") as file:
    json.dump(word_to_index,file,ensure_ascii=False,indent=4)
with open("encoded_text.txt", "w", encoding="utf-8") as file:
    file.write(" ".join(map(str, encoded_text)))
print("\nTokenization completed!")