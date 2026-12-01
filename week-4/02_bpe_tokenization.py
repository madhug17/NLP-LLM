merges = [
    ("l", "o"),
    ("lo", "w"),
    ("e", "r")
]

def tokenize_bpe(word,merges): # BPE means Byte-pair Encoding
    tokens = list(word)
    for pair in merges:
        new_tokens = []
        i = 0
        while i < len(tokens):
            if (
                i + 1 < len(tokens)
                and tokens[i] == pair[0]
                and tokens[i+1] == pair[1]
            ):
                new_tokens.append(tokens[i] + tokens[i + 1])
                i += 2
            else:
                new_tokens.append(tokens[i])
                i += 1
        tokens = new_tokens
    return tokens
test_words = [
    "low",
    "lower",
    "lowest",
    "lowering",
    "flower"
]
for word in test_words:
    result = tokenize_bpe(word,merges)
    print(f"{word} -> {result}")
