from collections import Counter

words = [
    "low",
    "lower",
    "lowest",
    "low",
    "lower",
    "new",
    "newer",
    "newest",
    "new",
    "newer"
]

dataset = [list(word) for word in words]
def get_pair_counts(dataset):
    pairs = Counter()
    for word in dataset:
        for i in range(len(word) - 1):
            pairs[(word[i], word[i + 1])] += 1
    return pairs
def merge_pair(dataset, selected_pair):

    merged_dataset = []

    for word in dataset:

        new_word = []
        i = 0
        while i < len(word):
            if (
                i + 1 < len(word)
                and (word[i], word[i + 1]) == selected_pair
            ):
                new_word.append(word[i] + word[i + 1])
                i += 2
            else:
                new_word.append(word[i])
                i += 1

        merged_dataset.append(new_word)

    return merged_dataset


num_merges = 10
merges = []
for step in range(num_merges):
    pair_counts = get_pair_counts(dataset)
    if not pair_counts:
        break
    best_pair, frequency = pair_counts.most_common(1)[0]
    print(f"\nMerge {step + 1}")
    print("Selected pair:", best_pair)
    print("Frequency:", frequency)
    merges.append(best_pair)
    dataset = merge_pair(dataset, best_pair)
print("\nLearned merges:")
print(merges)


vocab = set()

for word in dataset:
    for token in word:
        vocab.add(token)

for word in words:
    for char in word:
        vocab.add(char)

vocab = sorted(vocab)

token_to_id = {
    token: idx
    for idx, token in enumerate(vocab)
}

print("\nVocabulary:")
print(vocab)

print("\nToken to ID:")
print(token_to_id)


def tokenize_bpe(word, merges):

    tokens = list(word)

    for pair in merges:

        new_tokens = []
        i = 0

        while i < len(tokens):

            if (
                i + 1 < len(tokens)
                and (tokens[i], tokens[i + 1]) == pair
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
    "newer",
    "newest"
]

print("\nTokenization results:")
for word in test_words:
    tokens = tokenize_bpe(word, merges)
    token_ids = [
        token_to_id[token]
        for token in tokens
    ]
    print(word, "->", tokens)
    print("Token IDs:", token_ids)
