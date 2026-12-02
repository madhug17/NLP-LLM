corpus = [
    "playing",
    "played",
    "player",
    "playing",
    "played",
    "lower",
    "lowest",
    "low"
]

word_freq = {}

for word in corpus:
    word_freq[word] = word_freq.get(word, 0) + 1

vocab = {}

for word, freq in word_freq.items():
    vocab[word] = ["[START]"] + list(word)

print("Word frequencies:")
for word, frequency in word_freq.items():
    print(word, ":", frequency)

print("\nInitial vocabulary:")
for word, tokens in vocab.items():
    print(word, ":", tokens)

token_freq = {}

for word, tokens in vocab.items():
    freq = word_freq[word]

    for token in tokens:
        token_freq[token] = token_freq.get(token, 0) + freq

pair_freq = {}

for word, tokens in vocab.items():
    freq = word_freq[word]

    for i in range(len(tokens) - 1):
        pair = (tokens[i], tokens[i + 1])
        pair_freq[pair] = pair_freq.get(pair, 0) + freq

pair_score = {}

for pair, pair_frequency in pair_freq.items():
    first_token = pair[0]
    second_token = pair[1]

    score = pair_frequency / (
        token_freq[first_token] * token_freq[second_token]
    )

    pair_score[pair] = score

print("\nToken Frequencies:")

for token, frequency in token_freq.items():
    print(token, ":", frequency)

print("\nPair Frequencies and Scores:")

for pair, frequency in pair_freq.items():
    print(
        pair,
        "Frequency:", frequency,
        "Score:", round(pair_score[pair], 5)
    )

best_pair = max(pair_score, key=pair_score.get)

print("\nBest Pair:", best_pair)
print("Best Score:", pair_score[best_pair])

first, second = best_pair
merged_token = first + second
print("\nMerging:", first, "+", second)
print("New token:", merged_token)
for word, tokens in vocab.items():
    new_tokens = []
    i = 0
    while i < len(tokens):
        if (
            i < len(tokens) - 1 and tokens[i] == first and tokens[i + 1] == second
        ):
            new_tokens.append(merged_token)
            i += 2
        else:
            new_tokens.append(tokens[i])
            i += 1
    vocab[word] = new_tokens
print("\nUpdated Vocabulary:")

for word, tokens in vocab.items():
    print(word, ":", tokens)


def train_wordpiece(vocab, word_freq, target_vocab_size):

    while True:

        token_freq = {}

        for word, tokens in vocab.items():
            frequency = word_freq[word]

            for token in tokens:
                token_freq[token] = (
                    token_freq.get(token, 0) + frequency
                )

        pair_freq = {}

        for word, tokens in vocab.items():
            frequency = word_freq[word]

            for i in range(len(tokens) - 1):

                pair = (tokens[i], tokens[i + 1])

                pair_freq[pair] = (
                    pair_freq.get(pair, 0) + frequency
                )

        if not pair_freq:
            break

        pair_scores = {}

        for pair, frequency in pair_freq.items():

            first, second = pair

            score = frequency / (
                token_freq[first] * token_freq[second]
            )

            pair_scores[pair] = score

        best_pair = max(
            pair_scores,
            key=pair_scores.get
        )

        first, second = best_pair
        merged_token = first + second

        for word, tokens in vocab.items():

            new_tokens = []
            i = 0

            while i < len(tokens):

                if (
                    i < len(tokens) - 1
                    and tokens[i] == first
                    and tokens[i + 1] == second
                ):

                    new_tokens.append(merged_token)
                    i += 2

                else:

                    new_tokens.append(tokens[i])
                    i += 1

            vocab[word] = new_tokens

        print(
            "Merged:", best_pair,
            "| Score:", round(pair_scores[best_pair], 5)
        )

        current_vocab = set()

        for tokens in vocab.values():
            current_vocab.update(tokens)

        if len(current_vocab) >= target_vocab_size:
            break

    return vocab


trained_vocab = train_wordpiece(
    vocab,
    word_freq,
    target_vocab_size=25 # means unique 25 letters 
)

print("\nFinal Vocabulary:")

for word, tokens in trained_vocab.items():
    print(word, ":", tokens)

# =====================================
# TOKENIZE A NEW WORD
# =====================================

def tokenize_word(word, trained_vocab):

    # Collect all learned tokens
    learned_tokens = set()

    for tokens in trained_vocab.values():
        learned_tokens.update(tokens)

    learned_tokens.discard("[START]")

    result = []
    start = 0

    while start < len(word):

        end = len(word)
        found = False

        while end > start:

            subword = word[start:end]

            if subword in learned_tokens:

                result.append(subword)
                start = end
                found = True
                break

            end -= 1

        if not found:
            return ["[UNK]"]

    return result


# =====================================
# TEST NEW WORDS
# =====================================

test_words = [
    "playing",
    "played",
    "lower",
    "lowest",
    "playfully"
]

for word in test_words:

    tokens = tokenize_word(word, trained_vocab)

    print(word, "→", tokens)
