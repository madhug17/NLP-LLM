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

print("Initial dataset:")

for word in dataset:
    print(word)

def get_pair_counts(dataset):

    pairs = Counter()

    for word in dataset:

        for i in range(len(word) - 1):

            pair = (word[i], word[i + 1])
            pairs[pair] += 1

    return pairs


# 4. Merge selected pair
def merge_pair(dataset, selected_pair):

    merged_dataset = []

    for word in dataset:

        new_word = []
        i = 0

        while i < len(word):

            if (
                i + 1 < len(word)
                and word[i] == selected_pair[0]
                and word[i + 1] == selected_pair[1]
            ):

                new_word.append(word[i] + word[i + 1])
                i += 2

            else:

                new_word.append(word[i])
                i += 1

        merged_dataset.append(new_word)

    return merged_dataset

num_merges = 10

for step in range(num_merges):

    pair_counts = get_pair_counts(dataset)

    if not pair_counts:
        break

    best_pair, frequency = pair_counts.most_common(1)[0]

    print(f"\nMerge {step + 1}")
    print("Selected pair:", best_pair)
    print("Frequency:", frequency)

    dataset = merge_pair(dataset, best_pair)

    print("Updated dataset:")

    for word in dataset:
        print(word)

    print("Total words:", len(dataset))
