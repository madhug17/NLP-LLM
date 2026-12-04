from collections import Counter
text = "cat cat cat"
byte_values = list(text.encode("utf-8"))
print("Original:",text)
print("Converted into encoding:",byte_values)

pairs = Counter()
for i in range(len(byte_values)-1):
    pair = (
        byte_values[i],byte_values[i+1]
    )
    pairs[pair] += 1
print("Pair frequencies:")
for pair, frequence  in pairs.items():
    print(pair,":",frequence)

def merge_pair(tokens,selected_pair):
    new_tokens = []
    i = 0
    while i < len(tokens):
        if (
            i + 1 < len(tokens) and (tokens[i],tokens[i+1]) == selected_pair
        ) :
            new_tokens.append(tokens[i]+tokens[i+1])
            i += 2
        else:
            new_tokens.append(tokens[i])
            i+=1
    return new_tokens
tokens = byte_values.copy()
tokens = merge_pair(tokens,(99,97)) # it will combined the numbers tokens if the values in pair like ca + t and ca+r 
print(tokens)