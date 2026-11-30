import torch
with open("encoded_text.txt", "r", encoding="utf-8") as file:
    encoded_text = list(map(int,file.read().split()))
sequence_lenght = 32
x = []
y = []
for i in range(len(encoded_text)-sequence_lenght):
    input_sequence = encoded_text[i:i+sequence_lenght]
    target_sequence = encoded_text[i + 1:i + sequence_lenght + 1]
    x.append(input_sequence)
    y.append(target_sequence)
x = torch.tensor(x,dtype=torch.long)
y = torch.tensor(y, dtype=torch.long)
print("Total tokens:", len(encoded_text))
print("Input shape:", x.shape)
print("Target shape:", y.shape)
print("\nFirst input sequence:")
print(x[0])

print("\nFirst target sequence:")
print(y[0])

print("\nDataset preparation completed!")