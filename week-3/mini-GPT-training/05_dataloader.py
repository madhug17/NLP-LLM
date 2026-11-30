
import torch
from torch.utils.data import TensorDataset, DataLoader


def create_dataloader(
    encoded_text,
    sequence_length=32,
    batch_size=32
):
    X = []
    Y = []

    for i in range(len(encoded_text) - sequence_length):
        X.append(encoded_text[i:i + sequence_length])
        Y.append(encoded_text[i + 1:i + sequence_length + 1])

    X = torch.tensor(X, dtype=torch.long)
    Y = torch.tensor(Y, dtype=torch.long)

    dataset = TensorDataset(X, Y)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True
    )

    return dataloader

if __name__ == "__main__":

    with open("encoded_text.txt", "r", encoding="utf-8") as file:
        encoded_text = list(map(int, file.read().split()))

    dataloader = create_dataloader(encoded_text)

    for input_batch, target_batch in dataloader:
        print("Input batch shape:", input_batch.shape)
        print("Target batch shape:", target_batch.shape)
        break
