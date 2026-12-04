from tokenizers import Tokenizer, models, trainers
from tokenizers import pre_tokenizers, decoders

tokenizer = Tokenizer(
    models.BPE(unk_token="[UNK]")
)

tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
    add_prefix_space=False
)

# FIX 1: Use .decoder instead of .decode
tokenizer.decoder = decoders.ByteLevel()

trainer = trainers.BpeTrainer(
    vocab_size=300,
    min_frequency=1,
    special_tokens=[
        "[UNK]",
        "[PAD]",
        "[BOS]",
        "[EOS]"
    ],
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
)

tokenizer.train(
    ["sentencepiece_corpus.txt"],
    trainer
)

print("Tokenizer training completed!")
print("\nVocabulary size:", tokenizer.get_vocab_size())

text = "I love machine learning"
encoding = tokenizer.encode(text)

print("\nOriginal text:", text)
print("Tokens:", encoding.tokens)
print("Token IDs:", encoding.ids)

# FIX 2: Pass encoding.ids (list of integers) instead of text
decoding = tokenizer.decode(encoding.ids)
print("Decoded text:", decoding)

tokenizer.save("hf_bpe_tokenizer.json")
print("\nTokenizer saved successfully!")
