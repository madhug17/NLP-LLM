from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained(
    "openai-community/gpt2"
)
print("GPT-2 Tokenizer Loaded Successfully")
text = "I love machine learning!"
print("\nOriginal text:", text)
encoding = tokenizer(text)
token_ids = encoding["input_ids"]
print("\nToken IDs:", token_ids)

tokens = tokenizer.convert_ids_to_tokens(
    token_ids
)
print("\nTokens:", tokens)
#ATTENTION MASK
print("\nAttention Mask:",encoding["attention_mask"])
# Decoding
decoded_text = tokenizer.decode(
    token_ids,
    skip_special_tokens = True
)
print("\nDecoded text:", decoded_text)

# Tokenizer Infomations
print("\n Vocabulary Size:",tokenizer.vocab_size)
print("BOS token:", tokenizer.bos_token)
print("EOS token:", tokenizer.eos_token)
print("UNK token:", tokenizer.unk_token)
print("PAD token:", tokenizer.pad_token)