import sentencepiece as spm
spm.SentencePieceTrainer.train(
    vocab_size = 30,
    input = "sentencepiece_corpus.txt",
    model_prefix="my_unigram",
    model_type = "unigram",
    character_coverage=1.0,
    hard_vocab_limit=False # allows the actual vocabulary to be smaller if the corpus cannot support 40 tokens.
)
print("Unigram tokenizer trained successfully!")
sp = spm.SentencePieceProcessor(
    model_file="my_unigram.model"
)

sentence = "I love machine learning"
token = sp.encode(sentence,out_type=str)
token_id = sp.encode(sentence,out_type=int)
print("\nOriginal text:", sentence)
print("Tokens:", token)
print("Token IDs:", token_id)
decode = sp.decode(token_id)
print("Decoded text:", decode)
