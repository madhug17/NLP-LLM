import sentencepiece as spm
corpus =  """
I love machine learning
I love deep learning
Machine learning is powerful
Deep learning uses neural networks
Transformers are used in modern AI
AI is changing the world
Natural language processing is interesting
Machine learning and deep learning are useful
"""
with open("sentencepiece_corpus.txt","w",encoding="utf-8") as file:
    file.write(corpus)
print("Training dataset saved successfully!")

spm.SentencePieceTrainer.train(
    input = "sentencepiece_corpus.txt",
    model_prefix = "my_bpe",
    vocab_size = 50,
    model_type = "bpe",
    character_coverage=1.0
)
print("SentencePiece BPE training completed!")

sp = spm.SentencePieceProcessor()
sp.load("my_bpe.model")
print("\nTokenizer loaded successfully!")

text = "I hate machine learning"
tokens = sp.encode(text,out_type=str)
print("\nOriginal text:", text)
print("Tokens:", tokens)
token_ids = sp.encode(text, out_type=int)
print("\nToken IDs:", token_ids)
decoded_text = sp.decode(token_ids)
print("\nDecoded text:", decoded_text)