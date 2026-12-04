import sentencepiece as spm
bpe = spm.SentencePieceProcessor(
    model_file="my_bpe.model"
)
unigram  = spm.SentencePieceProcessor(
    model_file="my_unigram.model"
)
words = [
    "machine learning",
    "deep learning",
    "transformers",
    "unbelievable",
    "artificial intelligence"
]
for word in words:
    bpe_tokens = bpe.encode(
        word,out_type=str
    )
    unigram_tokens = bpe.encode(
        word,out_type=str
    )
    print("BPE tokens:", bpe_tokens)
    print("Unigram tokens:", unigram_tokens)